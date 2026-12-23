#!/usr/bin/env python3
"""
main.py — Entry point for the fMRI-to-LLM decoding pipeline.

Usage:
    python main.py                         # baseline SI (default)
    python main.py --lora                  # LoRA-adapted pipeline
    python main.py --it                    # Instruction Tuning pipeline
    python main.py --model "GSAI-ML/LLaDA-8B-Base" --lora
    python main.py --data_root /path/to/data --out_dir /path/to/results
    python main.py --no-cross-language     # skip cross-language analysis
    python main.py --no-noise-ceiling      # skip noise ceiling
    python main.py --auto-discover         # auto-discover subjects from data

The pipeline:
    1. Loads config  (optionally overridden via CLI)
    2. Seeds all RNGs
    3. Loads dataset
    4. Loads LLM  (with or without LoRA / IT)
    5. Extracts embeddings  (cached to disk)
    6. Trains decoder per experimental condition
    7. Runs cross-language transfer analysis
    8. Runs noise ceiling analysis  (ISC)
    9. Evaluates retrieval + semantic metrics
    10. Generates per-subject good/bad exemplar reports
    11. Prints qualitative samples
    12. Saves results + plots
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

# ── Ensure project root is on sys.path ────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import PipelineConfig
from utils.helpers import setup_logging, print_summary_table, save_results, plot_results
from evaluation.qualitative import print_qualitative_samples, generate_per_subject_report

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  CLI argument parsing
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments and return a Namespace."""
    parser = argparse.ArgumentParser(
        description="fMRI-to-LLM Decoding Pipeline (SI / IT / LoRA)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Mode (mutually exclusive)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--lora", action="store_true", default=False,
        help="Enable LoRA fine-tuning before embedding extraction.",
    )
    mode_group.add_argument(
        "--it", action="store_true", default=False,
        help="Enable Instruction Tuning before embedding extraction.",
    )

    # Model
    parser.add_argument("--model", type=str, default=None, help="HuggingFace model name.")
    parser.add_argument(
        "--model_type", type=str, default=None,
        choices=["huggingface", "sentence-transformers"],
        help="Model backend type.",
    )

    # Paths
    parser.add_argument("--data_root", type=str, default=None, help="Path to processed data.")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory.")

    # Embedding
    parser.add_argument("--embed_layer", type=int, default=None, help="Transformer layer for embeddings.")
    parser.add_argument(
        "--pooling", type=str, default=None, choices=["mean", "last_token"],
        help="Pooling strategy for LLM embeddings.",
    )
    parser.add_argument(
        "--layer_sweep_all", type=str, default=None, choices=["True", "False"],
        help="Sweep all transformer layers.",
    )

    # Decoder
    parser.add_argument(
        "--decoder", type=str, default=None, choices=["mlp", "ridge"],
        help="Decoder type (ridge = fast linear, mlp = deep neural net).",
    )
    parser.add_argument(
        "--loss", type=str, default=None, choices=["mse", "cosine", "infonce"],
        help="Loss function for MLP decoder.",
    )
    parser.add_argument(
        "--no-center", action="store_true", default=False,
        help="Disable embedding centering (NOT recommended).",
    )

    # MLP
    parser.add_argument("--mlp_epochs", type=int, default=None, help="MLP training epochs.")
    parser.add_argument("--mlp_lr", type=float, default=None, help="MLP learning rate.")
    parser.add_argument("--mlp_hidden_dim", type=int, default=None, help="MLP hidden dimension.")

    # LoRA
    parser.add_argument("--lora_r", type=int, default=None, help="LoRA rank.")
    parser.add_argument("--lora_alpha", type=int, default=None, help="LoRA alpha.")
    parser.add_argument("--lora_epochs", type=int, default=None, help="LoRA training epochs.")

    # IT
    parser.add_argument("--it_epochs", type=int, default=None, help="IT training epochs.")
    parser.add_argument("--it_lr", type=float, default=None, help="IT learning rate.")
    parser.add_argument("--it_lora_r", type=int, default=None, help="IT LoRA rank.")

    # Cross-language
    parser.add_argument(
        "--no-cross-language", action="store_true", default=False,
        help="Skip cross-language transfer analysis.",
    )

    # Noise ceiling
    parser.add_argument(
        "--no-noise-ceiling", action="store_true", default=False,
        help="Skip noise ceiling (ISC) analysis.",
    )

    # Subject discovery
    parser.add_argument(
        "--subject", type=str, default=None,
        help="Run only for this specific subject ID (e.g. sub-EN057).",
    )
    parser.add_argument(
        "--auto-discover", action="store_true", default=False,
        help="Auto-discover subjects from the data directory.",
    )

    # Misc
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--log_level", type=str, default=None, help="Logging level.")

    return parser.parse_args()


def apply_cli_overrides(cfg: PipelineConfig, args: argparse.Namespace) -> None:
    """Apply any non-None CLI arguments to the config."""
    if args.lora:
        cfg.use_lora = True
    if args.it:
        cfg.use_it = True
    if args.model is not None:
        cfg.model_name = args.model
    if args.model_type is not None:
        cfg.model_type = args.model_type
    if args.data_root is not None:
        cfg.data_root = args.data_root
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.embed_layer is not None:
        cfg.embed_layer = args.embed_layer
    if getattr(args, "pooling", None) is not None:
        cfg.pooling_strategy = args.pooling
    if getattr(args, "layer_sweep_all", None) is not None:
        cfg.layer_sweep_all = (args.layer_sweep_all == "True")
        if cfg.layer_sweep_all:
            cfg.embed_layer = None  # disable fixed layer to allow sweep
    if getattr(args, "decoder", None) is not None:
        cfg.decoder_type = args.decoder
    if getattr(args, "loss", None) is not None:
        cfg.loss_type = args.loss
    if getattr(args, "no_center", False):
        cfg.center_embeddings = False
    if args.mlp_epochs is not None:
        cfg.mlp_epochs = args.mlp_epochs
    if args.mlp_lr is not None:
        cfg.mlp_lr = args.mlp_lr
    if getattr(args, "mlp_hidden_dim", None) is not None:
        cfg.mlp_hidden_dim = args.mlp_hidden_dim
    if args.lora_r is not None:
        cfg.lora_r = args.lora_r
    if args.lora_alpha is not None:
        cfg.lora_alpha = args.lora_alpha
    if args.lora_epochs is not None:
        cfg.lora_epochs = args.lora_epochs
    if getattr(args, "it_epochs", None) is not None:
        cfg.it_epochs = args.it_epochs
    if getattr(args, "it_lr", None) is not None:
        cfg.it_lr = args.it_lr
    if getattr(args, "it_lora_r", None) is not None:
        cfg.it_lora_r = args.it_lora_r
    if args.seed is not None:
        cfg.seed = args.seed
    if args.log_level is not None:
        cfg.log_level = args.log_level
    if getattr(args, "no_cross_language", False):
        cfg.run_cross_language = False
    if getattr(args, "no_noise_ceiling", False):
        cfg.run_noise_ceiling = False
    if getattr(args, "auto_discover", False):
        cfg.auto_discover_subjects = True

    # Subject filtering (Demo mode)
    if getattr(args, "subject", None) is not None:
        target_sid = args.subject
        # Scan existing subjects to find the language code
        filtered_subjects = {}
        for lang, sids in cfg.subjects.items():
            if target_sid in sids:
                filtered_subjects = {lang: [target_sid]}
                break
        
        if filtered_subjects:
            cfg.subjects = filtered_subjects
            logger.info("[DEMO] Restricted run to single subject: %s", target_sid)
        else:
            logger.error("[ERROR] Subject %s not found in config or data directory.", target_sid)
            sys.exit(1)

    # Re-derive paths after potential overrides
    cfg.__post_init__()


# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Run the full pipeline."""
    args = parse_args()

    # ── 1. Config ─────────────────────────────────────────────────────────────
    cfg = PipelineConfig()
    apply_cli_overrides(cfg, args)

    # ── 2. Logging ────────────────────────────────────────────────────────────
    setup_logging(cfg)
    logger.info("Pipeline started.")
    logger.info("  model_name       : %s", cfg.model_name)
    logger.info("  model_type       : %s", cfg.model_type)
    logger.info("  use_lora         : %s", cfg.use_lora)
    logger.info("  use_it           : %s", cfg.use_it)
    logger.info("  decoder_type     : %s", cfg.decoder_type)
    logger.info("  loss_type        : %s", cfg.loss_type)
    logger.info("  center_embeds    : %s", cfg.center_embeddings)
    logger.info("  pooling          : %s", cfg.pooling_strategy)
    logger.info("  run_cross_lang   : %s", cfg.run_cross_language)
    logger.info("  run_noise_ceil   : %s", cfg.run_noise_ceiling)
    logger.info("  data_root        : %s", cfg.data_root)
    logger.info("  out_dir          : %s", cfg.out_dir)
    logger.info("  device           : %s", cfg.device)

    # Determine mode label
    if cfg.use_it:
        mode_label = "it"
    elif cfg.use_lora:
        mode_label = "lora"
    else:
        mode_label = "baseline"
    logger.info("  mode             : %s", mode_label)

    # ── 3. Seed ───────────────────────────────────────────────────────────────
    cfg.seed_everything()
    logger.info("  seed             : %d", cfg.seed)

    # ── 4. Run pipeline ──────────────────────────────────────────────────────
    if cfg.use_it:
        from training.train_it import run_it
        results_df, embeddings, transfer_df = run_it(cfg)
    elif cfg.use_lora:
        from training.train_lora import run_lora
        results_df, embeddings, transfer_df = run_lora(cfg)
    else:
        from training.train_baseline import run_baseline
        results_df, embeddings, transfer_df = run_baseline(cfg)

    # ── 5. Noise ceiling analysis ─────────────────────────────────────────────
    nc_df = None
    if cfg.run_noise_ceiling:
        logger.info("[NOISE CEILING] Running ISC analysis …")
        from evaluation.noise_ceiling import run_noise_ceiling_analysis
        nc_df = run_noise_ceiling_analysis(embeddings, cfg)

    # ── 6. Summary table ─────────────────────────────────────────────────────
    print_summary_table(results_df, cfg, label=mode_label)

    # ── 7. Save results ──────────────────────────────────────────────────────
    save_results(results_df, cfg, prefix=mode_label)

    # Save cross-language transfer results if available
    if transfer_df is not None:
        transfer_csv = cfg.out_dir_path / f"{mode_label}_cross_language_transfer.csv"
        transfer_df.to_csv(transfer_csv, index=False)
        logger.info("[SAVE] Cross-language transfer → %s", transfer_csv)

    # ── 7b. Save embeddings as .npy ──────────────────────────────────────────
    embed_dir = cfg.out_dir_path / "embeddings_npy"
    embed_dir.mkdir(parents=True, exist_ok=True)
    for sid, d in embeddings.items():
        np.save(embed_dir / f"{sid}_train_embeds.npy", d["train_embeds"])
        np.save(embed_dir / f"{sid}_test_embeds.npy", d["test_embeds"])
        np.save(embed_dir / f"{sid}_train_bold.npy", d["train_bold"])
        np.save(embed_dir / f"{sid}_test_bold.npy", d["test_bold"])
    logger.info("[SAVE] Embeddings (.npy) → %s", embed_dir)

    # ── 8. Plots ──────────────────────────────────────────────────────────────
    plot_results(results_df, cfg, prefix=mode_label)

    # ── 9. Qualitative samples + per-subject reports ─────────────────────────
    logger.info("[QUALITATIVE] Generating qualitative samples …")
    _run_qualitative(embeddings, cfg, mode_label)

    # ── 10. Save experiment configuration ────────────────────────────────────
    _save_experiment_config(cfg, mode_label, nc_df)

    logger.info("Pipeline complete. Results saved to %s", cfg.out_dir_path)


def _run_qualitative(
    embeddings: dict, cfg: PipelineConfig, mode_label: str,
) -> None:
    """Train a single Shared decoder and show qualitative examples per language."""
    from models.decoder import train_decoder, predict_decoder, center_test_embeddings
    from data.dataset import build_training_sets

    datasets = build_training_sets(embeddings)
    bundle = train_decoder(
        datasets["Shared"]["bold"], datasets["Shared"]["embeds"], cfg,
    )

    shown_langs = set()
    for sid, d in embeddings.items():
        if d["lang"] in shown_langs:
            continue
        shown_langs.add(d["lang"])

        pred = predict_decoder(bundle, d["test_bold"], cfg)
        true_centered = center_test_embeddings(d["test_embeds"], bundle)

        pred_disjoint = pred[:: cfg.eval_stride]
        true_disjoint = true_centered[:: cfg.eval_stride]
        phrases_disjoint = d["test_phrases"][:: cfg.eval_stride] \
            if isinstance(d.get("test_phrases"), np.ndarray) \
            else d.get("test_phrases", [""] * len(pred_disjoint))
        if isinstance(phrases_disjoint, list):
            phrases_disjoint = phrases_disjoint[:: cfg.eval_stride] \
                if len(phrases_disjoint) > len(pred_disjoint) \
                else phrases_disjoint

        # Standard qualitative samples
        print_qualitative_samples(
            pred_disjoint,
            true_disjoint,
            phrases_disjoint,
            cfg,
            label=f"{mode_label} | {sid} ({d['lang']})",
        )

        # Per-subject good/bad exemplar report (final eval requirement)
        report_dir = str(cfg.out_dir_path / "per_subject_reports")
        generate_per_subject_report(
            pred_disjoint,
            true_disjoint,
            phrases_disjoint,
            sid, d["lang"], cfg,
            n_examples=cfg.qualitative_n_samples,
            save_dir=report_dir,
        )

        logger.info(
            "  %s (%s): Qualitative report generated.", sid, d["lang"],
        )


def _save_experiment_config(
    cfg: PipelineConfig, mode_label: str, nc_df=None,
) -> None:
    """Save the full experiment configuration and summary for reproducibility."""
    config_record = {
        "mode": mode_label,
        "model_name": cfg.model_name,
        "model_type": cfg.model_type,
        "decoder_type": cfg.decoder_type,
        "loss_type": cfg.loss_type,
        "center_embeddings": cfg.center_embeddings,
        "pooling_strategy": cfg.pooling_strategy,
        "embed_layer": cfg.embed_layer,
        "seed": cfg.seed,
        "subjects": cfg.subjects,
        "lora_config": {
            "use_lora": cfg.use_lora,
            "r": cfg.lora_r,
            "alpha": cfg.lora_alpha,
            "target_modules": cfg.lora_target_modules,
            "epochs": cfg.lora_epochs,
        } if cfg.use_lora else None,
        "it_config": {
            "use_it": cfg.use_it,
            "r": cfg.it_lora_r,
            "alpha": cfg.it_lora_alpha,
            "epochs": cfg.it_epochs,
            "lr": cfg.it_lr,
        } if cfg.use_it else None,
        "noise_ceiling_computed": cfg.run_noise_ceiling,
        "cross_language_computed": cfg.run_cross_language,
    }

    config_path = cfg.out_dir_path / f"{mode_label}_experiment_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_record, f, indent=2, default=str)
    logger.info("[SAVE] Experiment config → %s", config_path)


if __name__ == "__main__":
    main()
