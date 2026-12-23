"""
LoRA-adapted training pipeline.

Steps:
  1. Load all subjects
  2. Load the base LLM
  3. Collect unique training phrases
  4. Apply LoRA adapters and fine-tune with MLM
  5. Merge LoRA weights into base model
  6. Extract embeddings using the adapted model
  7. Free GPU memory
  8. Build training sets and run standard experiments
  9. Run cross-language transfer analysis  (if enabled)
  10. Return results DataFrames
"""

from __future__ import annotations

import gc
import logging
from typing import Dict, Tuple, Optional

import pandas as pd
import torch

from config.config import PipelineConfig
from data.dataset import load_all_subjects, build_training_sets
from models.llm_loader import load_llm
from models.lora import apply_lora, fine_tune_lora, collect_all_phrases
from embeddings.extractor import extract_all_embeddings
from training._experiment_loop import run_experiment_loop, run_cross_language_transfer

logger = logging.getLogger(__name__)


def run_lora(
    cfg: PipelineConfig,
) -> Tuple[pd.DataFrame, Dict[str, dict], Optional[pd.DataFrame]]:
    """
    Execute the full LoRA-adapted pipeline.

    Returns
    -------
    results_df   : per-subject + AVG evaluation results  (standard conditions)
    embeddings   : dict {subject_id → subject_data_dict}
    transfer_df  : cross-language transfer matrix  (or None if disabled)
    """
    logger.info("=" * 60)
    logger.info("  LoRA PIPELINE  (%s, r=%d, α=%d)", cfg.model_name, cfg.lora_r, cfg.lora_alpha)
    logger.info("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    logger.info("[STEP 0] Loading data …")
    all_subjects = load_all_subjects(cfg)

    # ── 2. Load LLM + LoRA (or use cache) ────────────────────────────────────
    logger.info("[STEP 1] LoRA fine-tuning + embedding extraction …")
    cache_dir = cfg.out_dir_path / "embed_cache"
    all_cached = all(
        (cache_dir / f"{s['subject']}_embeds.pkl").exists() for s in all_subjects
    )

    merged_model = None
    if all_cached:
        logger.info("[CACHE] All embeddings on disk — skipping LLM load & LoRA training.")
        tokenizer = None
    else:
        # Load base model
        tokenizer, base_model = load_llm(cfg)

        # Collect phrases for LoRA training
        train_phrases = collect_all_phrases(all_subjects)

        # Apply LoRA and fine-tune
        lora_model = apply_lora(base_model, cfg)
        merged_model = fine_tune_lora(lora_model, tokenizer, train_phrases, cfg)

    embeddings = extract_all_embeddings(
        all_subjects,
        tokenizer if not all_cached else None,
        merged_model if not all_cached else None,
        cfg,
    )

    # ── 3. Free GPU ──────────────────────────────────────────────────────────
    if merged_model is not None:
        logger.info("[STEP 2] Freeing GPU memory …")
        del merged_model
        torch.cuda.empty_cache()
        gc.collect()

    # ── 4. Build training sets & run standard experiments ────────────────────
    logger.info("[STEP 3] Building training sets …")
    datasets = build_training_sets(embeddings)

    logger.info("[STEP 4] Training decoders + evaluation …")
    results_df = run_experiment_loop(embeddings, datasets, cfg)

    # ── 5. Cross-language transfer analysis ──────────────────────────────────
    transfer_df = None
    if cfg.run_cross_language:
        logger.info("[STEP 5] Cross-language transfer analysis …")
        transfer_df = run_cross_language_transfer(embeddings, cfg)

    # ── 6. Noise ceiling (ISC) ───────────────────────────────────────────────
    if cfg.run_noise_ceiling:
        logger.info("[STEP 6] Noise ceiling analysis …")
        from evaluation.noise_ceiling import run_noise_ceiling_analysis
        run_noise_ceiling_analysis(embeddings, cfg)

    return results_df, embeddings, transfer_df
