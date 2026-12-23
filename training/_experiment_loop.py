"""
Shared experiment loop used by both baseline and LoRA pipelines.

Implements TWO experiment types:

1. **Standard conditions** (original notebook logic)
   - Shared:        train on all 9 subjects, evaluate per-subject
   - EN-Specific:   train on EN only, evaluate on EN only
   - CN-Specific:   train on CN only, evaluate on CN only
   - FR-Specific:   train on FR only, evaluate on FR only

2. **Cross-language transfer** (addresses the core scientific question)
   - Train a decoder on language X, test on language Y
   - Produces a 3×3 transfer matrix (+ 1 Shared row = 4×3)
   - If Shared ≈ Language-Specific → representations are shared
   - If cross-language transfer works → shared semantic space
   - If it fails → language-specific representations

Per the final evaluation rubric, this module also:
  - Reports retrieval metrics (Top-k, MRR, Pairwise Accuracy)
  - Generates per-subject good/bad exemplar reports
  - Produces a transfer heatmap visualisation
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config.config import PipelineConfig
from models.decoder import (
    train_decoder,
    predict_decoder,
    center_test_embeddings,
    DecoderBundle,
)
from evaluation.metrics import evaluate_retrieval
from evaluation.qualitative import generate_per_subject_report

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  Standard experiment loop (original behaviour + enhanced metrics)
# ──────────────────────────────────────────────────────────────────────────────

def run_experiment_loop(
    embeddings: Dict[str, dict],
    datasets: Dict[str, dict],
    cfg: PipelineConfig,
) -> pd.DataFrame:
    """
    Train one decoder per condition, evaluate per subject, and return results.

    Parameters
    ----------
    embeddings : {subject_id → subject data dict}
    datasets   : {condition_name → {"bold": ndarray, "embeds": ndarray}}
    cfg        : PipelineConfig

    Returns
    -------
    results_df : DataFrame with per-subject and AVG rows
    """
    records: List[dict] = []

    for condition, train_data in tqdm(
        datasets.items(), desc="Experiment conditions", unit="condition",
    ):
        logger.info("\n" + "─" * 60)
        logger.info("  Condition: %s", condition)
        logger.info("─" * 60)

        # ── Train decoder ────────────────────────────────────────────────────
        logger.info("  Training %s decoder …", cfg.decoder_type.upper())
        bundle = train_decoder(
            train_data["bold"], train_data["embeds"], cfg,
        )

        # ── Select subjects for evaluation ───────────────────────────────────
        if condition == "Shared":
            eval_sids = list(embeddings.keys())
        else:
            lang_code = condition.split("-")[0]
            eval_sids = [
                sid for sid, d in embeddings.items() if d["lang"] == lang_code
            ]

        condition_metrics: List[dict] = []
        for sid in eval_sids:
            d = embeddings[sid]

            # Predict on full test set
            predicted_full = predict_decoder(bundle, d["test_bold"], cfg)

            # Centre test embeddings with the same mean used during training
            true_embeds_full = center_test_embeddings(
                d["test_embeds"], bundle,
            )

            # Disjoint evaluation (stride subsample to remove overlap)
            predicted = predicted_full[:: cfg.eval_stride]
            true_embeds = true_embeds_full[:: cfg.eval_stride]

            # ── Retrieval metrics ────────────────────────────────────────────
            metrics = evaluate_retrieval(predicted, true_embeds, cfg)

            metrics.update({
                "condition": condition,
                "subject": sid,
                "lang": d["lang"],
            })
            records.append(metrics)
            condition_metrics.append(metrics)

            logger.info(
                "    %s: Top-1=%.3f  Top-5=%.3f  Top-10=%.3f  "
                "MRR=%.3f  PairAcc=%.3f  (n=%d)",
                sid,
                metrics["top1"], metrics["top5"], metrics["top10"],
                metrics["mrr"], metrics["pairwise_acc"],
                len(predicted),
            )

            # ── Per-subject good/bad exemplar report (Shared only) ───────────
            if condition == "Shared":
                phrases_disjoint = d["test_phrases"][:: cfg.eval_stride] \
                    if isinstance(d.get("test_phrases"), np.ndarray) \
                    else d.get("test_phrases", [""] * len(predicted))
                if isinstance(phrases_disjoint, list) and len(phrases_disjoint) == len(predicted):
                    report_dir = str(cfg.out_dir_path / "per_subject_reports")
                    generate_per_subject_report(
                        predicted, true_embeds, phrases_disjoint,
                        sid, d["lang"], cfg,
                        n_examples=cfg.qualitative_n_samples,
                        save_dir=report_dir,
                    )

        # ── Condition average ────────────────────────────────────────────────
        avg = {
            k: np.mean([m[k] for m in condition_metrics])
            for k in ("top1", "top5", "top10", "mrr", "pairwise_acc")
        }
        avg.update({"condition": condition, "subject": "AVG", "lang": "ALL"})
        records.append(avg)

        logger.info(
            "  ➜ AVG:  Top-1=%.3f  Top-5=%.3f  Top-10=%.3f  "
            "MRR=%.3f  PairAcc=%.3f",
            avg["top1"], avg["top5"], avg["top10"],
            avg["mrr"], avg["pairwise_acc"],
        )

        # Checkpoint
        pd.DataFrame(records).to_csv(
            cfg.out_dir_path / "recovery_results_checkpoint.csv", index=False,
        )

        # Save decoder model
        model_dir = cfg.out_dir_path / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        if cfg.decoder_type == "mlp":
            model_path = model_dir / f"decoder_{condition}.pt"
            torch.save(bundle.model.state_dict(), model_path)
            logger.info("  [SAVE] MLP model → %s", model_path)
        else:
            import pickle
            model_path = model_dir / f"decoder_{condition}_ridge.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(bundle.model, f)
            logger.info("  [SAVE] Ridge model → %s", model_path)

        logger.info("  [CHECKPOINT] Progress saved.")

    return pd.DataFrame(records)


# ──────────────────────────────────────────────────────────────────────────────
#  Cross-language transfer experiment
# ──────────────────────────────────────────────────────────────────────────────

def run_cross_language_transfer(
    embeddings: Dict[str, dict],
    cfg: PipelineConfig,
) -> pd.DataFrame:
    """
    Train a decoder on each language (+ Shared), evaluate on ALL languages.

    This directly answers: *"Should decoding be language-specific or
    representation-shared?"*

    Produces a transfer matrix:

        Train \\ Test │  EN   │  CN   │  FR
        ─────────────┼───────┼───────┼──────
        EN-only      │ xx.x  │ xx.x  │ xx.x     ← within vs. cross
        CN-only      │ xx.x  │ xx.x  │ xx.x
        FR-only      │ xx.x  │ xx.x  │ xx.x
        Shared (all) │ xx.x  │ xx.x  │ xx.x     ← does pooling help?

    If cross-language scores (off-diagonal) are high → shared representations.
    If they are at chance → language-specific representations.
    If Shared ≥ Language-Specific → pooling across languages helps.

    Returns
    -------
    transfer_df : DataFrame with columns
        [train_lang, test_lang, top1, top5, top10, mrr, pairwise_acc,
         n_subjects]
    """
    logger.info("\n" + "═" * 60)
    logger.info("  CROSS-LANGUAGE TRANSFER EXPERIMENT")
    logger.info("═" * 60)

    languages = sorted(set(d["lang"] for d in embeddings.values()))

    # ── Group subjects by language ───────────────────────────────────────────
    lang_sids: Dict[str, List[str]] = defaultdict(list)
    for sid, d in embeddings.items():
        lang_sids[d["lang"]].append(sid)

    # ── Build per-language and shared training data ──────────────────────────
    train_pools: Dict[str, dict] = {}

    for lang in languages:
        sids = lang_sids[lang]
        bold = np.vstack([embeddings[s]["train_bold"] for s in sids])
        embs = np.vstack([embeddings[s]["train_embeds"] for s in sids])
        train_pools[lang] = {"bold": bold, "embeds": embs}

    # Shared pool
    all_bold = np.vstack([v["bold"] for v in train_pools.values()])
    all_embs = np.vstack([v["embeds"] for v in train_pools.values()])
    train_pools["Shared"] = {"bold": all_bold, "embeds": all_embs}

    # ── Train & evaluate ─────────────────────────────────────────────────────
    records: List[dict] = []
    train_labels = languages + ["Shared"]

    for train_lang in train_labels:
        pool = train_pools[train_lang]
        logger.info(
            "\n  Training decoder on: %s  (n=%d)", train_lang, pool["bold"].shape[0],
        )
        bundle = train_decoder(pool["bold"], pool["embeds"], cfg)

        for test_lang in languages:
            test_sids = lang_sids[test_lang]
            lang_metrics: List[dict] = []

            for sid in test_sids:
                d = embeddings[sid]
                pred = predict_decoder(bundle, d["test_bold"], cfg)
                true = center_test_embeddings(d["test_embeds"], bundle)

                # Disjoint evaluation
                pred = pred[:: cfg.eval_stride]
                true = true[:: cfg.eval_stride]

                m = evaluate_retrieval(pred, true, cfg)
                lang_metrics.append(m)

            # Average across subjects within this test language
            avg = {
                k: np.mean([m[k] for m in lang_metrics])
                for k in ("top1", "top5", "top10", "mrr", "pairwise_acc")
            }
            avg["train_lang"] = train_lang
            avg["test_lang"] = test_lang
            avg["n_subjects"] = len(test_sids)
            avg["is_within"] = (train_lang == test_lang)
            avg["is_shared"] = (train_lang == "Shared")
            records.append(avg)

            marker = "✓ within" if train_lang == test_lang else "✗ cross"
            if train_lang == "Shared":
                marker = "● shared"
            logger.info(
                "    %s → %s:  Top-1=%.3f  Top-5=%.3f  MRR=%.3f  "
                "PairAcc=%.3f  [%s]",
                train_lang, test_lang,
                avg["top1"], avg["top5"], avg["mrr"], avg["pairwise_acc"],
                marker,
            )

    transfer_df = pd.DataFrame(records)

    # ── Save checkpoint ──────────────────────────────────────────────────────
    transfer_df.to_csv(
        cfg.out_dir_path / "cross_language_transfer.csv", index=False,
    )

    # ── Print transfer matrix ────────────────────────────────────────────────
    _print_transfer_matrix(transfer_df, languages)

    # ── Plot transfer heatmap ────────────────────────────────────────────────
    _plot_transfer_heatmap(transfer_df, languages, cfg)

    return transfer_df


def _print_transfer_matrix(df: pd.DataFrame, languages: List[str]) -> None:
    """Pretty-print the cross-language transfer matrix."""
    metric = "pairwise_acc"

    print("\n" + "═" * 70)
    print("  CROSS-LANGUAGE TRANSFER MATRIX  (Pairwise Accuracy)")
    print("  Question: Is decoding language-specific or representation-shared?")
    print("═" * 70)

    # Header
    header = f"  {'Train \\\\ Test':<14}"
    for lang in languages:
        header += f" │ {lang:>6}"
    print(header)
    print("  " + "─" * 14 + ("┼" + "─" * 8) * len(languages))

    # Rows
    train_labels = languages + ["Shared"]
    for train_lang in train_labels:
        row = f"  {train_lang:<14}"
        for test_lang in languages:
            mask = (df["train_lang"] == train_lang) & (df["test_lang"] == test_lang)
            val = df.loc[mask, metric].values[0]

            # Highlight within-language (diagonal) vs cross-language
            if train_lang == test_lang:
                row += f" │ {val:>5.3f}*"
            elif train_lang == "Shared":
                row += f" │ {val:>5.3f}●"
            else:
                row += f" │ {val:>5.3f} "
        print(row)

    print("  " + "─" * (14 + 9 * len(languages)))
    print("  * = within-language (diagonal)  ● = shared decoder")
    print("  Chance level = 0.500")

    # ── Interpretation ───────────────────────────────────────────────────────
    within_scores = df[df["is_within"] == True][metric].values
    cross_scores = df[(df["is_within"] == False) & (df["is_shared"] == False)][metric].values
    shared_scores = df[df["is_shared"] == True][metric].values

    mean_within = np.mean(within_scores) if len(within_scores) > 0 else 0
    mean_cross = np.mean(cross_scores) if len(cross_scores) > 0 else 0
    mean_shared = np.mean(shared_scores) if len(shared_scores) > 0 else 0

    print(f"\n  Mean within-language:  {mean_within:.4f}")
    print(f"  Mean cross-language:  {mean_cross:.4f}")
    print(f"  Mean shared decoder:  {mean_shared:.4f}")

    gap = mean_within - mean_cross
    if gap < 0.03:
        conclusion = (
            "→ Cross-language performance ≈ within-language → "
            "EVIDENCE FOR SHARED representations"
        )
    elif gap < 0.10:
        conclusion = (
            "→ Moderate drop in cross-language → "
            "PARTIALLY SHARED representations with language-specific components"
        )
    else:
        conclusion = (
            "→ Large drop in cross-language → "
            "EVIDENCE FOR LANGUAGE-SPECIFIC representations"
        )

    print(f"  Within − Cross gap:   {gap:+.4f}")
    print(f"  {conclusion}")

    if mean_shared >= mean_within - 0.01:
        print("  → Shared decoder ≥ within-language → pooling helps or is neutral")
    else:
        print("  → Shared decoder < within-language → language-specific decoders preferred")

    print("═" * 70 + "\n")


def _plot_transfer_heatmap(
    df: pd.DataFrame, languages: List[str], cfg: PipelineConfig,
) -> None:
    """Save a heatmap visualisation of the cross-language transfer matrix."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logger.warning(
            "matplotlib/seaborn not installed — skipping transfer heatmap."
        )
        return

    train_labels = languages + ["Shared"]

    for metric, title_suffix in [
        ("pairwise_acc", "Pairwise Accuracy"),
        ("top1", "Top-1 Accuracy"),
        ("mrr", "MRR"),
    ]:
        matrix = np.zeros((len(train_labels), len(languages)))
        for i, tl in enumerate(train_labels):
            for j, te in enumerate(languages):
                mask = (df["train_lang"] == tl) & (df["test_lang"] == te)
                vals = df.loc[mask, metric].values
                matrix[i, j] = vals[0] if len(vals) > 0 else 0.0

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            matrix,
            annot=True, fmt=".3f",
            xticklabels=languages,
            yticklabels=train_labels,
            cmap="YlOrRd",
            vmin=0, vmax=1,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_xlabel("Test Language", fontsize=12)
        ax.set_ylabel("Train Language", fontsize=12)
        ax.set_title(
            f"Cross-Language Transfer: {title_suffix}\n"
            f"({cfg.model_name})",
            fontsize=13,
        )
        plt.tight_layout()

        safe_metric = metric.replace(".", "_")
        path = cfg.out_dir_path / f"transfer_heatmap_{safe_metric}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("  [PLOT] Transfer heatmap → %s", path)
