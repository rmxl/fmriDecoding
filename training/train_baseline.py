"""
Baseline training pipeline  (frozen LLM, no LoRA).

Steps:
  1. Load all subjects
  2. Load the base LLM  (or skip if embeddings are cached)
  3. Extract embeddings from a configurable middle layer
  4. Free GPU memory
  5. Build Shared / Language-Specific training sets
  6. Train MLP decoder + evaluate for each condition
  7. Run cross-language transfer analysis  (if enabled)
  8. Return results DataFrames
"""

from __future__ import annotations

import gc
import logging
from typing import Dict, Any, Tuple, Optional

import pandas as pd
import torch

from config.config import PipelineConfig
from data.dataset import load_all_subjects, build_training_sets
from models.llm_loader import load_llm
from embeddings.extractor import extract_all_embeddings
from training._experiment_loop import run_experiment_loop, run_cross_language_transfer

logger = logging.getLogger(__name__)


def run_baseline(
    cfg: PipelineConfig,
) -> Tuple[pd.DataFrame, Dict[str, dict], Optional[pd.DataFrame]]:
    """
    Execute the full baseline (no-LoRA) pipeline.

    Returns
    -------
    results_df   : per-subject + AVG evaluation results  (standard conditions)
    embeddings   : dict {subject_id → subject_data_dict}
    transfer_df  : cross-language transfer matrix  (or None if disabled)
    """
    logger.info("=" * 60)
    logger.info("  BASELINE PIPELINE  (frozen %s)", cfg.model_name)
    logger.info("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    logger.info("[STEP 0] Loading data …")
    all_subjects = load_all_subjects(cfg)

    # ── 2. Load LLM / use cache ──────────────────────────────────────────────
    logger.info("[STEP 1] Extracting/Loading LLM embeddings …")
    cache_dir = cfg.out_dir_path / "embed_cache"
    all_cached = all(
        (cache_dir / f"{s['subject']}_embeds.pkl").exists() for s in all_subjects
    )

    if all_cached:
        logger.info("[CACHE] All subjects on disk — skipping LLM load.")
        tokenizer, model = None, None
    else:
        tokenizer, model = load_llm(cfg)

    embeddings = extract_all_embeddings(all_subjects, tokenizer, model, cfg)

    # ── 3. Free GPU ──────────────────────────────────────────────────────────
    if model is not None:
        logger.info("[STEP 2] Freeing GPU memory …")
        del model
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
