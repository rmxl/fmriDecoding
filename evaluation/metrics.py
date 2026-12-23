"""
Evaluation metrics for the fMRI retrieval-based decoding pipeline.

Metrics:
  - Top-k accuracy  (k = 1, 5, 10)
  - Mean Reciprocal Rank  (MRR)
  - Pairwise accuracy
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config.config import PipelineConfig

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  RETRIEVAL METRICS
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_retrieval(
    predicted: np.ndarray,
    true_embeds: np.ndarray,
    cfg: PipelineConfig,
    k_vals: Optional[List[int]] = None,
) -> Dict[str, float]:
    """
    Compute retrieval metrics for a single test set.

    Parameters
    ----------
    predicted    : (N, H) — MLP-predicted embeddings
    true_embeds  : (N, H) — ground-truth LLM embeddings (same ordering)
    cfg          : PipelineConfig
    k_vals       : top-k values to evaluate  (default: cfg.top_k_vals)

    Returns
    -------
    metrics : dict with keys top1, top5, top10, mrr, pairwise_acc
    """
    if k_vals is None:
        k_vals = cfg.top_k_vals

    N = predicted.shape[0]
    assert N == true_embeds.shape[0], "Predicted and true must have same length."

    sim_matrix = cosine_similarity(predicted, true_embeds)  # (N, N)

    hits = {k: 0 for k in k_vals}
    reciprocal_ranks: List[float] = []

    for i in range(N):
        row = sim_matrix[i]
        true_score = row[i]
        rank = int((row > true_score).sum()) + 1
        reciprocal_ranks.append(1.0 / rank)
        for k in k_vals:
            if rank <= k:
                hits[k] += 1

    metrics = {f"top{k}": hits[k] / N for k in k_vals}
    metrics["mrr"] = float(np.mean(reciprocal_ranks))

    # Pairwise accuracy
    rng = np.random.default_rng(cfg.seed)
    pairwise_scores: List[float] = []
    for i in range(N):
        decoy_idx = rng.choice([j for j in range(N) if j != i])
        sim_true = cosine_similarity(
            predicted[i : i + 1], true_embeds[i : i + 1],
        )[0, 0]
        sim_decoy = cosine_similarity(
            predicted[i : i + 1], true_embeds[decoy_idx : decoy_idx + 1],
        )[0, 0]
        pairwise_scores.append(1.0 if sim_true > sim_decoy else 0.0)

    metrics["pairwise_acc"] = float(np.mean(pairwise_scores))
    return metrics
