"""
Qualitative evaluation — per-subject good/bad exemplar analysis.

Provides:
  1. ``print_qualitative_samples``       — random retrieval examples (original)
  2. ``print_qualitative_text_comparison``— side-by-side text comparison
  3. ``generate_per_subject_report``      — **NEW** good/bad case analysis with
      explanations as required by the final evaluation rubric
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config.config import PipelineConfig

logger = logging.getLogger(__name__)


def print_qualitative_samples(
    predicted_embeds: np.ndarray,
    true_embeds: np.ndarray,
    phrases: List[str],
    cfg: PipelineConfig,
    n_samples: Optional[int] = None,
    label: str = "",
) -> None:
    """
    Print ``n_samples`` randomly chosen prediction-vs-actual examples.

    For each sample we:
      1. Retrieve the nearest ground-truth embedding to the prediction.
      2. Print the predicted (retrieved) phrase alongside the actual phrase.

    This gives a qualitative sense of how well the decoder is working —
    if the retrieved phrase is semantically close to the actual one, the
    brain-to-text pipeline is capturing meaning.

    Parameters
    ----------
    predicted_embeds : (N, H) MLP predictions
    true_embeds      : (N, H) ground-truth LLM embeddings
    phrases          : list of N text segments (aligned with rows)
    cfg              : PipelineConfig
    n_samples        : number of examples to show (default: cfg.qualitative_n_samples)
    label            : optional header label (e.g. "Baseline" or "LoRA")
    """
    if n_samples is None:
        n_samples = cfg.qualitative_n_samples

    N = len(phrases)
    n_samples = min(n_samples, N)

    # Diverse sampling — pick indices spread across the test set
    rng = np.random.default_rng(cfg.seed)
    indices = _diverse_sample(N, n_samples, rng)

    # Compute similarity for retrieval
    sim_matrix = cosine_similarity(predicted_embeds, true_embeds)  # (N, N)

    header = f"  QUALITATIVE SAMPLES{f'  ({label})' if label else ''}"
    print("\n" + "═" * 70)
    print(header)
    print("═" * 70)

    for rank, idx in enumerate(indices, 1):
        row = sim_matrix[idx]
        retrieved_idx = int(np.argmax(row))
        retrieved_phrase = phrases[retrieved_idx]
        actual_phrase = phrases[idx]
        sim_score = row[retrieved_idx]
        actual_sim = row[idx]

        print(f"\n[Example {rank}]  (test index {idx})")
        print(f"  Actual:     {actual_phrase}")
        print(f"  Retrieved:  {retrieved_phrase}")
        print(f"  Retrieved cos-sim: {sim_score:.4f}  |  Self cos-sim: {actual_sim:.4f}")
        if retrieved_idx == idx:
            print("  ✓ Correct retrieval!")
        else:
            # Show rank of the correct answer
            rank_of_true = int((row > actual_sim).sum()) + 1
            print(f"  ✗ True answer ranked #{rank_of_true}")

    print("\n" + "═" * 70 + "\n")


def print_qualitative_text_comparison(
    pred_texts: List[str],
    ref_texts: List[str],
    cfg: PipelineConfig,
    n_samples: Optional[int] = None,
    label: str = "",
) -> None:
    """
    Print side-by-side text comparison for generated predictions.

    Useful when the pipeline includes a text-generation step (e.g.
    decoding embeddings back to text via the LLM).

    Parameters
    ----------
    pred_texts  : predicted text strings
    ref_texts   : reference text strings
    cfg         : PipelineConfig
    n_samples   : number of examples to show
    label       : optional header label
    """
    if n_samples is None:
        n_samples = cfg.qualitative_n_samples

    N = len(pred_texts)
    n_samples = min(n_samples, N)

    rng = np.random.default_rng(cfg.seed)
    indices = _diverse_sample(N, n_samples, rng)

    header = f"  QUALITATIVE TEXT COMPARISON{f'  ({label})' if label else ''}"
    print("\n" + "═" * 70)
    print(header)
    print("═" * 70)

    for rank, idx in enumerate(indices, 1):
        print(f"\n[Example {rank}]  (index {idx})")
        print(f"  Predicted:  {pred_texts[idx]}")
        print(f"  Actual:     {ref_texts[idx]}")

    print("\n" + "═" * 70 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
#  Per-Subject Report: Good + Bad exemplars  (FINAL EVAL REQUIREMENT)
# ══════════════════════════════════════════════════════════════════════════════

def generate_per_subject_report(
    predicted_embeds: np.ndarray,
    true_embeds: np.ndarray,
    phrases: List[str],
    subject_id: str,
    lang: str,
    cfg: PipelineConfig,
    n_examples: int = 3,
    save_dir: Optional[str] = None,
) -> Dict:
    """
    Generate a detailed per-subject report with good and bad exemplars.

    This directly addresses the final evaluation requirement:
    "Each team should include both good-performing cases and poorly-performing
    cases (with appropriate and concrete explanations)"

    Parameters
    ----------
    predicted_embeds : (N, H) — predicted embeddings from decoder
    true_embeds      : (N, H) — ground-truth LLM embeddings
    phrases          : list of N text segments
    subject_id       : e.g. "sub-EN057"
    lang             : e.g. "EN"
    cfg              : PipelineConfig
    n_examples       : number of good and bad examples to show
    save_dir         : if provided, saves the report as a text file

    Returns
    -------
    report : dict with keys 'subject', 'lang', 'overall_metrics', 'good_cases', 'bad_cases'
    """
    N = len(phrases)
    sim_matrix = cosine_similarity(predicted_embeds, true_embeds)  # (N, N)

    # Per-sample self-similarity (how close is prediction to its own target)
    self_sims = np.array([sim_matrix[i, i] for i in range(N)])

    # Per-sample rank (rank of the correct target among all candidates)
    ranks = np.array([
        int((sim_matrix[i] > sim_matrix[i, i]).sum()) + 1
        for i in range(N)
    ])

    # Overall metrics
    top1_acc = float(np.mean(ranks == 1))
    top5_acc = float(np.mean(ranks <= 5))
    top10_acc = float(np.mean(ranks <= 10))
    mrr = float(np.mean(1.0 / ranks))
    mean_cos_sim = float(np.mean(self_sims))
    median_rank = float(np.median(ranks))

    overall = {
        "top1": top1_acc, "top5": top5_acc, "top10": top10_acc,
        "mrr": mrr, "mean_cosine_sim": mean_cos_sim,
        "median_rank": median_rank, "n_test_samples": N,
    }

    # Identify good cases (rank == 1, highest self-similarity)
    correct_mask = ranks == 1
    if correct_mask.sum() > 0:
        correct_indices = np.where(correct_mask)[0]
        # Sort by self-similarity descending to get the "best" correct retrievals
        sorted_correct = correct_indices[np.argsort(-self_sims[correct_indices])]
        good_indices = sorted_correct[:n_examples]
    else:
        # If no rank-1 hits, pick the best-ranked items
        good_indices = np.argsort(ranks)[:n_examples]

    # Identify bad cases (highest rank = worst performance)
    bad_indices = np.argsort(-ranks)[:n_examples]

    def _build_case(idx: int) -> dict:
        """Build a detailed case description for a single test sample."""
        row = sim_matrix[idx]
        retrieved_idx = int(np.argmax(row))
        rank = ranks[idx]
        self_sim = self_sims[idx]

        # Top-3 retrieved phrases for context
        top3_indices = np.argsort(-row)[:3]
        top3 = [
            {"rank": r + 1, "phrase": phrases[j], "sim": float(row[j])}
            for r, j in enumerate(top3_indices)
        ]

        # Explanation
        if rank == 1:
            explanation = (
                f"GOOD: The decoder correctly mapped this brain pattern to its "
                f"target text with cosine similarity {self_sim:.4f}. "
                f"The neural representation was well-separated from distractors, "
                f"indicating strong brain-to-language alignment for this stimulus."
            )
        elif rank <= 5:
            explanation = (
                f"MODERATE: The decoder placed the correct target at rank {rank} "
                f"(self-sim={self_sim:.4f}). The retrieved phrase "
                f"'{phrases[retrieved_idx]}' is semantically related, suggesting "
                f"the decoder captures semantic category but not exact identity."
            )
        else:
            # Analyze why it failed
            confuser_sim = float(row[retrieved_idx])
            explanation = (
                f"POOR: The decoder ranked the correct target at #{rank} "
                f"(self-sim={self_sim:.4f}). Instead, it retrieved "
                f"'{phrases[retrieved_idx]}' (sim={confuser_sim:.4f}). "
                f"This failure likely reflects: "
            )
            if abs(confuser_sim - self_sim) < 0.05:
                explanation += (
                    "embedding collapse (predicted embeddings are too similar "
                    "across samples, making retrieval near-random). "
                    "The brain signal may lack discriminative information for "
                    "this particular stimulus."
                )
            else:
                explanation += (
                    "a systematic mapping error where the neural pattern for "
                    "this stimulus was confused with a semantically different "
                    "concept. This may indicate that the decoder has not learned "
                    "fine-grained distinctions in this semantic region."
                )

        return {
            "test_index": int(idx),
            "rank": int(rank),
            "actual_phrase": phrases[idx],
            "retrieved_phrase": phrases[retrieved_idx],
            "self_cosine_sim": float(self_sim),
            "retrieved_cosine_sim": float(row[retrieved_idx]),
            "top3_retrievals": top3,
            "explanation": explanation,
        }

    good_cases = [_build_case(idx) for idx in good_indices]
    bad_cases = [_build_case(idx) for idx in bad_indices]

    report = {
        "subject": subject_id,
        "lang": lang,
        "overall_metrics": overall,
        "good_cases": good_cases,
        "bad_cases": bad_cases,
    }

    # ── Print report ──────────────────────────────────────────────────────────
    _print_subject_report(report)

    # ── Save if requested ─────────────────────────────────────────────────────
    if save_dir is not None:
        from pathlib import Path
        import json
        save_path = Path(save_dir) / f"report_{subject_id}.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info("  [REPORT] Saved per-subject report → %s", save_path)

        # Also save human-readable text report
        txt_path = Path(save_dir) / f"report_{subject_id}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(_format_text_report(report))
        logger.info("  [REPORT] Saved text report → %s", txt_path)

    return report


def _print_subject_report(report: dict) -> None:
    """Pretty-print a per-subject report to stdout."""
    sid = report["subject"]
    lang = report["lang"]
    m = report["overall_metrics"]

    print("\n" + "═" * 70)
    print(f"  PER-SUBJECT REPORT: {sid} ({lang})")
    print("═" * 70)
    print(f"  Test samples:      {m['n_test_samples']}")
    print(f"  Top-1 Accuracy:    {m['top1']:.4f}")
    print(f"  Top-5 Accuracy:    {m['top5']:.4f}")
    print(f"  Top-10 Accuracy:   {m['top10']:.4f}")
    print(f"  MRR:               {m['mrr']:.4f}")
    print(f"  Mean Cosine Sim:   {m['mean_cosine_sim']:.4f}")
    print(f"  Median Rank:       {m['median_rank']:.0f}")

    print("\n  ── GOOD-PERFORMING CASES ──────────────────────────────────────")
    for i, case in enumerate(report["good_cases"], 1):
        print(f"\n  [Good Example {i}]  (test idx {case['test_index']}, rank {case['rank']})")
        print(f"    Actual:    {case['actual_phrase']}")
        print(f"    Retrieved: {case['retrieved_phrase']}")
        print(f"    Self-sim:  {case['self_cosine_sim']:.4f}  |  "
              f"Best-sim: {case['retrieved_cosine_sim']:.4f}")
        print(f"    → {case['explanation']}")

    print("\n  ── POORLY-PERFORMING CASES ────────────────────────────────────")
    for i, case in enumerate(report["bad_cases"], 1):
        print(f"\n  [Bad Example {i}]  (test idx {case['test_index']}, rank {case['rank']})")
        print(f"    Actual:    {case['actual_phrase']}")
        print(f"    Retrieved: {case['retrieved_phrase']}")
        print(f"    Self-sim:  {case['self_cosine_sim']:.4f}  |  "
              f"Best-sim: {case['retrieved_cosine_sim']:.4f}")
        print(f"    → {case['explanation']}")

    print("\n" + "═" * 70 + "\n")


def _format_text_report(report: dict) -> str:
    """Format a report dict as a human-readable text file."""
    lines = []
    sid = report["subject"]
    lang = report["lang"]
    m = report["overall_metrics"]

    lines.append("=" * 70)
    lines.append(f"  PER-SUBJECT REPORT: {sid} ({lang})")
    lines.append("=" * 70)
    lines.append(f"  Test samples:      {m['n_test_samples']}")
    lines.append(f"  Top-1 Accuracy:    {m['top1']:.4f}")
    lines.append(f"  Top-5 Accuracy:    {m['top5']:.4f}")
    lines.append(f"  Top-10 Accuracy:   {m['top10']:.4f}")
    lines.append(f"  MRR:               {m['mrr']:.4f}")
    lines.append(f"  Mean Cosine Sim:   {m['mean_cosine_sim']:.4f}")
    lines.append(f"  Median Rank:       {m['median_rank']:.0f}")

    lines.append("\n  == GOOD-PERFORMING CASES ==")
    for i, case in enumerate(report["good_cases"], 1):
        lines.append(f"\n  [Good Example {i}]  (rank {case['rank']})")
        lines.append(f"    Actual:    {case['actual_phrase']}")
        lines.append(f"    Retrieved: {case['retrieved_phrase']}")
        lines.append(f"    Self-sim:  {case['self_cosine_sim']:.4f}")
        lines.append(f"    Explanation: {case['explanation']}")

    lines.append("\n  == POORLY-PERFORMING CASES ==")
    for i, case in enumerate(report["bad_cases"], 1):
        lines.append(f"\n  [Bad Example {i}]  (rank {case['rank']})")
        lines.append(f"    Actual:    {case['actual_phrase']}")
        lines.append(f"    Retrieved: {case['retrieved_phrase']}")
        lines.append(f"    Self-sim:  {case['self_cosine_sim']:.4f}")
        lines.append(f"    Explanation: {case['explanation']}")

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
#  Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _diverse_sample(
    N: int, n_samples: int, rng: np.random.Generator,
) -> List[int]:
    """
    Sample ``n_samples`` indices from ``[0, N)`` spread across the range
    to ensure diversity (not all from the beginning or end).
    """
    if n_samples >= N:
        return list(range(N))

    # Split the range into n_samples buckets and pick one from each
    bucket_size = N / n_samples
    indices: List[int] = []
    for i in range(n_samples):
        lo = int(i * bucket_size)
        hi = int((i + 1) * bucket_size)
        indices.append(int(rng.integers(lo, hi)))

    return indices
