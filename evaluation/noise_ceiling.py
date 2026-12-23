"""
Noise ceiling estimation via Inter-Subject Correlation (ISC).

Integrates the standalone noise_ceiling.py into the pipeline so that
ISC is computed and reported alongside decoding metrics.

The noise ceiling provides an upper bound on the shared neural signal
that any decoder can exploit.  Reporting it contextualises decoding
accuracy: if Top-1 = 0.15 and noise ceiling = 0.20, the decoder is
already capturing ~75 % of the available signal.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.config import PipelineConfig

logger = logging.getLogger(__name__)


def compute_isc_noise_ceiling(
    subject_data_list: List[np.ndarray],
) -> np.ndarray:
    """
    Compute per-voxel Inter-Subject Correlation (ISC).

    Parameters
    ----------
    subject_data_list : list of (T, V) arrays — one per subject

    Returns
    -------
    mean_isc : (V,) array — average pairwise ISC per voxel
    """
    n_subjects = len(subject_data_list)
    if n_subjects < 2:
        raise ValueError("At least 2 subjects are required for ISC.")

    ref_shape = subject_data_list[0].shape
    for s in subject_data_list:
        if s.shape != ref_shape:
            raise ValueError(
                f"All subjects must have the same shape. "
                f"Got {ref_shape} and {s.shape}."
            )

    correlations = []
    for i in range(n_subjects):
        for j in range(i + 1, n_subjects):
            s1 = subject_data_list[i]
            s2 = subject_data_list[j]

            s1_c = s1 - s1.mean(axis=0, keepdims=True)
            s2_c = s2 - s2.mean(axis=0, keepdims=True)

            cov = (s1_c * s2_c).mean(axis=0)
            var1 = (s1_c ** 2).mean(axis=0)
            var2 = (s2_c ** 2).mean(axis=0)

            corr = cov / np.sqrt(var1 * var2 + 1e-12)
            correlations.append(corr)

    return np.mean(correlations, axis=0)


def run_noise_ceiling_analysis(
    embeddings: Dict[str, dict],
    cfg: PipelineConfig,
) -> pd.DataFrame:
    """
    Run noise ceiling analysis grouped by language.

    Produces a summary DataFrame and prints results to the log.

    Parameters
    ----------
    embeddings : {subject_id → subject_data_dict}
    cfg        : PipelineConfig

    Returns
    -------
    nc_df : DataFrame with columns [language, n_subjects, n_voxels,
            mean_isc_all, mean_isc_top10pct, mean_isc_top100, verdict]
    """
    logger.info("\n" + "═" * 60)
    logger.info("  NOISE CEILING ANALYSIS (Inter-Subject Correlation)")
    logger.info("═" * 60)

    # Group test BOLD data by language
    lang_data: Dict[str, List[np.ndarray]] = defaultdict(list)
    for sid, d in embeddings.items():
        lang_data[d["lang"]].append(d["test_bold"])

    records = []
    for lang in sorted(lang_data.keys()):
        data_list = lang_data[lang]

        if len(data_list) < 2:
            logger.warning(
                "  %s: Only %d subject(s) — skipping ISC (need ≥ 2).",
                lang, len(data_list),
            )
            records.append({
                "language": lang,
                "n_subjects": len(data_list),
                "n_voxels": data_list[0].shape[1] if data_list else 0,
                "mean_isc_all": float("nan"),
                "mean_isc_top10pct": float("nan"),
                "mean_isc_top100": float("nan"),
                "verdict": "INSUFFICIENT SUBJECTS",
            })
            continue

        # Check shapes — truncate to minimum time length if needed
        min_t = min(d.shape[0] for d in data_list)
        aligned = [d[:min_t] for d in data_list]

        try:
            mean_isc = compute_isc_noise_ceiling(aligned)
            n_voxels = len(mean_isc)

            mean_all = float(np.mean(mean_isc))
            top_10_pct = float(np.mean(
                np.sort(mean_isc)[-max(int(n_voxels * 0.1), 1):]
            ))
            top_100 = float(np.mean(
                np.sort(mean_isc)[-min(100, n_voxels):]
            ))

            if top_100 > 0.15:
                verdict = "GOOD — strong shared signal detected"
            elif top_100 > 0.05:
                verdict = "BORDERLINE — some signal, but noisy"
            else:
                verdict = "POOR — very little shared signal"

            records.append({
                "language": lang,
                "n_subjects": len(data_list),
                "n_voxels": n_voxels,
                "mean_isc_all": mean_all,
                "mean_isc_top10pct": top_10_pct,
                "mean_isc_top100": top_100,
                "verdict": verdict,
            })

            logger.info(
                "  %s (%d subjects, %d voxels):",
                lang, len(data_list), n_voxels,
            )
            logger.info("    Mean ISC (all voxels):    %.4f", mean_all)
            logger.info("    Mean ISC (top 10%%):       %.4f", top_10_pct)
            logger.info("    Mean ISC (top 100):       %.4f", top_100)
            logger.info("    Verdict: %s", verdict)

        except Exception as e:
            logger.error("  %s: ISC computation failed — %s", lang, e)
            records.append({
                "language": lang,
                "n_subjects": len(data_list),
                "n_voxels": 0,
                "mean_isc_all": float("nan"),
                "mean_isc_top10pct": float("nan"),
                "mean_isc_top100": float("nan"),
                "verdict": f"ERROR: {e}",
            })

    nc_df = pd.DataFrame(records)

    # Save
    nc_path = cfg.out_dir_path / "noise_ceiling.csv"
    nc_df.to_csv(nc_path, index=False)
    logger.info("  [SAVE] Noise ceiling results → %s", nc_path)

    # Print summary
    print("\n" + "═" * 70)
    print("  NOISE CEILING RESULTS")
    print("═" * 70)
    print(nc_df.to_string(index=False))
    print("═" * 70 + "\n")

    return nc_df
