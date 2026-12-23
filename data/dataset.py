"""
Data loading, segment construction, and training-set assembly.

Handles:
  - Loading preprocessed fMRI arrays + word-level metadata per subject
  - 1-to-1 segment alignment (each meta row IS a 10-second segment)
  - Stacking subject data into Shared / Language-Specific training sets
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config.config import PipelineConfig

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  Per-subject data container
# ──────────────────────────────────────────────────────────────────────────────

class SubjectDataset:
    """Holds raw fMRI arrays and metadata for one subject."""

    def __init__(self, subject_id: str, lang: str, data_root: Path):
        self.subject_id = subject_id
        self.lang = lang

        sub_dir = data_root / subject_id
        self.X_train: np.ndarray = np.load(sub_dir / "X_train.npy").astype(np.float32)
        self.X_test: np.ndarray = np.load(sub_dir / "X_test.npy").astype(np.float32)
        self.meta_train: pd.DataFrame = pd.read_csv(sub_dir / "meta_train.csv")
        self.meta_test: pd.DataFrame = pd.read_csv(sub_dir / "meta_test.csv")

        logger.info(
            "  Loaded %s (%s) — train TRs: %d, test TRs: %d",
            subject_id, lang, self.X_train.shape[0], self.X_test.shape[0],
        )

    def as_dict(self) -> dict:
        """Legacy dict interface used by downstream functions."""
        return {
            "subject": self.subject_id,
            "lang": self.lang,
            "X_train": self.X_train,
            "X_test": self.X_test,
            "meta_train": self.meta_train,
            "meta_test": self.meta_test,
        }


# ──────────────────────────────────────────────────────────────────────────────
#  Loading
# ──────────────────────────────────────────────────────────────────────────────

def load_all_subjects(cfg: PipelineConfig) -> List[dict]:
    """Load every subject listed in ``cfg.subjects``."""
    logger.info("[DATA] Loading all subjects …")
    all_data: List[dict] = []
    for lang, subs in cfg.subjects.items():
        for sub_id in subs:
            ds = SubjectDataset(sub_id, lang, cfg.data_root_path)
            all_data.append(ds.as_dict())
    return all_data


# ──────────────────────────────────────────────────────────────────────────────
#  Segment builder  (1-to-1 passthrough — data is pre-segmented)
# ──────────────────────────────────────────────────────────────────────────────

def build_segments(
    meta: pd.DataFrame,
    X: np.ndarray,
    window_size: int = 10,   # unused — kept for API compatibility
    stride: int = 5,         # unused
) -> Tuple[List[str], np.ndarray, List[str]]:
    """
    Build text segments aligned with BOLD rows.

    With the current preprocessing pipeline each meta row IS exactly a
    continuous 10-second segment mapped 1-to-1 with the corresponding
    fMRI TR row in ``X``.  This function therefore performs a straight
    passthrough, filtering out any empty rows.

    Returns
    -------
    phrases   : list[str]        — text segments
    bold      : np.ndarray       — (N, n_voxels)
    run_ids   : list[str]        — run identifiers
    """
    words = meta["word"].values
    runs = meta["run"].values

    phrases: List[str] = []
    bold_rows: List[np.ndarray] = []
    run_ids: List[str] = []

    for i in range(len(words)):
        phrase = str(words[i]).strip()
        if not phrase:
            continue
        phrases.append(phrase)
        bold_rows.append(X[i])
        run_ids.append(str(runs[i]))

    return phrases, np.vstack(bold_rows).astype(np.float32), run_ids


# ──────────────────────────────────────────────────────────────────────────────
#  Training-set assembly  (Shared / Language-Specific)
# ──────────────────────────────────────────────────────────────────────────────

def build_training_sets(embeddings: Dict[str, dict]) -> Dict[str, dict]:
    """
    Stack subject arrays into 4 experimental conditions:
      - Shared         (all 9 subjects)
      - EN-Specific    (English only)
      - CN-Specific    (Chinese only)
      - FR-Specific    (French only)

    Parameters
    ----------
    embeddings : dict  {subject_id -> subject_data_dict}

    Returns
    -------
    datasets : dict  {condition_name -> {"bold": ndarray, "embeds": ndarray}}
    """
    lang_bold: Dict[str, List[np.ndarray]] = defaultdict(list)
    lang_embeds: Dict[str, List[np.ndarray]] = defaultdict(list)

    for sid, d in embeddings.items():
        lang = d["lang"]
        lang_bold[lang].append(d["train_bold"])
        lang_embeds[lang].append(d["train_embeds"])

    def _stack(arrays: List[np.ndarray]) -> np.ndarray:
        return np.vstack(arrays)

    datasets: Dict[str, dict] = {}

    # 1. Shared — all 9 subjects
    all_bold = [arr for arrs in lang_bold.values() for arr in arrs]
    all_embeds = [arr for arrs in lang_embeds.values() for arr in arrs]
    datasets["Shared"] = {"bold": _stack(all_bold), "embeds": _stack(all_embeds)}

    # 2. Language-specific models
    for lang in ["EN", "CN", "FR"]:
        if lang in lang_bold and len(lang_bold[lang]) > 0:
            key = f"{lang}-Specific"
            datasets[key] = {
                "bold": _stack(lang_bold[lang]),
                "embeds": _stack(lang_embeds[lang]),
            }

    for k, v in datasets.items():
        logger.info(
            "  [%s]  BOLD shape: %s  |  Embed shape: %s",
            k, v["bold"].shape, v["embeds"].shape,
        )

    return datasets
