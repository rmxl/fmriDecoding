"""
Centralised configuration for the fMRI-to-LLM decoding pipeline.

Every tuneable parameter lives here so that experiments can be reproduced
by changing a single file (or overriding via CLI / env-vars in the future).
"""

import logging
import os
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict

import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────────────
#  Config dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    """All pipeline hyper-parameters and paths in one place."""

    # ── Paths ─────────────────────────────────────────────────────────────────
    data_root: str = "/home/atharva/Downloads/CSAI/utils/processed_data/processed_data"
    out_dir: str = "results"

    # ── Model ─────────────────────────────────────────────────────────────────
    model_name: str = "GSAI-ML/LLaDA-8B-Base"
    model_type: str = "huggingface"        # "huggingface" | "sentence-transformers"
    trust_remote_code: bool = True
    torch_dtype: str = "float16"           # "float16" | "bfloat16" | "float32"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Embedding extraction ──────────────────────────────────────────────────
    embed_layer: Optional[int] = None      # None → auto (67 % depth)
    embed_batch_size: int = 4
    embed_max_length: int = 256
    pooling_strategy: str = "last_token"   # "mean" | "last_token"

    # ── Layer sweep (mutually exclusive with embed_layer — see extractor.py) ──
    layer_sweep: Optional[List[int]] = None       # explicit list, e.g. [8, 16, 22, 28]
    layer_sweep_all: bool = False                  # True → sweep every layer

    # ── Segment / alignment ───────────────────────────────────────────────────
    window_size: int = 10                  # kept for API compat (unused — data pre-segmented)
    stride: int = 5

    # ── LoRA ──────────────────────────────────────────────────────────────
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    lora_bias: str = "none"
    lora_epochs: int = 1
    lora_lr: float = 1e-4
    lora_batch_size: int = 6
    lora_max_length: int = 256
    lora_warmup_ratio: float = 0.1
    lora_weight_decay: float = 0.01
    lora_mask_prob: float = 0.15

    # ── Instruction Tuning (IT) ───────────────────────────────────────────
    use_it: bool = False
    it_lora_r: int = 16
    it_lora_alpha: int = 32
    it_epochs: int = 1
    it_lr: float = 5e-5
    it_batch_size: int = 4
    it_max_length: int = 512
    it_warmup_ratio: float = 0.1
    it_weight_decay: float = 0.01

    # ── Decoder ───────────────────────────────────────────────────────────────
    decoder_type: str = "ridge"            # "mlp" | "ridge"
    center_embeddings: bool = True         # subtract train mean before decoding
    loss_type: str = "infonce"             # "mse" | "cosine" | "infonce"  (MLP only)
    infonce_temperature: float = 0.07      # temperature for InfoNCE loss

    # ── MLP decoder ───────────────────────────────────────────────────────────
    mlp_hidden_dim: int = 1024
    mlp_num_layers: int = 3                # number of linear layers (2=shallow, 3=deep)
    mlp_dropout: float = 0.3
    mlp_epochs: int = 50
    mlp_lr: float = 1e-4
    mlp_batch_size: int = 256

    # ── Ridge decoder ─────────────────────────────────────────────────────────
    ridge_alphas: List[float] = field(
        default_factory=lambda: [0.1, 1, 10, 100, 1000, 10000, 100000],
    )

    # ── Evaluation ────────────────────────────────────────────────────────────
    top_k_vals: List[int] = field(default_factory=lambda: [1, 5, 10])
    qualitative_n_samples: int = 3
    eval_stride: int = 5                   # subsample stride for disjoint eval

    # ── Cross-language transfer ───────────────────────────────────────────
    run_cross_language: bool = True         # run cross-language transfer analysis

    # ── Noise ceiling ─────────────────────────────────────────────────────
    run_noise_ceiling: bool = True          # compute ISC noise ceiling

    # ── Subjects ──────────────────────────────────────────────────────────
    # If subjects is empty, auto-discover from data_root
    subjects: Dict[str, List[str]] = field(default_factory=lambda: {
        "EN": ["sub-EN057", "sub-EN058", "sub-EN059"],
        "CN": ["sub-CN001", "sub-CN002", "sub-CN003"],
        "FR": ["sub-FR001", "sub-FR002", "sub-FR003"],
    })
    auto_discover_subjects: bool = False    # scan data_root for subjects

    # ── Reproducibility ──────────────────────────────────────────────────────
    seed: int = 42

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── Derived (set in __post_init__) ────────────────────────────────────────
    data_root_path: Path = field(init=False)
    out_dir_path: Path = field(init=False)

    def __post_init__(self):
        self.data_root_path = Path(self.data_root)
        self.out_dir_path = Path(self.out_dir)
        self.out_dir_path.mkdir(parents=True, exist_ok=True)

        # Auto-discover subjects from data directory if enabled
        if self.auto_discover_subjects and self.data_root_path.exists():
            self.subjects = self._discover_subjects()

    def _discover_subjects(self) -> Dict[str, List[str]]:
        """Scan data_root for sub-XX* directories and group by language."""
        import re
        discovered: Dict[str, List[str]] = {}
        if not self.data_root_path.exists():
            return self.subjects  # fall back to default

        for d in sorted(self.data_root_path.iterdir()):
            if not d.is_dir() or not d.name.startswith("sub-"):
                continue
            # Extract language code: sub-EN057 → EN, sub-CN001 → CN
            match = re.match(r"sub-([A-Z]{2})\d+", d.name)
            if match:
                lang = match.group(1)
                discovered.setdefault(lang, []).append(d.name)

        if discovered:
            logging.getLogger(__name__).info(
                "[CONFIG] Auto-discovered %d subjects: %s",
                sum(len(v) for v in discovered.values()), discovered,
            )
            return discovered
        return self.subjects  # fall back to default

    # ── Helpers ───────────────────────────────────────────────────────────────

    def get_torch_dtype(self) -> torch.dtype:
        """Return the torch dtype object from the string config."""
        mapping = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return mapping.get(self.torch_dtype, torch.float16)

    def seed_everything(self):
        """Seed all RNGs for reproducibility."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        os.environ["PYTHONHASHSEED"] = str(self.seed)


# ──────────────────────────────────────────────────────────────────────────────
#  Module-level singleton — importable everywhere
# ──────────────────────────────────────────────────────────────────────────────
cfg = PipelineConfig()
