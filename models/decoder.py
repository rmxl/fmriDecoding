"""
fMRI decoder: maps BOLD voxel vectors to the LLM embedding space.

Supports two decoder backends:
  - **Ridge**  (RidgeCV) — linear, fast, standard in fMRI lit
  - **MLP**    — nonlinear, deeper, with InfoNCE/cosine/MSE loss options

Both backends optionally centre the target embeddings before training
(subtracting the training mean) which dramatically improves cosine-similarity
retrieval by spreading embeddings from a tight cluster.

The unified API is ``train_decoder`` / ``predict_decoder`` which return a
``DecoderBundle`` encapsulating all artefacts needed for inference.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from config.config import PipelineConfig

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  Decoder bundle — encapsulates everything needed at inference time
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class DecoderBundle:
    """All artefacts needed to run the decoder at test time."""
    bold_scaler: StandardScaler
    embed_mean: Optional[np.ndarray]        # for centering (None if disabled)
    model: Any                              # FMRIDecoderMLP or RidgeCV
    decoder_type: str                       # "mlp" | "ridge"


# ══════════════════════════════════════════════════════════════════════════════
#  MLP model definition
# ══════════════════════════════════════════════════════════════════════════════

class FMRIDecoderMLP(nn.Module):
    """
    Multi-layer MLP that projects fMRI voxels into the LLM embedding space.

    Default architecture (3-layer):
        Linear(in → hidden) → LayerNorm → GELU → Dropout
        Linear(hidden → hidden) → LayerNorm → GELU → Dropout
        Linear(hidden → out)
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 4096,
        hidden_dim: int = 1024,
        dropout: float = 0.3,
        num_layers: int = 3,
    ):
        super().__init__()
        layers = []

        # First hidden layer
        layers += [
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ]

        # Additional hidden layers
        for _ in range(num_layers - 2):
            layers += [
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ]

        # Output layer
        layers.append(nn.Linear(hidden_dim, out_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ══════════════════════════════════════════════════════════════════════════════
#  Loss functions
# ══════════════════════════════════════════════════════════════════════════════

def infonce_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Contrastive loss that directly optimises for cosine-similarity retrieval.

    Each (pred[i], target[i]) is a positive pair; all other target[j] within
    the batch are negatives.  This aligns the training objective with the
    evaluation metric (cosine-similarity retrieval).
    """
    pred_norm = F.normalize(pred, dim=-1)
    target_norm = F.normalize(target, dim=-1)
    logits = (pred_norm @ target_norm.T) / temperature   # (B, B)
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


def _get_loss_fn(cfg: PipelineConfig):
    """Return the loss function and whether it needs special calling."""
    if cfg.loss_type == "infonce":
        return lambda pred, target: infonce_loss(
            pred, target, temperature=cfg.infonce_temperature,
        )
    elif cfg.loss_type == "cosine":
        cos_loss = nn.CosineEmbeddingLoss()
        def _cosine(pred, target):
            labels = torch.ones(pred.size(0), device=pred.device)
            return cos_loss(pred, target, labels)
        return _cosine
    else:  # "mse"
        mse = nn.MSELoss()
        return lambda pred, target: mse(pred, target)


# ══════════════════════════════════════════════════════════════════════════════
#  Embedding centering helper
# ══════════════════════════════════════════════════════════════════════════════

def _center_embeddings(
    embeds: np.ndarray,
    mean: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Subtract the mean embedding vector.

    Returns (centered_embeds, mean_vector).
    If ``mean`` is provided it is used directly (test-time);
    otherwise the mean is computed from ``embeds`` (train-time).
    """
    if mean is None:
        mean = embeds.mean(axis=0)
    return embeds - mean, mean


# ══════════════════════════════════════════════════════════════════════════════
#  Train — unified dispatcher
# ══════════════════════════════════════════════════════════════════════════════

def train_decoder(
    bold: np.ndarray,
    embeds: np.ndarray,
    cfg: PipelineConfig,
) -> DecoderBundle:
    """
    Train the fMRI decoder.

    Handles BOLD scaling, optional embedding centering, and dispatches to
    either Ridge or MLP depending on ``cfg.decoder_type``.

    Returns a DecoderBundle containing everything needed for inference.
    """
    # ── 1. Scale BOLD ─────────────────────────────────────────────────────────
    bold_scaler = StandardScaler()
    bold_scaled = bold_scaler.fit_transform(bold)

    # ── 2. Centre embeddings ──────────────────────────────────────────────────
    embed_mean = None
    targets = embeds
    if cfg.center_embeddings:
        targets, embed_mean = _center_embeddings(embeds)
        logger.info("    Embedding centering enabled (mean subtracted)")

    # ── 3. Train ──────────────────────────────────────────────────────────────
    if cfg.decoder_type == "ridge":
        model = _train_ridge(bold_scaled, targets, cfg)
    else:
        model = _train_mlp(bold_scaled, targets, cfg)

    return DecoderBundle(
        bold_scaler=bold_scaler,
        embed_mean=embed_mean,
        model=model,
        decoder_type=cfg.decoder_type,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Train — Ridge
# ══════════════════════════════════════════════════════════════════════════════

def _train_ridge(
    bold_scaled: np.ndarray,
    targets: np.ndarray,
    cfg: PipelineConfig,
) -> RidgeCV:
    """Fit a RidgeCV regressor from scaled BOLD to (centered) embeddings."""
    ridge = RidgeCV(alphas=cfg.ridge_alphas)
    ridge.fit(bold_scaled, targets)
    logger.info(
        "    Ridge Training Complete. Best alpha: %.1f", ridge.alpha_,
    )
    return ridge


# ══════════════════════════════════════════════════════════════════════════════
#  Train — MLP
# ══════════════════════════════════════════════════════════════════════════════

def _train_mlp(
    bold_scaled: np.ndarray,
    targets: np.ndarray,
    cfg: PipelineConfig,
) -> FMRIDecoderMLP:
    """Train the MLP decoder with the configured loss function."""
    X_tensor = torch.tensor(bold_scaled, dtype=torch.float32)
    Y_tensor = torch.tensor(targets, dtype=torch.float32)

    dataset = TensorDataset(X_tensor, Y_tensor)
    loader = DataLoader(dataset, batch_size=cfg.mlp_batch_size, shuffle=True)

    in_dim = bold_scaled.shape[1]
    out_dim = targets.shape[1]

    model = FMRIDecoderMLP(
        in_dim, out_dim,
        hidden_dim=cfg.mlp_hidden_dim,
        dropout=cfg.mlp_dropout,
        num_layers=cfg.mlp_num_layers,
    ).to(cfg.device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.mlp_lr, weight_decay=1e-4,
    )
    loss_fn = _get_loss_fn(cfg)

    model.train()
    for epoch in tqdm(range(cfg.mlp_epochs), desc="    MLP Training", unit="epoch"):
        total_loss = 0.0
        for b_x, b_y in loader:
            b_x, b_y = b_x.to(cfg.device), b_y.to(cfg.device)

            optimizer.zero_grad()
            preds = model(b_x)
            loss = loss_fn(preds, b_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

    avg_loss = total_loss / max(len(loader), 1)
    logger.info(
        "    MLP Training Complete. Final Loss: %.4f  (loss=%s)",
        avg_loss, cfg.loss_type,
    )
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  Predict — unified
# ══════════════════════════════════════════════════════════════════════════════

def predict_decoder(
    bundle: DecoderBundle,
    bold_test: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """
    Predict embeddings from test BOLD data.

    The output is in the same space as the training targets (centered if
    centering was enabled).  The caller is responsible for also centering
    the ground-truth test embeddings using ``bundle.embed_mean``.
    """
    bold_scaled = bundle.bold_scaler.transform(bold_test)

    if bundle.decoder_type == "ridge":
        return bundle.model.predict(bold_scaled)
    else:
        return _predict_mlp(bundle.model, bold_scaled, cfg)


def _predict_mlp(
    model: FMRIDecoderMLP,
    bold_scaled: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Run MLP inference."""
    X_tensor = torch.tensor(bold_scaled, dtype=torch.float32).to(cfg.device)
    model.eval()
    with torch.no_grad():
        pred = model(X_tensor)
    return pred.cpu().numpy()


# ══════════════════════════════════════════════════════════════════════════════
#  Helper to centre test embeddings  (used by experiment loop)
# ══════════════════════════════════════════════════════════════════════════════

def center_test_embeddings(
    test_embeds: np.ndarray,
    bundle: DecoderBundle,
) -> np.ndarray:
    """Centre test embeddings with the training mean (if centering was used)."""
    if bundle.embed_mean is not None:
        return test_embeds - bundle.embed_mean
    return test_embeds


# ══════════════════════════════════════════════════════════════════════════════
#  Legacy API wrappers  (for backwards compatibility with qualitative etc.)
# ══════════════════════════════════════════════════════════════════════════════

def train_mlp(
    bold: np.ndarray,
    embeds: np.ndarray,
    cfg: PipelineConfig,
) -> Tuple[StandardScaler, Optional[object], Any]:
    """Legacy wrapper — returns (scaler, None, model) for old call sites."""
    bundle = train_decoder(bold, embeds, cfg)
    return bundle.bold_scaler, bundle, bundle.model


def predict_mlp(
    scaler_or_bundle,
    pca_or_bundle,
    model,
    bold_test: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Legacy wrapper — accepts either old-style args or a DecoderBundle."""
    # If the second arg is a DecoderBundle, use the new path
    if isinstance(pca_or_bundle, DecoderBundle):
        return predict_decoder(pca_or_bundle, bold_test, cfg)
    # Otherwise fall back to raw MLP prediction (no centering)
    bold_scaled = scaler_or_bundle.transform(bold_test)
    return _predict_mlp(model, bold_scaled, cfg)
