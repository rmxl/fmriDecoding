"""
LLM embedding extraction with layer sweep and disk-caching.

Extracts hidden-state representations from one or more transformer layers,
mean-pools over non-padding (and non-mask) tokens, and caches per-subject
results to disk so that re-runs skip the expensive forward pass.

Layer selection modes (mutually exclusive, checked in order):
  1. ``cfg.embed_layer``       – single explicit layer (legacy behaviour)
  2. ``cfg.layer_sweep``       – explicit list of layer indices to sweep
  3. ``cfg.layer_sweep_all``   – sweep every transformer layer
  4. fallback                  – single layer at ≈ 67 % depth (original default)
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from tqdm import tqdm

from config.config import PipelineConfig
from data.dataset import build_segments

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  Layer resolution
# ──────────────────────────────────────────────────────────────────────────────

def resolve_sweep_layers(model: Any, cfg: PipelineConfig) -> List[int]:
    """
    Return the ordered list of transformer layer indices to extract from.

    Priority (first match wins):
      1. ``cfg.embed_layer``     → single-layer list  [layer]
      2. ``cfg.layer_sweep``     → explicit list provided in config
      3. ``cfg.layer_sweep_all`` → every layer  [0, 1, …, n-1]
      4. fallback                → single layer at ≈ 67 % depth

    Parameters
    ----------
    model : transformer model with a ``config.num_hidden_layers`` attribute
    cfg   : PipelineConfig

    Returns
    -------
    layers : sorted list of non-negative integer layer indices
    """
    n_layers = model.config.num_hidden_layers

    # 1. Legacy single-layer override
    if cfg.embed_layer is not None:
        _validate_layers([cfg.embed_layer], n_layers)
        logger.info("[LLM] embed_layer=%d → single-layer mode", cfg.embed_layer)
        return [cfg.embed_layer]

    # 2. Explicit sweep list
    if getattr(cfg, "layer_sweep", None):
        layers = sorted(set(cfg.layer_sweep))
        _validate_layers(layers, n_layers)
        logger.info("[LLM] layer_sweep=%s → sweeping %d layers", layers, len(layers))
        return layers

    # 3. Sweep all layers
    if getattr(cfg, "layer_sweep_all", False):
        layers = list(range(n_layers))
        logger.info("[LLM] layer_sweep_all=True → sweeping all %d layers", n_layers)
        return layers

    # 4. Default: single layer at 67 % depth
    layer = int(n_layers * 0.67)
    logger.info(
        "[LLM] %d layers → default fallback layer %d (67%% depth)", n_layers, layer
    )
    return [layer]


def _validate_layers(layers: List[int], n_layers: int) -> None:
    """Raise ValueError for any out-of-range layer index."""
    invalid = [l for l in layers if not (0 <= l < n_layers)]
    if invalid:
        raise ValueError(
            f"Layer indices {invalid} are out of range for a model with "
            f"{n_layers} layers (valid: 0 – {n_layers - 1})."
        )


# ──────────────────────────────────────────────────────────────────────────────
#  Batched phrase embedding — multi-layer
# ──────────────────────────────────────────────────────────────────────────────

def embed_phrases(
    phrases: List[str],
    tokenizer: Any,
    model: Any,
    layer_indices: List[int],
    cfg: PipelineConfig,
) -> Dict[int, np.ndarray]:
    """
    Compute hidden-state embeddings for every requested layer.

    Pooling strategy (controlled by ``cfg.pooling_strategy``):
      - ``"mean"``       : mean-pool over non-padding tokens (standard for encoders)
      - ``"last_token"`` : take the last real token's hidden state (better for
                           causal / decoder-only models like Llama)

    A single forward pass captures all layers simultaneously, so the cost is
    the same whether you request 1 layer or all of them.

    Parameters
    ----------
    phrases       : text segments to embed
    tokenizer     : HuggingFace tokenizer (or compatible)
    model         : HuggingFace model (or compatible)
    layer_indices : transformer layer indices to extract from
    cfg           : PipelineConfig

    Returns
    -------
    embeddings : dict  {layer_idx → (N, hidden_dim) float32 array}
    """
    pooling = getattr(cfg, "pooling_strategy", "mean")
    logger.info("  Pooling strategy: %s", pooling)

    # Accumulate per-layer batches separately
    batch_accum: Dict[int, List[np.ndarray]] = {l: [] for l in layer_indices}

    for i in tqdm(
        range(0, len(phrases), cfg.embed_batch_size),
        desc="  Embedding batches",
        unit="batch",
    ):
        batch = phrases[i : i + cfg.embed_batch_size]

        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.embed_max_length,
        )
        attention_mask = enc["attention_mask"]   # keep on CPU for masking
        enc = {k: v.to(cfg.device) for k, v in enc.items()}

        with torch.no_grad():
            outputs = model(**enc, output_hidden_states=True)

        # hidden_states[0] = embedding layer → transformer layer i is at index i+1
        input_ids_cpu = enc["input_ids"].cpu()
        attention_mask_cpu = attention_mask.clone()

        if tokenizer.mask_token_id is not None:
            attention_mask_cpu = attention_mask_cpu * (
                input_ids_cpu != tokenizer.mask_token_id
            ).long()

        for layer_idx in layer_indices:
            hidden = outputs.hidden_states[layer_idx + 1].float().cpu()  # (B, L, H)

            if pooling == "last_token":
                # Index of last real (non-padding) token per sequence
                seq_lengths = attention_mask_cpu.sum(dim=1) - 1  # (B,)
                pooled = hidden[
                    torch.arange(hidden.size(0)), seq_lengths
                ].numpy().astype(np.float32)  # (B, H)
            else:
                # Mean-pool over non-padding tokens
                mask_exp = attention_mask_cpu.unsqueeze(-1).float()  # (B, L, 1)
                counts = mask_exp.sum(dim=1).clamp(min=1e-9)        # (B, 1)
                summed = (hidden * mask_exp).sum(dim=1)
                pooled = (summed / counts).numpy().astype(np.float32)  # (B, H)

            batch_accum[layer_idx].append(pooled)

        del outputs, hidden, enc
        if cfg.device == "cuda":
            torch.cuda.empty_cache()

    return {l: np.vstack(arrs) for l, arrs in batch_accum.items()}


# ──────────────────────────────────────────────────────────────────────────────
#  Full extraction with disk caching
# ──────────────────────────────────────────────────────────────────────────────

def extract_all_embeddings(
    all_subjects: List[dict],
    tokenizer: Optional[Any],
    model: Optional[Any],
    cfg: PipelineConfig,
) -> Dict[str, dict]:
    """
    Extract embeddings for every subject across all sweep layers, with caching.

    Cache files are keyed by subject ID.  When a subject's cache already covers
    all requested layers the forward pass is skipped entirely.  If only some
    layers are cached (e.g. a new layer was added to the sweep), only the
    missing layers are recomputed and merged back into the cache.

    When *all* subjects and layers are cached, ``tokenizer`` and ``model`` may
    be ``None`` — the LLM need not be loaded at all.

    Embedding dict structure per subject
    -------------------------------------
    For a *single-layer* sweep the dict mirrors the original API exactly:
        "train_embeds"  → (N, H) array
        "test_embeds"   → (N, H) array
        "train_lookup"  → {phrase: vec}
        "test_lookup"   → {phrase: vec}

    For a *multi-layer* sweep the arrays are nested under the layer index:
        "train_embeds"  → {layer_idx: (N, H) array}
        "test_embeds"   → {layer_idx: (N, H) array}
        "train_lookup"  → {layer_idx: {phrase: vec}}
        "test_lookup"   → {layer_idx: {phrase: vec}}

    All other keys (phrases, run_ids, bold, lang) are identical in both modes.

    Returns
    -------
    results : dict  {subject_id → subject_data_dict}
    """
    cache_dir = cfg.out_dir_path / "embed_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    layer_indices = (
        resolve_sweep_layers(model, cfg) if model is not None else None
    )
    results: Dict[str, dict] = {}

    for subj in tqdm(all_subjects, desc="Extracting embeddings", unit="subject"):
        sid  = subj["subject"]
        cache_file = cache_dir / f"{sid}_embeds.pkl"

        # ── 1. Load existing cache ────────────────────────────────────────────
        cached: Optional[dict] = None
        if cache_file.exists():
            with open(cache_file, "rb") as f:
                cached = pickle.load(f)
            logger.info("  [CACHE] Loaded existing embeddings for %s", sid)

        # ── 2. Determine which layers still need to be computed ───────────────
        if layer_indices is None:
            # Model not loaded; we must rely entirely on the cache.
            if cached is None:
                raise RuntimeError(
                    f"No cache found for subject '{sid}' and no model is loaded. "
                    "Either load the model or pre-generate the cache."
                )
            results[sid] = cached
            continue

        missing_layers = _missing_layers(cached, layer_indices)

        if not missing_layers:
            logger.info("  [CACHE] All layers cached for %s — skipping forward pass.", sid)
            results[sid] = cached
            continue

        # ── 3. Build text segments (reuse cached phrases/bold if available) ───
        if cached and "train_phrases" in cached:
            tr_phrases   = cached["train_phrases"]
            tr_bold      = cached["train_bold"]
            tr_run_ids   = cached["train_run_ids"]
            te_phrases   = cached["test_phrases"]
            te_bold      = cached["test_bold"]
            te_run_ids   = cached["test_run_ids"]
        else:
            tr_phrases, tr_bold, tr_run_ids = build_segments(
                subj["meta_train"], subj["X_train"]
            )
            te_phrases, te_bold, te_run_ids = build_segments(
                subj["meta_test"], subj["X_test"]
            )

        # ── 4. Compute missing layers ─────────────────────────────────────────
        logger.info(
            "  Embedding %s — computing layers %s …", sid, missing_layers
        )
        tr_new_embeds = embed_phrases(
            tr_phrases, tokenizer, model, missing_layers, cfg
        )
        te_new_embeds = embed_phrases(
            te_phrases, tokenizer, model, missing_layers, cfg
        )
        logger.info(
            "    %s: %d train segs, %d test segs, %d new layers",
            sid, len(tr_phrases), len(te_phrases), len(missing_layers),
        )

        # ── 5. Merge new layers into (potentially existing) cached data ───────
        subj_data = _merge_subject_data(
            cached=cached,
            tr_phrases=tr_phrases,
            tr_bold=tr_bold,
            tr_run_ids=tr_run_ids,
            te_phrases=te_phrases,
            te_bold=te_bold,
            te_run_ids=te_run_ids,
            tr_new_embeds=tr_new_embeds,
            te_new_embeds=te_new_embeds,
            lang=subj["lang"],
        )

        results[sid] = subj_data

        # ── 6. Flatten to legacy format if only one layer was requested ───────
        if len(layer_indices) == 1:
            results[sid] = _flatten_single_layer(subj_data, layer_indices[0])

        # ── 7. Persist updated cache ──────────────────────────────────────────
        with open(cache_file, "wb") as f:
            pickle.dump(results[sid], f)
        logger.info("  [CACHE] Saved updated embeddings for %s.", sid)

    return results


# ──────────────────────────────────────────────────────────────────────────────
#  Private helpers
# ──────────────────────────────────────────────────────────────────────────────

def _missing_layers(
    cached: Optional[dict], requested: List[int]
) -> List[int]:
    """Return layer indices not yet present in the cache."""
    if cached is None:
        return list(requested)

    train_embeds = cached.get("train_embeds")

    # Legacy single-layer cache: train_embeds is a plain ndarray, not a dict.
    # Treat the stored layer as layer 0 (we don't know the true index).
    # The caller should clear the cache if the sweep target changes.
    if isinstance(train_embeds, np.ndarray):
        # Cannot determine which layer was cached; recompute everything.
        logger.warning(
            "  [CACHE] Legacy single-layer cache detected — "
            "recomputing to build multi-layer format."
        )
        return list(requested)

    if not isinstance(train_embeds, dict):
        return list(requested)

    cached_layers = set(train_embeds.keys())
    return [l for l in requested if l not in cached_layers]


def _merge_subject_data(
    cached: Optional[dict],
    tr_phrases: List[str],
    tr_bold: np.ndarray,
    tr_run_ids: List[Any],
    te_phrases: List[str],
    te_bold: np.ndarray,
    te_run_ids: List[Any],
    tr_new_embeds: Dict[int, np.ndarray],
    te_new_embeds: Dict[int, np.ndarray],
    lang: str,
) -> dict:
    """
    Merge newly computed layer embeddings into an existing (or empty) subject dict.

    The result always stores embeddings in multi-layer format:
        train_embeds / test_embeds : {layer_idx: (N, H) array}
        train_lookup / test_lookup : {layer_idx: {phrase: vec}}
    """
    # Start from the cached dict so we preserve previously computed layers.
    base: dict = {}
    if cached is not None and isinstance(cached.get("train_embeds"), dict):
        base["train_embeds"] = dict(cached["train_embeds"])
        base["test_embeds"]  = dict(cached["test_embeds"])
        base["train_lookup"] = dict(cached["train_lookup"])
        base["test_lookup"]  = dict(cached["test_lookup"])
    else:
        base["train_embeds"] = {}
        base["test_embeds"]  = {}
        base["train_lookup"] = {}
        base["test_lookup"]  = {}

    # Merge newly computed layers.
    for layer_idx, arr in tr_new_embeds.items():
        base["train_embeds"][layer_idx] = arr
        base["train_lookup"][layer_idx] = dict(zip(tr_phrases, arr))

    for layer_idx, arr in te_new_embeds.items():
        base["test_embeds"][layer_idx] = arr
        base["test_lookup"][layer_idx] = dict(zip(te_phrases, arr))

    base.update(
        {
            "train_phrases": tr_phrases,
            "train_run_ids": tr_run_ids,
            "train_bold":    tr_bold,
            "test_phrases":  te_phrases,
            "test_run_ids":  te_run_ids,
            "test_bold":     te_bold,
            "lang":          lang,
        }
    )
    return base


def _flatten_single_layer(subj_data: dict, layer_idx: int) -> dict:
    """
    Convert a multi-layer dict back to the legacy flat format.

    Called when only a single layer was requested so downstream code that
    expects plain ndarrays keeps working without modification.
    """
    out = {k: v for k, v in subj_data.items()
           if k not in ("train_embeds", "test_embeds",
                        "train_lookup", "test_lookup")}
    out["train_embeds"] = subj_data["train_embeds"][layer_idx]
    out["test_embeds"]  = subj_data["test_embeds"][layer_idx]
    out["train_lookup"] = subj_data["train_lookup"][layer_idx]
    out["test_lookup"]  = subj_data["test_lookup"][layer_idx]
    return out