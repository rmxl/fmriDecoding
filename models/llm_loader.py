"""
Model-agnostic LLM loader.

Supports:
  - Standard HuggingFace models  (``AutoModel``)
  - SentenceTransformers          (``SentenceTransformer``)

The loader returns a ``(tokenizer, model)`` pair.  For SentenceTransformers
the tokenizer is the model's own tokenizer and the model itself wraps the
encoder — downstream code accesses hidden states through the same
``output_hidden_states=True`` interface.
"""

from __future__ import annotations

import logging
from typing import Tuple, Optional, Any

import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

from config.config import PipelineConfig

logger = logging.getLogger(__name__)


def _load_huggingface(cfg: PipelineConfig) -> Tuple[Any, Any]:
    """Load a standard HuggingFace model + tokenizer in the configured dtype."""
    logger.info("[LLM] Loading tokenizer from '%s' …", cfg.model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name,
        trust_remote_code=cfg.trust_remote_code,
    )

    # Llama-family models lack a pad token — fall back to eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("[LLM] pad_token was None → set to eos_token ('%s')", tokenizer.eos_token)

    # Use AutoModelForCausalLM when LoRA is enabled (needs logits for MLM loss),
    # otherwise use AutoModel (embedding extraction only)
    model_cls = AutoModelForCausalLM if cfg.use_lora else AutoModel
    logger.info("[LLM] Loading model (%s) in %s …", model_cls.__name__, cfg.torch_dtype)
    model = model_cls.from_pretrained(
        cfg.model_name,
        torch_dtype=cfg.get_torch_dtype(),
        device_map="auto",
        trust_remote_code=cfg.trust_remote_code,
        low_cpu_mem_usage=True,
    )

    # Tie weights to resolve potential warnings & ensure architecture consistency
    if hasattr(model, "tie_weights"):
        model.tie_weights()

    model.eval()
    return tokenizer, model


def _load_sentence_transformer(cfg: PipelineConfig) -> Tuple[Any, Any]:
    """
    Load a SentenceTransformers model.

    Returns ``(tokenizer, model)`` where ``model`` is the underlying
    ``transformer.auto_model`` so that callers can use
    ``output_hidden_states=True`` uniformly.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for model_type='sentence-transformers'. "
            "Install it with: pip install sentence-transformers"
        ) from exc

    logger.info("[LLM] Loading SentenceTransformer '%s' …", cfg.model_name)
    st_model = SentenceTransformer(cfg.model_name, device=cfg.device)

    # Extract the underlying HF transformer + tokenizer
    tokenizer = st_model.tokenizer
    hf_model = st_model[0].auto_model  # the transformer backbone
    hf_model.eval()
    return tokenizer, hf_model


def load_llm(cfg: PipelineConfig) -> Tuple[Any, Any]:
    """
    Unified entry point — dispatch based on ``cfg.model_type``.

    Returns
    -------
    tokenizer : PreTrainedTokenizerBase (or equivalent)
    model     : PreTrainedModel         (or equivalent)
    """
    loaders = {
        "huggingface": _load_huggingface,
        "sentence-transformers": _load_sentence_transformer,
    }
    loader_fn = loaders.get(cfg.model_type)
    if loader_fn is None:
        raise ValueError(
            f"Unsupported model_type '{cfg.model_type}'. "
            f"Choose from: {list(loaders.keys())}"
        )
    return loader_fn(cfg)
