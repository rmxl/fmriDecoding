"""
LoRA (Low-Rank Adaptation) integration via the ``peft`` library.

Responsibilities:
  1. Wrap a base HuggingFace model with LoRA adapters.
  2. Fine-tune the adapted model with a masked-language-modelling objective
     on the stimulus text so that its representations become domain-adapted.
  3. Merge LoRA weights back into the base model for efficient inference.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Any, Optional

from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup

from config.config import PipelineConfig
from data.dataset import build_segments

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  Phrase collection
# ──────────────────────────────────────────────────────────────────────────────

def collect_all_phrases(all_subjects: List[dict]) -> List[str]:
    """Gather every *unique* training text segment across all subjects."""
    seen: set = set()
    phrases: List[str] = []
    for subj in all_subjects:
        segs, _, _ = build_segments(subj["meta_train"], subj["X_train"])
        for p in segs:
            if p not in seen:
                seen.add(p)
                phrases.append(p)
    logger.info("  Collected %d unique training phrases.", len(phrases))
    return phrases


# ──────────────────────────────────────────────────────────────────────────────
#  MLM dataset
# ──────────────────────────────────────────────────────────────────────────────

class PhraseDataset(Dataset):
    """
    Tokenises phrases and produces ``input_ids`` + ``labels`` for MLM training.

    For LLaDA (discrete-diffusion / masked LM) we mask ≈ 15 % of tokens and
    ask the model to reconstruct them, consistent with its pre-training.

    For causal LMs (Llama, etc.) that lack a native ``[MASK]`` token, we
    designate an unused vocabulary slot as a surrogate mask token.  This
    prevents the training from collapsing to near-zero loss (the pre-trained
    model already predicts Le Petit Prince nearly perfectly in causal mode).
    """

    def __init__(self, phrases: List[str], tokenizer: Any, cfg: PipelineConfig):
        self.encodings = tokenizer(
            phrases,
            truncation=True,
            padding="max_length",
            max_length=cfg.lora_max_length,
            return_tensors="pt",
        )
        self.mask_prob = cfg.lora_mask_prob

        # Determine mask token — use native if available, otherwise pick a
        # surrogate (the last token in the vocabulary, which is almost never
        # used in practice for Llama-family models).
        if tokenizer.mask_token_id is not None:
            self.mask_token_id = tokenizer.mask_token_id
        else:
            self.mask_token_id = tokenizer.vocab_size - 1
            logger.info(
                "  [PhraseDataset] No native mask token — using surrogate "
                "token id %d for MLM-style masking.", self.mask_token_id,
            )

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> dict:
        input_ids = self.encodings["input_ids"][idx].clone()
        attention_mask = self.encodings["attention_mask"][idx]
        labels = input_ids.clone()

        # Always apply masking — this is what makes LoRA actually learn
        if self.mask_prob > 0.0:
            prob_matrix = torch.full(input_ids.shape, self.mask_prob)
            prob_matrix[attention_mask == 0] = 0.0              # never mask PAD
            masked_indices = torch.bernoulli(prob_matrix).bool()
            labels[~masked_indices] = -100                       # loss only on masked
            input_ids[masked_indices] = self.mask_token_id
        else:
            # No masking requested — causal LM, just ignore padding
            labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ──────────────────────────────────────────────────────────────────────────────
#  LoRA application
# ──────────────────────────────────────────────────────────────────────────────

def apply_lora(model: nn.Module, cfg: PipelineConfig) -> nn.Module:
    """
    Wrap ``model`` with PEFT LoRA adapters.

    Parameters
    ----------
    model : nn.Module   — base HuggingFace model
    cfg   : PipelineConfig

    Returns
    -------
    lora_model : nn.Module  — model with trainable LoRA parameters
    """
    from peft import LoraConfig, get_peft_model, TaskType

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.lora_target_modules,
        lora_dropout=cfg.lora_dropout,
        bias=cfg.lora_bias,
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    lora_model = get_peft_model(model, lora_cfg)
    lora_model.print_trainable_parameters()
    return lora_model


# ──────────────────────────────────────────────────────────────────────────────
#  LoRA fine-tuning loop
# ──────────────────────────────────────────────────────────────────────────────

def fine_tune_lora(
    lora_model: nn.Module,
    tokenizer: Any,
    phrases: List[str],
    cfg: PipelineConfig,
) -> nn.Module:
    """
    Fine-tune the LoRA-adapted model with MLM on the stimulus phrases,
    then merge the adapter into the base model and return it.

    Returns
    -------
    merged_model : nn.Module  — base model with LoRA weights folded in
    """
    save_path = cfg.out_dir_path / "lora_adapter"

    dataset = PhraseDataset(phrases, tokenizer, cfg)
    loader = DataLoader(dataset, batch_size=cfg.lora_batch_size, shuffle=True)

    total_steps = len(loader) * cfg.lora_epochs
    warmup_steps = int(total_steps * cfg.lora_warmup_ratio)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, lora_model.parameters()),
        lr=cfg.lora_lr,
        weight_decay=cfg.lora_weight_decay,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    lora_model.train()
    logger.info("[LoRA] Fine-tuning for %d epoch(s) …", cfg.lora_epochs)

    for epoch in range(cfg.lora_epochs):
        epoch_loss = 0.0
        pbar = tqdm(
            enumerate(loader), total=len(loader),
            desc=f"LoRA Epoch {epoch + 1}/{cfg.lora_epochs}",
            unit="batch",
        )
        for step, batch in pbar:
            input_ids = batch["input_ids"].to(cfg.device)
            attention_mask = batch["attention_mask"].to(cfg.device)
            labels = batch["labels"].to(cfg.device)

            outputs = lora_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
            )
            logits = outputs.logits  # (B, L, vocab_size)

            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, lora_model.parameters()), 1.0,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        logger.info(
            "  ── Epoch %d complete. Avg loss: %.4f",
            epoch + 1, epoch_loss / len(loader),
        )

    # Save adapter
    save_path.mkdir(parents=True, exist_ok=True)
    lora_model.save_pretrained(str(save_path))
    logger.info("[LoRA] Adapter saved to %s", save_path)

    # Merge and unload
    logger.info("[LoRA] Merging adapter weights into base model …")
    merged_model = lora_model.merge_and_unload()
    merged_model.eval()
    logger.info("[LoRA] Merge complete.")
    return merged_model
