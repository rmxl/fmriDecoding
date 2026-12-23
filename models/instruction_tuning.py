"""
Instruction Tuning (IT) integration for the fMRI decoding pipeline.

Instruction tuning refines the task interface of a frozen LLM so that
its representations are better suited for brain-alignment tasks.

Per the course proposal (§3.2):
  - IT should use small, high-quality supervision sets from transcripts
  - IT should stay in scope — adapting a backbone to a narrowly defined task
  - IT should NOT hide a weak base representation

This module provides:
  1. ``build_it_dataset`` — creates instruction-formatted training data
  2. ``apply_instruction_tuning`` — fine-tunes the LLM with IT
  3. The IT pipeline entry point used by ``train_it.py``
"""

from __future__ import annotations

import logging
from typing import Any, List

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from config.config import PipelineConfig
from data.dataset import build_segments

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  Instruction-formatted dataset
# ──────────────────────────────────────────────────────────────────────────────

INSTRUCTION_TEMPLATE = (
    "Below is a segment of text from a story that a subject listened to "
    "while undergoing fMRI scanning. Represent the semantic content of "
    "this text in a way that captures the neural representation:\n\n"
    "Text: {text}\n\n"
    "Semantic representation:"
)


class InstructionDataset(Dataset):
    """
    Wraps stimulus phrases in an instruction format for IT fine-tuning.

    Each sample becomes:
        Input:  INSTRUCTION_TEMPLATE.format(text=phrase)
        Label:  The original phrase (causal LM objective on the response)

    This teaches the model to process brain-relevant text in a structured
    task format without drifting from the real evaluation target.
    """

    def __init__(self, phrases: List[str], tokenizer: Any, cfg: PipelineConfig):
        self.tokenizer = tokenizer
        self.max_length = cfg.it_max_length

        # Build instruction-formatted inputs
        self.inputs = []
        for phrase in phrases:
            full_text = INSTRUCTION_TEMPLATE.format(text=phrase) + " " + phrase
            self.inputs.append(full_text)

        # Tokenize all at once
        self.encodings = tokenizer(
            self.inputs,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Build labels: mask instruction prefix (only train on response)
        self.labels = self.encodings["input_ids"].clone()
        for i, phrase in enumerate(phrases):
            # Find where the response starts
            prefix = INSTRUCTION_TEMPLATE.format(text=phrase) + " "
            prefix_ids = tokenizer(
                prefix, truncation=True, max_length=self.max_length,
                return_tensors="pt",
            )["input_ids"][0]
            prefix_len = len(prefix_ids)
            # Mask prefix in labels
            self.labels[i, :prefix_len] = -100
            # Also mask padding
            pad_mask = self.encodings["attention_mask"][i] == 0
            self.labels[i, pad_mask] = -100

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


# ──────────────────────────────────────────────────────────────────────────────
#  Phrase collection (same as LoRA module)
# ──────────────────────────────────────────────────────────────────────────────

def collect_all_phrases_it(all_subjects: List[dict]) -> List[str]:
    """Gather every unique training text segment across all subjects."""
    seen: set = set()
    phrases: List[str] = []
    for subj in all_subjects:
        segs, _, _ = build_segments(subj["meta_train"], subj["X_train"])
        for p in segs:
            if p not in seen:
                seen.add(p)
                phrases.append(p)
    logger.info("  [IT] Collected %d unique training phrases.", len(phrases))
    return phrases


# ──────────────────────────────────────────────────────────────────────────────
#  IT fine-tuning with LoRA
# ──────────────────────────────────────────────────────────────────────────────

def apply_instruction_tuning(
    model: Any,
    tokenizer: Any,
    phrases: List[str],
    cfg: PipelineConfig,
) -> Any:
    """
    Fine-tune the model using instruction tuning.

    Uses LoRA adapters internally (IT + LoRA combined) to keep the
    parameter-efficient approach consistent with the course requirements.

    Steps:
      1. Apply LoRA adapters to the model
      2. Train with instruction-formatted data
      3. Merge and return

    Parameters
    ----------
    model     : base CausalLM model
    tokenizer : corresponding tokenizer
    phrases   : list of stimulus text segments
    cfg       : PipelineConfig

    Returns
    -------
    merged_model : model with IT-adapted weights merged in
    """
    from peft import LoraConfig, get_peft_model, TaskType

    save_path = cfg.out_dir_path / "it_adapter"

    # ── Apply LoRA ────────────────────────────────────────────────────────────
    lora_cfg = LoraConfig(
        r=cfg.it_lora_r,
        lora_alpha=cfg.it_lora_alpha,
        target_modules=cfg.lora_target_modules,
        lora_dropout=cfg.lora_dropout,
        bias=cfg.lora_bias,
        task_type=TaskType.CAUSAL_LM,
    )
    it_model = get_peft_model(model, lora_cfg)
    it_model.print_trainable_parameters()

    # ── Build dataset ─────────────────────────────────────────────────────────
    dataset = InstructionDataset(phrases, tokenizer, cfg)
    loader = DataLoader(
        dataset, batch_size=cfg.it_batch_size, shuffle=True,
    )

    total_steps = len(loader) * cfg.it_epochs
    warmup_steps = int(total_steps * cfg.it_warmup_ratio)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, it_model.parameters()),
        lr=cfg.it_lr,
        weight_decay=cfg.it_weight_decay,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    it_model.train()
    logger.info("[IT] Instruction tuning for %d epoch(s) …", cfg.it_epochs)

    for epoch in range(cfg.it_epochs):
        epoch_loss = 0.0
        pbar = tqdm(
            enumerate(loader), total=len(loader),
            desc=f"IT Epoch {epoch + 1}/{cfg.it_epochs}",
            unit="batch",
        )
        for step, batch in pbar:
            input_ids = batch["input_ids"].to(cfg.device)
            attention_mask = batch["attention_mask"].to(cfg.device)
            labels = batch["labels"].to(cfg.device)

            outputs = it_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits

            # Shift for causal LM loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, it_model.parameters()), 1.0,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        logger.info(
            "  ── IT Epoch %d complete. Avg loss: %.4f",
            epoch + 1, epoch_loss / max(len(loader), 1),
        )

    # ── Save adapter ──────────────────────────────────────────────────────────
    save_path.mkdir(parents=True, exist_ok=True)
    it_model.save_pretrained(str(save_path))
    logger.info("[IT] Adapter saved to %s", save_path)

    # ── Merge and unload ──────────────────────────────────────────────────────
    logger.info("[IT] Merging adapter weights into base model …")
    merged_model = it_model.merge_and_unload()
    merged_model.eval()
    logger.info("[IT] Merge complete.")
    return merged_model
