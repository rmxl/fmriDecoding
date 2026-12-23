"""
Utility functions — logging, result saving, and plotting.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.config import PipelineConfig


# ──────────────────────────────────────────────────────────────────────────────
#  Logging
# ──────────────────────────────────────────────────────────────────────────────

def setup_logging(cfg: PipelineConfig) -> None:
    """
    Configure root logger with a consistent format.

    Outputs go to both ``stderr`` and a log file in ``cfg.out_dir_path``.
    """
    log_level = getattr(logging, cfg.log_level.upper(), logging.INFO)

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers = [logging.StreamHandler(sys.stdout)]

    # File handler
    log_file = cfg.out_dir_path / "pipeline.log"
    handlers.append(logging.FileHandler(str(log_file), mode="a", encoding="utf-8"))

    logging.basicConfig(
        level=log_level,
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
        force=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Summary table
# ──────────────────────────────────────────────────────────────────────────────

def print_summary_table(
    results_df: pd.DataFrame,
    cfg: PipelineConfig,
    label: str = "",
) -> None:
    """Pretty-print the averaged results table (AVG rows only)."""
    avg_df = results_df[results_df["subject"] == "AVG"].copy()
    avg_df = avg_df[["condition", "top1", "top5", "top10", "mrr", "pairwise_acc"]]
    avg_df.columns = ["Condition", "Top-1", "Top-5", "Top-10", "MRR", "Pairwise Acc"]

    title = f"  SUMMARY TABLE — Averaged Across Subjects  ({cfg.model_name})"
    if label:
        title += f"  [{label.upper()}]"

    print("\n" + "═" * 80)
    print(title)
    if cfg.use_lora:
        print(
            f"  LoRA: r={cfg.lora_r}, alpha={cfg.lora_alpha}, "
            f"targets={cfg.lora_target_modules}"
        )
    if cfg.use_it:
        print(
            f"  IT: r={cfg.it_lora_r}, alpha={cfg.it_lora_alpha}, "
            f"epochs={cfg.it_epochs}"
        )
    print(
        f"  Eval: windows (size={cfg.window_size}, stride={cfg.stride}) "
        f"| layer {cfg.embed_layer}  | decoder={cfg.decoder_type}"
    )
    print("═" * 80)
    print(avg_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("═" * 80 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
#  Result persistence
# ──────────────────────────────────────────────────────────────────────────────

def save_results(
    results_df: pd.DataFrame,
    cfg: PipelineConfig,
    prefix: str = "",
) -> None:
    """Save full results to CSV and averaged metrics to JSON."""
    tag = f"{prefix}_" if prefix else ""

    csv_path = cfg.out_dir_path / f"{tag}all_results.csv"
    results_df.to_csv(csv_path, index=False)
    logging.getLogger(__name__).info("[SAVE] Results CSV → %s", csv_path)

    avg_df = results_df[results_df["subject"] == "AVG"]
    json_path = cfg.out_dir_path / f"{tag}avg_metrics.json"
    avg_df.to_json(json_path, orient="records", indent=2)
    logging.getLogger(__name__).info("[SAVE] Avg metrics JSON → %s", json_path)


# ──────────────────────────────────────────────────────────────────────────────
#  Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_results(
    results_df: pd.DataFrame,
    cfg: PipelineConfig,
    prefix: str = "",
) -> None:
    """
    Generate and save three figures:
      1. Grouped bar chart of Top-1 / Top-5 / Top-10 / MRR per condition
      2. Per-subject Top-1 heatmap
      3. Pairwise accuracy bar chart

    Gracefully skips if matplotlib / seaborn are not available.
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logging.getLogger(__name__).warning(
            "matplotlib/seaborn not installed — skipping plots."
        )
        return

    tag = f"{prefix}_" if prefix else ""
    sns.set_style("whitegrid")
    palette = sns.color_palette("Set2", 4)

    avg_df = results_df[results_df["subject"] == "AVG"].copy()
    conditions = avg_df["condition"].tolist()
    x = np.arange(len(conditions))
    width = 0.22

    # ── Figure 1: Grouped bar chart ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, avg_df["top1"].values, width, label="Top-1", color=palette[0])
    ax.bar(x, avg_df["top5"].values, width, label="Top-5", color=palette[1])
    ax.bar(x + width, avg_df["top10"].values, width, label="Top-10", color=palette[2])
    ax.bar(x + 2 * width, avg_df["mrr"].values, width, label="MRR", color=palette[3])
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(conditions, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(
        f"fMRI Decoding Metrics per Condition  ({cfg.model_name})\n"
        f"w={cfg.window_size} stride={cfg.stride} · layer {cfg.embed_layer}",
        fontsize=12,
    )
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=10)
    plt.tight_layout()
    path1 = cfg.out_dir_path / f"{tag}metrics_bar_chart.png"
    fig.savefig(path1, dpi=150)
    plt.close(fig)
    logging.getLogger(__name__).info("[PLOT] Saved → %s", path1)

    # ── Figure 2: Per-subject heatmap (Top-1) ────────────────────────────────
    subj_df = results_df[results_df["subject"] != "AVG"]
    pivot = subj_df.pivot_table(
        index="subject", columns="condition", values="top1", aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="YlOrRd",
        linewidths=0.5, ax=ax, vmin=0, vmax=1,
    )
    ax.set_title(
        f"Top-1 Accuracy per Subject × Condition  ({cfg.model_name})", fontsize=12,
    )
    plt.tight_layout()
    path2 = cfg.out_dir_path / f"{tag}per_subject_heatmap.png"
    fig.savefig(path2, dpi=150)
    plt.close(fig)
    logging.getLogger(__name__).info("[PLOT] Saved → %s", path2)

    # ── Figure 3: Pairwise accuracy ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(
        conditions,
        avg_df["pairwise_acc"].values,
        color=sns.color_palette("pastel", len(conditions)),
    )
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_ylabel("Pairwise Accuracy", fontsize=12)
    ax.set_title(
        f"Pairwise Accuracy per Condition  ({cfg.model_name})", fontsize=12,
    )
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=10)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=9,
        )
    plt.tight_layout()
    path3 = cfg.out_dir_path / f"{tag}pairwise_accuracy.png"
    fig.savefig(path3, dpi=150)
    plt.close(fig)
    logging.getLogger(__name__).info("[PLOT] Saved → %s", path3)
