"""Figures for the extraction results.

    python scripts/plot_extraction.py

Reads results/extraction/comparison.json (scripts/compare_extraction.py) and
results/extraction/training_v3.json, and writes comparison.png and
training_v3.png next to them.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results" / "extraction"
MODELS = {"base (schema)": ("Base Qwen3.5-2B, schema-constrained", "#257de0"),
          "v1": ("Fine-tuned v1", "#f47230"),
          "v3": ("Fine-tuned v3", "#00b894")}
SETS = [("report_test", "Tata Motors\nreport pages\n(locked test)"),
        ("gold", "M&M, Maruti\nreport pages\n(development)"),
        ("nse_test", "ITC, NTPC, Titan\nNSE tables"),
        ("nse_test_report", "ITC, NTPC, Titan\nannual-report layout")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def comparison() -> None:
    data = json.loads((RESULTS / "comparison.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    width, gap = 0.26, 0.02
    for j, (key, (label, color)) in enumerate(MODELS.items()):
        xs = [i + (j - 1) * (width + gap) for i in range(len(SETS))]
        ys = [data[s]["models"][key]["exact_match"] for s, _ in SETS]
        ax.bar(xs, ys, width=width, color=color, label=label, zorder=2)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.012, f"{y:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(SETS)), [name for _, name in SETS], fontsize=8.5, color=TEXT)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Exact match, share of figures", color=MUTED, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3,
              labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png")
    plt.close(fig)


def training() -> None:
    history = json.loads((RESULTS / "training_v3.json").read_text(encoding="utf-8"))["history"]
    train = [(h["step"], h["loss"]) for h in history if "loss" in h]
    val = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    ax.plot(*zip(*train), color="#257de0", linewidth=2, zorder=2)
    ax.plot(*zip(*val), color="#f47230", linewidth=2, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("Optimizer step (406 = two epochs)", color=MUTED, fontsize=9)
    ax.set_ylabel("Loss (log scale)", color=MUTED, fontsize=9)
    _style(ax)
    ax.text(train[-1][0] + 6, train[-1][1] * 1.6, "training", color=TEXT, fontsize=8.5, va="center")
    ax.text(val[-1][0] + 6, val[-1][1] * 0.6, "validation (Wipro)", color=TEXT, fontsize=8.5, va="center")
    ax.set_xlim(0, 470)
    fig.tight_layout()
    fig.savefig(RESULTS / "training_v3.png")
    plt.close(fig)


if __name__ == "__main__":
    comparison()
    training()
