"""Figures for the extraction results.

    python scripts/plot_extraction.py

Reads results/extraction/comparison.json (scripts/compare_extraction.py),
training_v3.json, the v3 and v4 evaluation files and tesla_fy2025.json, and writes
comparison.png, training_v3.png and international.png next to them.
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


INTL_MODELS = {"v3": ("Fine-tuned v3", "#00b894"), "v4": ("Fine-tuned v4", "#6c5ce7")}
INTL_SETS = [("intl_test", "Held-out European\ncompanies\n(15 statements)"),
             ("intl_unseen", "Companies from\nunseen countries\n(231 statements,\nschema output)"),
             ("tesla", "Tesla 10-K,\nfull pipeline\n(21 lines)"),
             ("report_test", "Tata Motors\nreport pages\n(locked test)")]


def _intl_scores(model: str, name: str) -> tuple[float, float]:
    """(exact match, precision) of a model on a set, free-form JSON output."""
    if name == "tesla":
        t = json.loads((RESULTS / "tesla_fy2025.json").read_text(encoding="utf-8"))["models"][f"finsight-extractor-{model}"]
        reported = t["correct"] + t["wrong"] + t["not_printed_but_reported"]
        return t["correct"] / (t["correct"] + t["wrong"] + t["missing"]), t["correct"] / reported
    # the unseen-country set was run schema-constrained for both models
    file = f"finsight-extractor-{model}_{'schema_' if name == 'intl_unseen' else ''}{name}.json"
    s = json.loads((RESULTS / file).read_text(encoding="utf-8"))["summary"]
    return s["exact_match"], s["precision"]


def international() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150, sharey=True)
    width, gap = 0.36, 0.03
    for ax, k, title in zip(axes, (0, 1), ("Printed figures extracted exactly (exact match)",
                                           "Reported figures that are right (precision)")):
        for j, (key, (label, color)) in enumerate(INTL_MODELS.items()):
            xs = [i + (j - 0.5) * (width + gap) for i in range(len(INTL_SETS))]
            ys = [_intl_scores(key, s)[k] for s, _ in INTL_SETS]
            ax.bar(xs, ys, width=width, color=color, label=label, zorder=2)
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.012, f"{y:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        ax.set_xticks(range(len(INTL_SETS)), [n for _, n in INTL_SETS], fontsize=7.5, color=TEXT)
        ax.set_title(title, fontsize=9, color=TEXT)
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="upper center", ncol=2, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS / "international.png")
    plt.close(fig)


if __name__ == "__main__":
    comparison()
    training()
    international()
