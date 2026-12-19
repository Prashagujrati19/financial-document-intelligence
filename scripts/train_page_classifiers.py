"""Train and evaluate the page classifiers.

Models: TF-IDF logistic regression, TF-IDF MLP (from scratch), DistilBERT.
Every neural model is trained with several seeds; the per-seed spread is reported
next to bootstrap confidence intervals. Each model is also evaluated on the test
pages with their first six lines removed, which hides statement titles and shows
whether a model relies on them.

Outputs (results/page_classification/):
    results.json     all metrics
    summary.md       tables for the README
    confusion.png    test confusion matrices
    errors.csv       test pages misclassified by at least one model

Usage:
    python scripts/train_page_classifiers.py [--seeds 0 1 2] [--skip-bert]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.classify.data import LABELS, load_pages, split, strip_head  # noqa: E402
from finsight.classify.models import DistilBertClassifier, TfidfLogReg, TfidfMLP  # noqa: E402
from finsight.evaluation.metrics import (classification_report, expected_calibration_error,  # noqa: E402
                                         mcnemar)

OUT = ROOT / "results" / "page_classification"
CHECKPOINT = ROOT / "checkpoints" / "page_classifier_distilbert"

MLP_ABLATIONS = {
    "mlp": {},
    "mlp_no_class_weights": {"weighted": False},
    "mlp_no_dropout": {"dropout": 0.0},
    "mlp_vocab_2k": {"vocab": 2000},
    "mlp_wide_512_128": {"hidden": (512, 128)},
}

# Settings chosen on the validation pages. Without oversampling the 10-20 training pages per
# statement class are not enough and the model labels every statement page as cash flow.
BERT_CONFIGS = {
    "distilbert": {"epochs": 5, "lr": 3e-5, "oversample": 200},
    "distilbert_no_oversampling": {"epochs": 4, "lr": 3e-5},
}


def evaluate(model, test, test_stripped, **kw) -> dict:
    t0 = time.time()
    probs = model.predict_proba(test.texts, **kw)
    seconds = time.time() - t0
    report = classification_report(test.y, probs, LABELS)
    report["pages_per_second"] = len(test) / seconds
    report["titles_removed"] = classification_report(
        test_stripped.y, model.predict_proba(test_stripped.texts, **kw), LABELS)
    return report, probs


def seed_summary(runs: list[dict]) -> dict:
    out = {}
    for key in ("accuracy", "macro_f1", "macro_pr_auc", "ece"):
        vals = [r[key] for r in runs]
        out[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    vals = [r["titles_removed"]["macro_f1"] for r in runs]
    out["titles_removed_macro_f1"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--skip-bert", action="store_true")
    args = ap.parse_args(argv)

    pages = load_pages()
    train, val, test = split(pages)
    test_stripped = test.subset(range(len(test)))
    test_stripped.texts = [strip_head(t) for t in test.texts]
    print(f"train {len(train)}  val {len(val)}  test {len(test)}")

    results = {"split": {name: {"pages": len(s), "per_class": np.bincount(s.y, minlength=len(LABELS)).tolist()}
                         for name, s in (("train", train), ("val", val), ("test", test))},
               "labels": LABELS, "models": {}}
    preds = {}

    # 1. Logistic regression -------------------------------------------------
    lr = TfidfLogReg().fit(train, val)
    report, probs = evaluate(lr, test, test_stripped)
    report["C"] = lr.C
    results["models"]["logreg"] = {"runs": [report], "summary": seed_summary([report])}
    preds["logreg"] = probs.argmax(1)
    print(f"logreg     macro-F1 {report['macro_f1']:.3f}  (titles removed {report['titles_removed']['macro_f1']:.3f})")

    # 2. MLP and ablations ---------------------------------------------------
    for name, overrides in MLP_ABLATIONS.items():
        runs = []
        for seed in args.seeds:
            m = TfidfMLP(seed=seed, **overrides).fit(train, val)
            report, probs = evaluate(m, test, test_stripped)
            report["ece_uncalibrated"] = expected_calibration_error(m.predict_proba(test.texts, calibrated=False), test.y)
            report.update(seed=seed, temperature=m.temperature, params=m.n_params,
                          epochs_run=len(m.history), history=m.history)
            runs.append(report)
            if name == "mlp" and seed == args.seeds[0]:
                preds["mlp"] = probs.argmax(1)
        results["models"][name] = {"config": {k: list(v) if isinstance(v, tuple) else v for k, v in overrides.items()},
                                   "runs": runs, "summary": seed_summary(runs)}
        s = results["models"][name]["summary"]
        print(f"{name:<22} macro-F1 {s['macro_f1']['mean']:.3f} ± {s['macro_f1']['std']:.3f}"
              f"  (titles removed {s['titles_removed_macro_f1']['mean']:.3f})")

    # 3. DistilBERT ------------------------------------------------------------
    if not args.skip_bert:
        for name, config in BERT_CONFIGS.items():
            runs = []
            for seed in args.seeds:
                m = DistilBertClassifier(seed=seed, **config).fit(train, val)
                report, probs = evaluate(m, test, test_stripped)
                report["ece_uncalibrated"] = expected_calibration_error(m.predict_proba(test.texts, calibrated=False), test.y)
                report.update(seed=seed, temperature=m.temperature, params=m.n_params,
                              train_seconds=m.train_seconds, history=m.history)
                runs.append(report)
                print(f"{name} seed {seed}  macro-F1 {report['macro_f1']:.3f}  ({m.train_seconds / 60:.1f} min)")
                if name == "distilbert" and seed == args.seeds[0]:
                    preds["distilbert"] = probs.argmax(1)
                    CHECKPOINT.mkdir(parents=True, exist_ok=True)
                    m.model.save_pretrained(CHECKPOINT)
                    m.tok.save_pretrained(CHECKPOINT)
                    (CHECKPOINT / "temperature.json").write_text(json.dumps({"temperature": m.temperature}))
            results["models"][name] = {"config": config, "runs": runs, "summary": seed_summary(runs)}

    # Paired comparisons on the test pages ----------------------------------
    names = list(preds)
    results["mcnemar"] = {f"{a}_vs_{b}": mcnemar(test.y, preds[a], preds[b])
                          for i, a in enumerate(names) for b in names[i + 1:]}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    write_errors(test, preds)
    write_summary(results)
    plot_confusions(results, names)
    print(f"results written to {OUT.relative_to(ROOT)}")
    return 0


def write_errors(test, preds) -> None:
    wrong = [i for i in range(len(test)) if any(p[i] != test.y[i] for p in preds.values())]
    with (OUT / "errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "page_no", "label", *preds, "first_line"])
        for i in wrong:
            first = next((line for line in test.texts[i].split("\n") if line.strip()), "")[:100]
            w.writerow([test.doc_ids[i], test.page_nos[i], LABELS[test.y[i]],
                        *(LABELS[p[i]] for p in preds.values()), first])


def write_summary(results) -> None:
    lines = ["Mean ± sd over seeds; the bootstrap 95% CI is for the first seed.", "",
             "| Model | Params | Macro-F1 | 95% CI (seed 0) | Accuracy | Macro PR-AUC | ECE | Macro-F1, titles removed |",
             "|---|---|---|---|---|---|---|---|"]
    for name, m in results["models"].items():
        s, r0 = m["summary"], m["runs"][0]
        lo, hi = r0["macro_f1_ci95"]
        params = f"{r0['params'] / 1e6:.1f}M" if "params" in r0 else "—"
        seeds = f" ± {s['macro_f1']['std']:.3f}" if len(m["runs"]) > 1 else ""
        lines.append(f"| {name} | {params} | {s['macro_f1']['mean']:.3f}{seeds} | {lo:.3f}–{hi:.3f} "
                     f"| {s['accuracy']['mean']:.3f} | {s['macro_pr_auc']['mean']:.3f} | {s['ece']['mean']:.3f} "
                     f"| {s['titles_removed_macro_f1']['mean']:.3f} |")
    lines += ["", "Per-class F1 on the test reports (first seed):", "",
              "| Model | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for name, m in results["models"].items():
        pc = m["runs"][0]["per_class"]
        lines.append(f"| {name} | " + " | ".join(f"{pc[label]['f1']:.3f}" for label in LABELS) + " |")
    lines += ["", "McNemar tests (exact, first seed):", "", "| Comparison | Only first correct | Only second correct | p |",
              "|---|---|---|---|"]
    for k, v in results["mcnemar"].items():
        lines.append(f"| {k.replace('_vs_', ' vs ')} | {v['only_a_correct']} | {v['only_b_correct']} | {v['p_value']:.3g} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_confusions(results, names) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short = ["BS", "P&L", "CF", "Notes", "Other"]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    for ax, name in zip(np.atleast_1d(axes), names):
        cm = np.array(results["models"][name]["runs"][0]["confusion_matrix"])
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(short)):
            for j in range(len(short)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(len(short)), short)
        ax.set_yticks(range(len(short)), short)
        ax.set_xlabel("predicted")
        ax.set_title(name)
    np.atleast_1d(axes)[0].set_ylabel("true")
    fig.tight_layout()
    fig.savefig(OUT / "confusion.png", dpi=150)


if __name__ == "__main__":
    sys.exit(main())
