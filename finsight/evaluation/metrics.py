"""Classification metrics with uncertainty estimates."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Gap between confidence and accuracy, averaged over equal-width confidence bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, metric, n: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of `metric(y, pred)` over pages."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        scores.append(metric(y[idx], pred[idx]))
    lo, hi = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def macro_f1(y, pred, labels) -> float:
    return f1_score(y, pred, labels=labels, average="macro", zero_division=0)


def classification_report(y: np.ndarray, probs: np.ndarray, label_names: list[str]) -> dict:
    labels = list(range(len(label_names)))
    pred = probs.argmax(axis=1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    onehot = np.eye(len(labels))[y]
    ap = [float(average_precision_score(onehot[:, k], probs[:, k])) for k in labels]
    f1_fn = lambda a, b: macro_f1(a, b, labels)  # noqa: E731
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_fn(y, pred)),
        "macro_f1_ci95": bootstrap_ci(y, pred, f1_fn),
        "macro_pr_auc": float(np.mean(ap)),
        "ece": expected_calibration_error(probs, y),
        "per_class": {
            name: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                   "pr_auc": ap[k], "support": int(s[k])}
            for k, name in enumerate(label_names)
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact McNemar test on the pages where exactly one of two models is right."""
    a_ok, b_ok = pred_a == y, pred_b == y
    only_a = int((a_ok & ~b_ok).sum())
    only_b = int((~a_ok & b_ok).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": float(p)}
