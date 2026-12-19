import numpy as np

from finsight.classify.data import normalise, strip_head
from finsight.evaluation.metrics import bootstrap_ci, expected_calibration_error, mcnemar


def test_ece_zero_when_confidence_matches_accuracy():
    # 4 predictions at 75% confidence, 3 of them correct.
    probs = np.array([[0.75, 0.25]] * 4)
    y = np.array([0, 0, 0, 1])
    assert expected_calibration_error(probs, y) == 0.0


def test_ece_overconfident():
    probs = np.array([[1.0, 0.0]] * 4)
    y = np.array([0, 0, 1, 1])
    assert abs(expected_calibration_error(probs, y) - 0.5) < 1e-9


def test_mcnemar_counts_discordant_pairs():
    y = np.array([0, 0, 0, 0, 1])
    a = np.array([0, 0, 1, 1, 1])
    b = np.array([0, 1, 0, 0, 0])
    r = mcnemar(y, a, b)
    assert (r["only_a_correct"], r["only_b_correct"]) == (2, 2)
    assert r["p_value"] == 1.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    pred = np.where(rng.random(500) < 0.9, y, 1 - y)
    acc = lambda a, b: (a == b).mean()  # noqa: E731
    lo, hi = bootstrap_ci(y, pred, acc, n=500)
    assert lo < acc(y, pred) < hi


def test_normalise_replaces_figures():
    assert normalise("Revenue 4,39,695 (1,566) 12.5") == "revenue  0   0   0 "


def test_strip_head():
    assert strip_head("a\nb\nc", lines=2) == "c"
