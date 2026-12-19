"""Ranking metrics for retrieval, on page-level relevance."""

from __future__ import annotations

import math

import numpy as np


def dedupe_pages(ranked_pages: list[int]) -> list[int]:
    """Keep the first occurrence of each page (several chunks can share a page)."""
    seen, out = set(), []
    for p in ranked_pages:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    """1 if any relevant page is in the top k (hit rate), as each question needs one answering page."""
    return float(any(p in relevant for p in ranked[:k]))


def precision_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    return sum(p in relevant for p in ranked[:k]) / k


def reciprocal_rank(ranked: list[int], relevant: set[int]) -> float:
    for i, p in enumerate(ranked, 1):
        if p in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, p in enumerate(ranked[:k]) if p in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def score_question(ranked_pages: list[int], relevant: set[int]) -> dict[str, float]:
    ranked = dedupe_pages(ranked_pages)
    out = {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in (1, 3, 5, 10)}
    out.update({"precision@5": precision_at_k(ranked, relevant, 5), "mrr": reciprocal_rank(ranked, relevant),
                "ndcg@10": ndcg_at_k(ranked, relevant, 10)})
    return out


def paired_permutation_test(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value for the mean of per-question differences a - b (sign flips)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    observed = abs(d.mean())
    if observed == 0:
        return 1.0
    signs = rng.choice([-1, 1], size=(n, len(d)))
    return float((np.abs((signs * d).mean(axis=1)) >= observed).mean())
