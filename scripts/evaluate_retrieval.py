"""Compare BM25, dense and hybrid retrieval on the annual-report questions.

Each question is searched within its own report. Metrics are computed on pages:
a retrieved chunk counts for the page it came from.

Usage:
    python scripts/evaluate_retrieval.py [--embedder BAAI/bge-small-en-v1.5] [--name base]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.config import DATA, PAGES_DIR  # noqa: E402
from finsight.evaluation.metrics import bootstrap_ci  # noqa: E402
from finsight.evaluation.retrieval import paired_permutation_test, score_question  # noqa: E402
from finsight.retrieval.index import DEFAULT_EMBEDDER, HybridIndex, chunk_pages, load_pages  # noqa: E402

OUT = ROOT / "results" / "retrieval"
MODES = ["bm25", "dense", "hybrid"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    ap.add_argument("--name", default="base")
    args = ap.parse_args(argv)

    questions = [json.loads(line) for line in (DATA / "labels" / "retrieval_questions.jsonl").open(encoding="utf-8")]
    docs = sorted({q["doc_id"] for q in questions})
    chunks = chunk_pages(load_pages(PAGES_DIR, docs))
    print(f"{len(questions)} questions, {len(docs)} reports, {len(chunks)} chunks")
    index = HybridIndex(chunks, embedder=args.embedder)

    per_mode: dict[str, list[dict]] = {m: [] for m in MODES}
    for q in questions:
        relevant = set(q["relevant_pages"])
        for mode in MODES:
            hits = index.search(q["question"], k=30, mode=mode, doc_ids={q["doc_id"]})
            per_mode[mode].append({"id": q["id"], "kind": q["kind"],
                                   **score_question([c.page_no for c in hits], relevant)})

    summary = {}
    for mode, rows in per_mode.items():
        s = {}
        for metric in rows[0]:
            if metric in ("id", "kind"):
                continue
            vals = np.array([r[metric] for r in rows])
            s[metric] = float(vals.mean())
            if metric in ("recall@5", "mrr"):
                s[f"{metric}_ci95"] = bootstrap_ci(vals, vals, lambda a, _: a.mean())
            for kind in ("narrative", "statement"):
                s.setdefault(kind, {})[metric] = float(np.mean([r[metric] for r in rows if r["kind"] == kind]))
        summary[mode] = s
    mrr = {m: np.array([r["mrr"] for r in rows]) for m, rows in per_mode.items()}
    summary["permutation_tests_mrr"] = {
        "hybrid_vs_bm25": paired_permutation_test(mrr["hybrid"], mrr["bm25"]),
        "hybrid_vs_dense": paired_permutation_test(mrr["hybrid"], mrr["dense"]),
        "dense_vs_bm25": paired_permutation_test(mrr["dense"], mrr["bm25"]),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.name}.json").write_text(json.dumps({"embedder": args.embedder, "summary": summary,
                                                       "per_question": per_mode}, indent=1))
    print(f"{'mode':<8}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR':>7}{'nDCG@10':>9}")
    for mode in MODES:
        s = summary[mode]
        print(f"{mode:<8}{s['recall@1']:>7.3f}{s['recall@5']:>7.3f}{s['recall@10']:>7.3f}{s['mrr']:>7.3f}{s['ndcg@10']:>9.3f}")
    print("permutation p (MRR):", {k: round(v, 4) for k, v in summary["permutation_tests_mrr"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
