"""Paired comparison of extraction runs, cell by cell.

    python scripts/compare_extraction.py

Reads the saved runs in results/extraction/, scores every gold cell as right or
wrong for each model, and writes results/extraction/comparison.json with

* exact match with a Wilson 95% interval,
* an exact McNemar test for each pair of models on the same cells,
* each model's errors sorted into: figure missing from the output, sign flipped,
  another figure printed on the page (wrong row or column, or a note number),
  and a figure not printed on the page at all.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from statsmodels.stats.contingency_tables import mcnemar  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

from evaluate_extraction import gold_examples, nse_test_examples  # noqa: E402
from finsight.evaluation.extraction import _cells, printed_numbers  # noqa: E402

RESULTS = ROOT / "results" / "extraction"
MODELS = {"base (schema)": "qwen3.5-2b_schema", "v1": "finsight-extractor-v1", "v3": "finsight-extractor-v3"}
SETS = {
    "gold": lambda: gold_examples("extraction_gold"),
    "report_test": lambda: gold_examples("extraction_test"),
    "nse_test": lambda: nse_test_examples("test"),
    "nse_test_report": lambda: nse_test_examples("test_report"),
}


def outcomes(run: dict, sources: dict[str, str]) -> dict[tuple, str]:
    """Each gold cell of a run, keyed (example, metric, column), with its outcome."""
    out = {}
    for rec in run["predictions"]:
        gold = rec["gold"]
        n_cols = len(gold["columns"])
        pred = rec.get("prediction")
        pred_cells = _cells(pred.get("values") if isinstance(pred, dict) else None, n_cols)
        page = printed_numbers(sources[rec["id"]])
        for key, g in _cells(gold["values"], n_cols).items():
            p = pred_cells.get(key)
            if p is None:
                kind = "missing"
            elif round(p, 2) == round(g, 2):
                kind = "correct"
            elif round(-p, 2) == round(g, 2):
                kind = "sign"
            elif round(p, 2) in page:
                kind = "other figure on page"
            else:
                kind = "not on page"
            out[(rec["id"], *key)] = kind
    return out


def main() -> int:
    report = {}
    for set_name, load in SETS.items():
        sources = {e["id"]: e["text"] for e in load()}
        runs = {}
        for label, stem in MODELS.items():
            path = RESULTS / f"{stem}_{set_name}.json"
            if not path.exists():
                continue
            runs[label] = outcomes(json.loads(path.read_text(encoding="utf-8")), sources)
        if not runs:
            continue
        # only the cells every model was scored on, so the comparison is paired
        common = set.intersection(*(set(r) for r in runs.values()))
        entry = {"cells": len(common), "models": {}, "mcnemar": {}}
        for label, res in runs.items():
            right = sum(res[c] == "correct" for c in common)
            lo, hi = proportion_confint(right, len(common), method="wilson")
            errors = {}
            for c in common:
                if res[c] != "correct":
                    errors[res[c]] = errors.get(res[c], 0) + 1
            entry["models"][label] = {"correct": right, "exact_match": round(right / len(common), 4),
                                      "ci95": [round(lo, 4), round(hi, 4)], "errors": errors}
        for a, b in combinations(runs, 2):
            only_a = sum(runs[a][c] == "correct" and runs[b][c] != "correct" for c in common)
            only_b = sum(runs[b][c] == "correct" and runs[a][c] != "correct" for c in common)
            both = sum(runs[a][c] == "correct" and runs[b][c] == "correct" for c in common)
            p = mcnemar([[both, only_a], [only_b, len(common) - both - only_a - only_b]], exact=True).pvalue
            entry["mcnemar"][f"{a} vs {b}"] = {"only_first_right": only_a, "only_second_right": only_b,
                                               "p_value": float(f"{p:.3g}")}
        report[set_name] = entry

        print(f"== {set_name} ({entry['cells']} cells)")
        for label, m in entry["models"].items():
            print(f"  {label:<14} {m['exact_match']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]  errors {m['errors']}")
        for pair, t in entry["mcnemar"].items():
            print(f"  {pair:<22} {t['only_first_right']:>3} vs {t['only_second_right']:<3} p = {t['p_value']}")

    (RESULTS / "comparison.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
