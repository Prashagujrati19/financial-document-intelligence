"""Metrics for statement extraction.

Predictions and gold labels are both {unit, columns, values}; values map a metric
to one number per column. Scoring is per cell (metric x column):

* exact match     - gold cells whose predicted value equals the gold value (2 decimals)
* within 0.5%     - gold cells predicted with relative error at most 0.5%
* precision       - exact matches / predicted cells that have a gold value
                    (cells the gold cannot judge, e.g. a prior-year column without
                    an XBRL source, are not counted either way)
* recall          - exact matches / gold cells
* hallucination   - predicted figures that are not printed anywhere in the input
* unit / columns  - unit, and the list of period columns, exactly right
* json parse rate - output is a JSON object at all
* schema validity - output has the {unit, columns, values} structure that is scored
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from finsight.extraction.nse import NUMBER, parse_number


# European grouping: 1 234 567, 1.234.567 or 1.234,5 (a decimal comma)
GROUPED = re.compile(r"(?<![\d.,])\d{1,3}(?:[   .]\d{3})+(?:,\d+)?(?![\d])")


def printed_numbers(text: str) -> set[float]:
    nums = {round(v, 2) for tok in NUMBER.findall(text) if (v := parse_number(tok)) is not None}
    for tok in GROUPED.findall(text):
        nums.add(round(float(re.sub(r"[   .]", "", tok).replace(",", ".")), 2))
    return nums | {-v for v in nums}


def _cells(values, n_cols: int) -> dict[tuple[str, int], float]:
    cells = {}
    if not isinstance(values, dict):
        return cells
    for metric, vals in values.items():
        if not isinstance(vals, list):
            vals = [vals]
        for i, v in enumerate(vals[:n_cols]):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                cells[(metric, i)] = float(v)
    return cells


def _norm_columns(cols) -> list[tuple] | None:
    if not isinstance(cols, list) or not all(isinstance(c, dict) for c in cols):
        return None
    return [(str(c.get("period_end")), c.get("months")) for c in cols]


@dataclass
class ExtractionScores:
    tol: float = 0.005
    n_examples: int = 0
    parsed_json: int = 0
    valid_schema: int = 0
    unit_correct: int = 0
    columns_correct: int = 0
    gold_cells: int = 0
    scored_predictions: int = 0
    predicted_cells: int = 0
    exact: int = 0
    within_tol: int = 0
    not_in_source: int = 0
    per_metric: dict = field(default_factory=dict)

    def add(self, pred: dict | None, gold: dict, source_text: str) -> None:
        self.n_examples += 1
        n_cols = len(gold["columns"])
        gold_cells = _cells(gold["values"], n_cols)
        self.gold_cells += len(gold_cells)
        for metric, _ in gold_cells:
            self.per_metric.setdefault(metric, [0, 0])[1] += 1
        if not isinstance(pred, dict):
            return
        self.parsed_json += 1
        if not isinstance(pred.get("values"), dict):
            return
        self.valid_schema += 1
        self.unit_correct += pred.get("unit") == gold["unit"]
        self.columns_correct += _norm_columns(pred.get("columns")) == _norm_columns(gold["columns"])

        source = printed_numbers(source_text)
        pred_cells = _cells(pred["values"], n_cols)
        self.predicted_cells += len(pred_cells)
        for key, value in pred_cells.items():
            if value != 0 and round(value, 2) not in source:
                self.not_in_source += 1
            if key not in gold_cells:
                continue
            self.scored_predictions += 1
            g = gold_cells[key]
            if round(value, 2) == round(g, 2):
                self.exact += 1
                self.per_metric[key[0]][0] += 1
            if (abs(value - g) / abs(g) if g else abs(value)) <= self.tol:
                self.within_tol += 1

    def summary(self) -> dict:
        def ratio(a, b):
            return a / b if b else 0.0
        p, r = ratio(self.exact, self.scored_predictions), ratio(self.exact, self.gold_cells)
        return {
            "examples": self.n_examples,
            "gold_cells": self.gold_cells,
            "json_parse_rate": ratio(self.parsed_json, self.n_examples),
            "schema_validity": ratio(self.valid_schema, self.n_examples),
            "unit_accuracy": ratio(self.unit_correct, self.n_examples),
            "column_accuracy": ratio(self.columns_correct, self.n_examples),
            "exact_match": r,
            "within_0.5pct": ratio(self.within_tol, self.gold_cells),
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "hallucination_rate": ratio(self.not_in_source, self.predicted_cells),
            "per_metric_exact": {m: ratio(c, t) for m, (c, t) in sorted(self.per_metric.items())},
        }
