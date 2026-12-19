"""Measure how well the validation rules catch extraction errors.

Clean statements come from the NSE XBRL labels (the extraction training data in
its original unit). Each statement is checked as-is to measure false alarms,
then once per error type with a single corrupted figure to measure detection. Error types mimic what a reader - human or model - gets wrong:

    unit_slip      figure read in the wrong unit (x100, as lakh vs crore)
    extra_digit    a digit duplicated (x10)
    dropped_digit  a digit lost (/10)
    transposed     two adjacent digits swapped
    sign_flip      bracketed figure read as positive or the reverse
    wrong_row      the figure of a neighbouring row copied

Output: results/validation/injected_errors.json
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.config import PROCESSED  # noqa: E402
from finsight.validation.rules import check_statement  # noqa: E402

OUT = ROOT / "results" / "validation"
ERRORS = ["unit_slip", "extra_digit", "dropped_digit", "transposed", "sign_flip", "wrong_row"]


def transpose(value: float, rng: random.Random) -> float | None:
    digits = f"{abs(value):.0f}"
    pairs = [i for i in range(len(digits) - 1) if digits[i] != digits[i + 1]]
    if not pairs:
        return None
    i = rng.choice(pairs)
    swapped = digits[:i] + digits[i + 1] + digits[i] + digits[i + 2:]
    return float(swapped) * (1 if value >= 0 else -1) + (abs(value) % 1)


def corrupt(values: dict, error: str, rng: random.Random) -> tuple[dict, str] | None:
    """Corrupt one cell of a statement {metric: [value per column]}."""
    cells = [(m, i) for m, vals in values.items() for i, v in enumerate(vals) if v is not None and abs(v) >= 100]
    if not cells:
        return None
    m, col = rng.choice(cells)
    v = values[m][col]
    if error == "unit_slip":
        new = v * 100
    elif error == "extra_digit":
        new = v * 10
    elif error == "dropped_digit":
        new = v / 10
    elif error == "transposed":
        new = transpose(v, rng)
    elif error == "sign_flip":
        new = -v
    else:  # wrong_row
        others = [vals[col] for k, vals in values.items() if k != m and vals[col] is not None and vals[col] != v]
        new = rng.choice(others) if others else None
    if new is None:
        return None
    out = {k: list(vals) for k, vals in values.items()}
    out[m][col] = new
    return out, m


def main() -> int:
    rng = random.Random(0)
    statements = []
    seen = set()
    for split in ("train", "val", "test"):
        for line in (PROCESSED / "extraction" / f"{split}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            table = r["id"].rsplit("_", 1)[0]
            if r["statement"] == "cash_flow" or table in seen:
                continue
            seen.add(table)  # one rendering per table
            target = json.loads(r["messages"][2]["content"])
            values = {m: [None if v is None else float(v) for v in vals] for m, vals in target["values"].items()}
            statements.append((r["statement"], target["columns"], values))

    clean_alarms = sum(bool(check_statement(s, c, v)) for s, c, v in statements)
    detected, total = defaultdict(int), defaultdict(int)
    by_statement = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for statement, cols, values in statements:
        for error in ERRORS:
            res = corrupt(values, error, rng)
            if res is None:
                continue
            bad, metric = res
            hit = any(metric in issue.metrics for issue in check_statement(statement, cols, bad))
            detected[error] += hit
            total[error] += 1
            by_statement[statement][error][0] += hit
            by_statement[statement][error][1] += 1

    result = {
        "statements": len(statements),
        "false_alarm_rate": clean_alarms / len(statements),
        "detection_rate": {e: detected[e] / total[e] for e in ERRORS},
        "overall_detection_rate": sum(detected.values()) / sum(total.values()),
        "by_statement": {s: {e: c[0] / c[1] for e, c in errs.items()} for s, errs in by_statement.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "injected_errors.json").write_text(json.dumps(result, indent=2))
    print(f"clean statements: {len(statements)}   false-alarm rate {result['false_alarm_rate']:.3f}")
    for e in ERRORS:
        print(f"  {e:<14} detected {result['detection_rate'][e]:.3f}   (n={total[e]})")
    print(f"  overall        {result['overall_detection_rate']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
