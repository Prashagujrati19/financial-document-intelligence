"""Build the statement-extraction dataset from NSE filings.

Every statement table of every filing becomes one example per rendering (the
original plus two renderings in other units; see finsight/extraction/augment.py).
In the training and validation splits the two extra renderings are also laid out
like annual-report pages (note column, period headings, leader dots), because the
model is used on annual reports, not on NSE tables. Filings of a company for the
same period one year apart are also merged into current-year / prior-year tables,
the way annual reports print each statement.

Companies, not tables, are split: three companies are held out entirely as an
in-domain test set, so test tables come from businesses the model has not seen.
M&M and Maruti are left out altogether: their annual-report pages are the gold
test set, and their March-quarter NSE filings contain the same full-year figures.
All renderings of a table stay in the same split.

Output: data/processed/extraction/{train,val,test,test_report}.jsonl, one chat
example per line. test_report holds the test tables in annual-report layout.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.config import DATA, PROCESSED  # noqa: E402
from finsight.extraction.augment import comparative, report_style, variants  # noqa: E402
from finsight.extraction.nse import build_examples  # noqa: E402
from finsight.extraction.prompt import messages  # noqa: E402

OUT = PROCESSED / "extraction"
TEST_COMPANIES = {"ITC", "TITAN", "NTPC"}
VAL_COMPANIES = {"WIPRO"}
GOLD_COMPANIES = {"M&M", "MARUTI", "TMPV", "TMCV"}  # their annual-report pages are the dev and test sets
EXTRA_RENDERINGS = 2
COMPARATIVE_EXTRA_RENDERINGS = 2
SEED = 7


def main() -> int:
    shuffle_rng = random.Random(SEED)
    manifest = [r for r in csv.DictReader((DATA / "raw" / "nse" / "manifest.csv").open(encoding="utf-8"))
                if r["status"] == "ok"]
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": [], "test_report": []}

    def add(split, row, ex, i):
        splits[split].append({
            "id": f"{Path(row['html_file']).stem}_{ex.statement}_{i}",
            "company": row["symbol"],
            "statement": ex.statement,
            "unit": ex.unit,
            "messages": messages(ex.statement, ex.text, ex.target()),
        })

    by_period: dict[tuple, dict[str, tuple]] = {}
    for row in manifest:
        if row["symbol"] in GOLD_COMPANIES:
            continue
        split = ("test" if row["symbol"] in TEST_COMPANIES
                 else "val" if row["symbol"] in VAL_COMPANIES else "train")
        # Seeded per filing, so a table's renderings do not depend on which other filings are included.
        rng = random.Random(f"{SEED}-{Path(row['html_file']).stem}")
        layout_rng = random.Random(f"{SEED}-layout-{Path(row['html_file']).stem}")
        for example in build_examples(ROOT / row["html_file"], ROOT / row["xbrl_file"]):
            by_period.setdefault((row["symbol"], row["statement"], example.statement), {})[
                row["period_end"]] = (example, row, split)
            renderings = variants(example, EXTRA_RENDERINGS, rng)
            for i, ex in enumerate(renderings):
                if split == "test":
                    # NSE layout, as before, plus the same tables in annual-report layout.
                    add("test", row, ex, i)
                    add("test_report", row, report_style(ex, layout_rng), i)
                else:
                    add(split, row, ex if i == 0 else report_style(ex, layout_rng), i)

    # Current-year / prior-year tables, always in annual-report layout.
    n_comparative = Counter()
    for key, periods in sorted(by_period.items()):
        for period_end, (current, row, split) in sorted(periods.items()):
            prior_end = f"{int(period_end[:4]) - 1}{period_end[4:]}"
            if prior_end not in periods:
                continue
            merged = comparative(current, periods[prior_end][0])
            if merged is None:
                continue
            n_comparative[merged.statement] += 1
            rng = random.Random(f"{SEED}-cmp-{Path(row['html_file']).stem}-{merged.statement}")
            for i, ex in enumerate(variants(merged, COMPARATIVE_EXTRA_RENDERINGS, rng)):
                add("test_report" if split == "test" else split, row, report_style(ex, rng), f"cmp{i}")
    print(f"comparative tables: {dict(n_comparative)}")

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        shuffle_rng.shuffle(rows)
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name:<6}{len(rows):>6} examples  companies {len({r['company'] for r in rows}):>2}  "
              f"{dict(Counter(r['statement'] for r in rows))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
