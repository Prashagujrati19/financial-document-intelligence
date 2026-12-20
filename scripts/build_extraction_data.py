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

With --international the set also takes in the statements of US 10-K reports and
European ESEF reports (finsight/extraction/ixbrl.py; downloaded by
scripts/download_sec_filings.py and scripts/download_esef_filings.py), written to
data/processed/extraction_v4 with the second prompt version. These are split by
company as well: Tesla and seven other US companies, and about a tenth of the
European companies, are held out entirely (test_intl.jsonl).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
from finsight.extraction import ixbrl  # noqa: E402

OUT = PROCESSED / "extraction"
TEST_COMPANIES = {"ITC", "TITAN", "NTPC"}
VAL_COMPANIES = {"WIPRO"}
GOLD_COMPANIES = {"M&M", "MARUTI", "TMPV", "TMCV"}  # their annual-report pages are the dev and test sets
EXTRA_RENDERINGS = 2
COMPARATIVE_EXTRA_RENDERINGS = 2
SEED = 7

INTL_TEST_TICKERS = {"TSLA", "F", "KO", "PFE", "CAT", "XOM", "NFLX", "DUK"}
INTL_VAL_TICKERS = {"GM", "HD"}
MAX_PROMPT_CHARS = 9000   # about 3,000 tokens of table, leaving room for the reply within 3,840


def esef_split(lei: str) -> str:
    bucket = int(hashlib.md5(lei.encode()).hexdigest(), 16) % 10
    return "test_intl" if bucket == 0 else "val" if bucket == 1 else "train"


def international(version: int, keep=None) -> list[tuple[str, dict]]:
    """(split, record) for every statement table of the downloaded 10-K and ESEF reports.

    keep(company, name) -> bool limits the reports used."""
    sources = []
    sec = DATA / "raw" / "ixbrl" / "sec" / "manifest.csv"
    if sec.exists():
        for r in csv.DictReader(sec.open(encoding="utf-8")):
            split = ("test_intl" if r["ticker"] in INTL_TEST_TICKERS
                     else "val" if r["ticker"] in INTL_VAL_TICKERS else "train")
            sources.append((split, "US", r["ticker"], r["file"], r["company"]))
    esef = DATA / "raw" / "ixbrl" / "esef" / "manifest.csv"
    if esef.exists():
        for r in csv.DictReader(esef.open(encoding="utf-8")):
            sources.append((esef_split(r["lei"]), r["country"], r["lei"], r["file"], r["company"]))

    out, skipped, seen = [], Counter(), set()
    for split, country, company, file, name in sources:
        path = ROOT / file
        if keep is not None and not keep(company, name):
            continue
        if not path.exists() or (company, Path(file).stem) in seen:
            continue
        seen.add((company, Path(file).stem))   # a company listed in two countries is filed under both
        try:
            examples = ixbrl.build_examples(path, source=file)
        except Exception as e:  # a malformed report should not stop the build
            print(f"  skipped {file}: {e}")
            continue
        if not examples:
            skipped["no statement tables"] += 1
        for ex in examples:
            if len(ex.text) > MAX_PROMPT_CHARS:
                skipped["too long"] += 1
                continue
            out.append((split, {
                "id": f"{Path(file).stem}_{ex.statement}_{len(out)}",
                "company": company, "country": country, "statement": ex.statement, "unit": ex.unit,
                "messages": messages(ex.statement, ex.text, ex.target(), version=version),
            }))
    print(f"international: {len(sources)} reports, {len(out)} tables, skipped {dict(skipped)}")
    return out


def write_unseen() -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    from download_esef_filings import SKIP_NAME
    out_dir = PROCESSED / "extraction_v4"
    known = {json.loads(line)["company"] for name in ("train", "val")
             for line in (out_dir / f"{name}.jsonl").open(encoding="utf-8")}
    rows = [r for split, r in international(2, keep=lambda c, n: c not in known and not SKIP_NAME.search(n))]
    with (out_dir / "test_unseen.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"test_unseen {len(rows):>5} examples  companies {len({r['company'] for r in rows})}  "
          f"countries {dict(Counter(r['country'] for r in rows))}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--international", action="store_true",
                    help="add 10-K and ESEF statements and use the second prompt version")
    ap.add_argument("--unseen", action="store_true",
                    help="write extraction_v4/test_unseen.jsonl only: statements of every downloaded company "
                         "that is in neither train.jsonl nor val.jsonl of extraction_v4 (reports downloaded "
                         "after the training set was built); the other files are left as they are")
    args = ap.parse_args()
    if args.unseen:
        return write_unseen()
    version = 2 if args.international else 1
    out_dir = PROCESSED / "extraction_v4" if args.international else OUT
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
            "messages": messages(ex.statement, ex.text, ex.target(), version=version),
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

    if args.international:
        splits["test_intl"] = []
        for split, record in international(version):
            splits[split].append(record)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        shuffle_rng.shuffle(rows)
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name:<11}{len(rows):>6} examples  companies {len({r['company'] for r in rows}):>2}  "
              f"{dict(Counter(r['statement'] for r in rows))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
