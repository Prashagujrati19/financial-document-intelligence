"""Build the annual-report extraction gold set.

Statement pages of the Mahindra & Mahindra and Maruti Suzuki FY2025 and FY2026
annual reports are labelled with the audited full-year figures each company
filed on NSE in XBRL. A figure enters the gold set only if, at the report's
printed unit, it appears verbatim on the statement page; this checks every label
against the page itself and drops figures that were later restated or are not
shown on the face of the statement.

Prior-year columns are labelled from the previous year's filing where one was
downloaded (FY2025 for the FY2026 reports).

Only page references and labels are written (data/labels/extraction_gold.jsonl);
page text is rebuilt from data/processed/pages at evaluation time.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.config import DATA, PAGES_DIR  # noqa: E402
from finsight.extraction.blocks import statement_blocks as blocks_from_labels  # noqa: E402
from finsight.extraction.nse import METRICS, NUMBER, UNITS, parse_number, read_xbrl  # noqa: E402

# (report, NSE symbol whose filings label it, fiscal year). Tata Motors was listed as
# TATAMOTORS until its 2025 demerger; NSE now serves those filings under TMPV.
SETS = {
    "dev": (DATA / "labels" / "extraction_gold.jsonl",
            [("MM_FY2025", "M&M", 2025), ("MM_FY2026", "M&M", 2026),
             ("MSIL_FY2025", "MARUTI", 2025), ("MSIL_FY2026", "MARUTI", 2026)]),
    "test": (DATA / "labels" / "extraction_test.jsonl",
             [("TML_FY2025", "TMPV", 2025), ("TMPV_FY2026_demerger_ref", "TMPV", 2026),
              ("TMCV_FY2026_demerger_ref", "TMCV", 2026)]),
}


def load_pages(doc_id: str) -> dict[int, dict]:
    return {p["page_no"]: p for p in map(json.loads, (PAGES_DIR / f"{doc_id}.jsonl").open(encoding="utf-8"))}


def statement_blocks(doc_id: str) -> list[tuple[str, str, list[int]]]:
    """(statement, scope, page_nos) for each statement in a report, from the hand-checked page labels."""
    labels = {int(r["page_no"]): r["label"]
              for r in csv.DictReader((DATA / "labels" / "page_labels.csv").open(encoding="utf-8"))
              if r["doc_id"] == doc_id}
    texts = {n: p["text"] for n, p in load_pages(doc_id).items()}
    return [(b.statement, b.scope, b.page_nos) for b in blocks_from_labels(texts, labels)]


def filing(symbol: str, period_end: str, scope: str) -> Path | None:
    rows = [r for r in csv.DictReader((DATA / "raw" / "nse" / "manifest.csv").open(encoding="utf-8"))
            if r["symbol"] == symbol and r["period_end"] == period_end and r["statement"] == scope
            and r["status"] == "ok"]
    rows.sort(key=lambda r: int(r["seq_id"]))  # latest revision last
    return ROOT / rows[-1]["xbrl_file"] if rows else None


def printed_numbers(text: str) -> set[float]:
    """Figures on the page with the sign they are printed with (brackets mean negative)."""
    return {round(v, 2) for tok in NUMBER.findall(text) if (v := parse_number(tok)) is not None}


def as_printed(value: float, printed: set[float]) -> float | None:
    """XBRL stores some outflows (capex, dividends paid) as positive amounts while the
    statement prints them in brackets. The label follows the page, as the prompt asks."""
    if value in printed:
        return value
    if -value in printed:
        return -value
    return None


LABEL_NOISE = re.compile(r"\.{2,}|\t|^\s*(?:\(?[ivxlc]{1,5}\)?|\(?[a-z]\)|\d{1,2})[.)]?\s+", re.I)


def named_row_conflict(text: str, metric: str, value: float) -> bool:
    """True if the page has a row named exactly like the metric that does not show `value`.

    The XBRL filing and the annual report do not always mean the same line: M&M files
    "Income from operations" as revenue from operations while its statement also has a
    smaller row called "Revenue from operations", and files profit before the share of
    associates as profit before tax. Neither figure is the one right answer for such a
    cell, so it is left out of the gold set.
    """
    phrase = metric.replace("_", " ")
    named = []
    for line in text.splitlines():
        m = NUMBER.search(line)
        if not m:
            continue
        label = LABEL_NOISE.sub(" ", LABEL_NOISE.sub(" ", line[:m.start()]))
        if " ".join(label.lower().split()).strip(" :-") == phrase:
            named.append({round(abs(v), 2) for tok in NUMBER.findall(line) if (v := parse_number(tok)) is not None})
    return bool(named) and not any(round(abs(value), 2) in nums for nums in named)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=sorted(SETS), default="dev")
    args = ap.parse_args(argv)
    OUT, reports = SETS[args.set]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for doc_id, symbol, fy in reports:
        pages = load_pages(doc_id)
        for statement, scope, page_nos in statement_blocks(doc_id):
            text = "\n".join(pages[n]["text"] for n in page_nos)
            printed = printed_numbers(text)
            instant = statement == "balance_sheet"
            columns = [{"period_end": f"{y}-03-31", "months": None if instant else 12} for y in (fy, fy - 1)]
            facts_by_col = []
            for col in columns:
                path = filing(symbol, col["period_end"], scope)
                facts = read_xbrl(path) if path else {}
                facts_by_col.append(facts)

            metrics = [m for m, (_, s) in METRICS.items() if s == statement]
            # Report unit: the scale under which most XBRL figures appear on the page.
            best_unit, best_hits = None, 0
            for unit, scale in UNITS.items():
                hits = sum(1 for m in metrics for f, c in zip(facts_by_col, columns)
                           if (v := f.get(METRICS[m][0], {}).get((c["period_end"], c["months"]))) not in (None, 0)
                           and as_printed(round(v / scale, 2), printed) is not None)
                if hits > best_hits:
                    best_unit, best_hits = unit, hits
            if best_unit is None:
                continue
            scale = UNITS[best_unit]

            values, excluded = {}, []
            for m in metrics:
                row = []
                for j, (f, c) in enumerate(zip(facts_by_col, columns)):
                    v = f.get(METRICS[m][0], {}).get((c["period_end"], c["months"]))
                    shown = None if v is None else round(v / scale, 2)
                    shown = as_printed(shown, printed) if shown not in (None, 0) else None
                    if shown is not None and named_row_conflict(text, m, shown):
                        excluded.append([m, j, shown])
                        shown = None
                    row.append(shown)
                if any(x is not None for x in row):
                    values[m] = row
            records.append({"doc_id": doc_id, "page_nos": page_nos, "statement": statement, "scope": scope,
                            "unit": best_unit, "columns": columns, "values": values, "excluded": excluded})

    with OUT.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    n_values = sum(v is not None for r in records for vals in r["values"].values() for v in vals)
    print(f"{len(records)} statements, {n_values} gold values -> {OUT.relative_to(ROOT)}")
    for r in records:
        filled = sum(v is not None for vals in r["values"].values() for v in vals)
        print(f"  {r['doc_id']:<25} {r['scope']:<13} {r['statement']:<14} pages {r['page_nos']}  {r['unit']:<12} {filled} values")
    print(Counter(m for r in records for m in r["values"]))
    for r in records:
        for m, j, v in r["excluded"]:
            print(f"  excluded {r['doc_id']} {r['scope']} {m} col {j}: filed {v}, row of that name shows another figure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
