"""Assign a page-type label to every printed page of the annual reports.

Labels: balance_sheet, profit_loss, cash_flow, notes, other.

Statement pages are identified by their title at the top of the page; statements
that run over two pages repeat the title (or carry "contd."), so the same rule
covers continuation pages. Notes start at the "Notes to / forming part of the
financial statements" heading and continue until the next section begins
(auditor's report, the next set of statements, Form AOC-1, AGM notice). The
statement of changes in equity is labelled `other`.

Every statement page found this way was reviewed by hand; corrections are kept in
OVERRIDES so the label file can be regenerated.

Output: data/labels/page_labels.csv
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.config import DATA, PAGES_DIR, list_reports  # noqa: E402

OUT = DATA / "labels" / "page_labels.csv"
HEAD_LINES = 6

PREFIX = r"^(?:\d+\s+)?(?:consolidated\s+|standalone\s+)?"
STATEMENT_TITLES = {
    "balance_sheet": re.compile(PREFIX + r"balance\s+sheet\b", re.I),
    "profit_loss": re.compile(PREFIX + r"statement\s+of\s+(?:consolidated\s+|standalone\s+)?profit\s+(?:and|&)\s+loss\b", re.I),
    "cash_flow": re.compile(PREFIX + r"(?:cash\s+flow\s+statement|statement\s+of\s+(?:consolidated\s+|standalone\s+)?cash\s+flows?)\b", re.I),
}
NOTES_START = re.compile(r"^notes\s+(?:to|forming\s+part\s+of)\b.*financial\s+statements", re.I)
SECTION_END = re.compile(
    r"^(?:independent\s+auditor|(?:form\s*(?:no\.?\s*)?)?aoc-?1|notice\b|statement\s+pursuant\s+to"
    r"|(?:consolidated\s+|standalone\s+)?statement\s+of\s+changes\s+in\s+equity"
    r"|registered\s+office|investor\s+relations|cin:)",
    re.I,
)
# Section dividers and blank pages carry almost no text.
MIN_NOTES_CHARS = 200

# A statement continued on a page without its title is recognised by the rows
# that close it.
CLOSING_ROWS = {
    "balance_sheet": re.compile(r"total\s+equity\s+and\s+liabilities", re.I),
    "profit_loss": re.compile(r"earnings\s+per\s+(?:equity\s+|ordinary\s+)?share", re.I),
    "cash_flow": re.compile(r"cash\s+and\s+cash\s+equivalents\s+at\s+the\s+end|financing\s+activities", re.I),
}

# (doc_id, printed_page) -> label, for pages the rules get wrong.
OVERRIDES: dict[tuple[str, int], str] = {}


def head(text: str) -> list[str]:
    return [line.strip() for line in text.split("\n")[:HEAD_LINES]]


def statement_label(text: str) -> str | None:
    """Label of the statement whose title opens the page, if any.

    Titles start with a capital letter, which keeps out sentences that merely
    mention a statement ("...the consolidated cash flow statement:").
    """
    for line in head(text):
        title = re.sub(r"^\d+\s+", "", line)
        if not title[:1].isupper():
            continue
        for label, pattern in STATEMENT_TITLES.items():
            if pattern.search(title):
                return label
    return None


def is_notes_start(text: str) -> bool:
    return any(NOTES_START.search(line) for line in head(text))


def is_section_end(text: str) -> bool:
    return any(SECTION_END.search(line) for line in head(text))


def label_document(pages: list[dict]) -> list[str]:
    labels: list[str] = []
    in_notes = False
    for p in pages:
        text = p["text"]
        prev = labels[-1] if labels else None
        label = statement_label(text)
        if is_notes_start(text):
            in_notes = True
            label = "notes"
        elif label:
            in_notes = False
        elif prev in CLOSING_ROWS and not is_section_end(text) and CLOSING_ROWS[prev].search(text):
            label = prev
        elif in_notes and is_section_end(text):
            in_notes = False
            label = "other"
        else:
            label = "notes" if in_notes and len(text) >= MIN_NOTES_CHARS else "other"
        labels.append(label)
    return labels


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for report in list_reports():
        pages = [json.loads(line) for line in (PAGES_DIR / f"{report.doc_id}.jsonl").open(encoding="utf-8")]
        for p, label in zip(pages, label_document(pages)):
            label = OVERRIDES.get((report.doc_id, p["printed_page"]), label)
            rows.append({"doc_id": report.doc_id, "page_no": p["page_no"],
                         "printed_page": p["printed_page"], "label": label})

    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["doc_id", "page_no", "printed_page", "label"])
        writer.writeheader()
        writer.writerows(rows)

    by_doc: dict[str, Counter] = {}
    for r in rows:
        by_doc.setdefault(r["doc_id"], Counter())[r["label"]] += 1
    labels = ["balance_sheet", "profit_loss", "cash_flow", "notes", "other"]
    print(f"{'report':<26}" + "".join(f"{lab:>15}" for lab in labels))
    for doc, c in by_doc.items():
        print(f"{doc:<26}" + "".join(f"{c[lab]:>15}" for lab in labels))
    total = Counter(r["label"] for r in rows)
    print(f"{'total':<26}" + "".join(f"{total[lab]:>15}" for lab in labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
