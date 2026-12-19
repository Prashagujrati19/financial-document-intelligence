"""Build the retrieval evaluation questions for the annual reports.

Two kinds of question, each with the pages that answer it:

* narrative - dividend, employees, CSR obligation, contingent liabilities and
  credit rating. Answer pages were found by searching the parsed text for the
  answering passage and checked by hand; every page that states the answer is
  listed (a dividend appears in the board's report, the notes and the AGM notice).
* statement - one question per financial statement, answered by the statement
  pages in data/labels/page_labels.csv.

Retrieval is evaluated within the report a question is about, as when a user
asks about one company's report. Page numbers are `page_no` (position in the
parsed report), not printed page numbers.

Output: data/labels/retrieval_questions.jsonl
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.config import DATA, PAGES_DIR, get_report  # noqa: E402

OUT = DATA / "labels" / "retrieval_questions.jsonl"

TEMPLATES = {
    "dividend": "What dividend per share did the Board of {company} recommend for {fy}?",
    "employees": "How many permanent employees did {company} have at the end of {fy}?",
    "csr": "What was the CSR obligation of {company} for {fy}, calculated as two percent of average net profit?",
    "contingent": "What claims against {company} not acknowledged as debts are disclosed as contingent liabilities in {fy}?",
    "rating": "What credit ratings did {company} hold in {fy}?",
}

# doc_id -> topic -> answer pages (page_no), checked by hand.
NARRATIVE: dict[str, dict[str, list[int]]] = {
    "MM_FY2024": {"dividend": [99, 491, 530], "employees": [249], "csr": [136, 137], "contingent": [373, 471]},
    "MM_FY2025": {"dividend": [94, 467, 494], "employees": [230], "csr": [129, 130], "contingent": [355, 448],
                  "rating": [94]},
    "MM_FY2026": {"dividend": [103, 232, 525], "employees": [252], "csr": [141, 142, 143], "contingent": [377, 474]},
    "MSIL_FY2024": {"dividend": [41, 45, 338, 416], "employees": [252], "csr": [156, 157], "contingent": [367, 447]},
    "MSIL_FY2025": {"dividend": [42, 45, 344, 425], "employees": [258], "csr": [178], "contingent": [376, 458]},
    "MSIL_FY2026": {"dividend": [51, 392, 472], "employees": [300], "csr": [206, 207], "contingent": [424, 503]},
    "TML_FY2024": {"dividend": [321, 425], "employees": [168], "csr": [150, 151], "contingent": [349, 447]},
    "TML_FY2025": {"dividend": [357, 462], "employees": [187, 188], "csr": [172, 173], "contingent": [386, 485],
                   "rating": [57]},
}

STATEMENT_QUESTIONS = {
    "profit_loss": "What was the {scope} revenue from operations and profit for the year of {company} in {fy}?",
    "balance_sheet": "What were the {scope} total assets and total equity of {company} at the end of {fy}?",
    "cash_flow": "What was the {scope} net cash generated from operating activities of {company} in {fy}?",
}


def statement_pages(doc_id: str) -> dict[tuple[str, str], list[int]]:
    """(statement, scope) -> page_nos, from the page labels."""
    text = {p["page_no"]: p["text"] for p in map(json.loads, (PAGES_DIR / f"{doc_id}.jsonl").open(encoding="utf-8"))}
    out: dict[tuple[str, str], list[int]] = {}
    for r in csv.DictReader((DATA / "labels" / "page_labels.csv").open(encoding="utf-8")):
        if r["doc_id"] != doc_id or r["label"] not in STATEMENT_QUESTIONS:
            continue
        n = int(r["page_no"])
        head = " ".join(text[n].split("\n")[:6]).lower()
        scope = "consolidated" if "consolidated" in head else "standalone"
        out.setdefault((r["label"], scope), []).append(n)
    return out


def main() -> int:
    questions = []
    for doc_id, topics in NARRATIVE.items():
        report = get_report(doc_id)
        fy = f"{report.fy} ({report.fiscal_year - 1}-{str(report.fiscal_year)[2:]})"
        for topic, pages in topics.items():
            questions.append({"id": f"{doc_id}_{topic}", "doc_id": doc_id, "kind": "narrative", "topic": topic,
                              "question": TEMPLATES[topic].format(company=report.company, fy=fy),
                              "relevant_pages": pages})
        for (statement, scope), pages in sorted(statement_pages(doc_id).items()):
            questions.append({"id": f"{doc_id}_{scope}_{statement}", "doc_id": doc_id, "kind": "statement",
                              "topic": statement,
                              "question": STATEMENT_QUESTIONS[statement].format(scope=scope, company=report.company, fy=fy),
                              "relevant_pages": pages})

    with OUT.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    kinds = {k: sum(q["kind"] == k for q in questions) for k in ("narrative", "statement")}
    print(f"{len(questions)} questions {kinds} -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
