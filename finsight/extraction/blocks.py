"""Group classified statement pages into statements.

A statement can run over two pages (Tata Motors prints its cash flow statement
over two), and a report has a standalone and a consolidated set. Consecutive
pages with the same statement label form one block; the scope comes from the
page heading.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

STATEMENTS = ("balance_sheet", "profit_loss", "cash_flow")

# Statement titles as printed in Indian, US and IFRS reports. A statement of comprehensive
# income on its own is not the income statement and does not match.
# What may follow a title on its line: a period, a date, a bracket, "(continued)"; not a sentence.
_TAIL = r"\s*(?:$|\(|[-–—]|for\b|as\s+(?:at|of|on)\b|at\b|year|period|\d|continued)"
TITLES = {
    "profit_loss": re.compile(
        r"^(?:the\s+)?(?:(?:group|company|parent|consolidated|standalone|separate)\s+)*(?:"
        r"statements?\s+of\s+(?:consolidated\s+)?(?:operations|income|earnings|"
        r"profit\s+(?:and|or)\s+loss(?:\s+and\s+other\s+comprehensive\s+income)?)|income\s+statements?|"
        r"profit\s+and\s+loss\s+(?:statement|account))" + _TAIL, re.I),
    "balance_sheet": re.compile(
        r"^(?:the\s+)?(?:(?:group|company|parent|consolidated|standalone|separate)\s+)*(?:"
        r"balance\s+sheets?|statements?\s+of\s+(?:consolidated\s+)?financial\s+(?:position|condition))" + _TAIL,
        re.I),
    "cash_flow": re.compile(
        r"^(?:the\s+)?(?:(?:group|company|parent|consolidated|standalone|separate)\s+)*(?:"
        r"statements?\s+of\s+(?:consolidated\s+)?cash\s+flows?|cash\s+flows?\s+statements?)" + _TAIL, re.I),
}
NOTES_TITLE = re.compile(r"^notes?\s+(?:to|forming\s+part\s+of)\s+(?:the\s+)?(?:\w+\s+){0,2}financial\s+statements", re.I)
NUMBER = re.compile(r"\(?\d[\d,]*(?:\.\d+)?\)?")
MIN_FIGURES = 25      # a statement page is mostly figures; an index or an auditor's report is not
HEAD_LINES = 8


def heading_label(text: str) -> str | None:
    """The statement a page's own title names, 'notes' for a notes page, or None."""
    lines = [ln.strip() for ln in text.split("\n")[:HEAD_LINES] if ln.strip()]
    lines = [ln for ln in lines if len(ln) < 120]
    if any(NOTES_TITLE.match(ln) for ln in lines):
        return "notes"
    named = {st for st, pat in TITLES.items() for ln in lines if pat.match(ln)}
    if len(named) != 1 or len(NUMBER.findall(text)) < MIN_FIGURES:
        return None          # an index lists every title; a page of text has few figures
    return named.pop()


def apply_headings(texts: dict[int, str], labels: dict[int, str]) -> dict[int, str]:
    """Page labels with the page titles taking precedence over the classifier.

    The classifier was trained on Indian reports and does not know titles such as
    "Consolidated Statements of Operations"; and it can take a note with a cash flow
    table for a cash flow statement. A statement title at the top of a page full of
    figures, or a notes heading, decides the label; other pages keep the classifier's.
    """
    out = dict(labels)
    found = {n: heading_label(text) for n, text in texts.items()}
    for n, f in found.items():
        if f == "notes" and out.get(n) in STATEMENTS:
            out[n] = "notes"
        elif f in STATEMENTS:
            out[n] = f
    # Where a report titles a statement, an untitled page of it must continue a titled one
    # (a statement over two pages); otherwise it is a note or a summary with a similar table.
    titled = {f for f in found.values() if f in STATEMENTS}
    for n in sorted(out):
        if out[n] in titled and found.get(n) != out[n] and out.get(n - 1) != out[n]:
            out[n] = "other"
    return out


@dataclass
class Block:
    statement: str
    scope: str                       # standalone / consolidated
    page_nos: list[int] = field(default_factory=list)


def page_scope(text: str) -> str:
    head = " ".join(text.split("\n")[:6]).lower()
    return "consolidated" if "consolidated" in head else "standalone"


def statement_blocks(texts: dict[int, str], labels: dict[int, str]) -> list[Block]:
    """Blocks of consecutive pages with the same statement label, in page order.

    texts: page_no -> page text; labels: page_no -> page label.
    """
    blocks: list[Block] = []
    for n in sorted(labels):
        label = labels[n]
        if label not in STATEMENTS:
            continue
        if blocks and blocks[-1].statement == label and blocks[-1].page_nos[-1] == n - 1:
            blocks[-1].page_nos.append(n)
        else:
            blocks.append(Block(label, page_scope(texts[n]), [n]))
    return blocks
