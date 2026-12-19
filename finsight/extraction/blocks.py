"""Group classified statement pages into statements.

A statement can run over two pages (Tata Motors prints its cash flow statement
over two), and a report has a standalone and a consolidated set. Consecutive
pages with the same statement label form one block; the scope comes from the
page heading.
"""

from __future__ import annotations

from dataclasses import dataclass, field

STATEMENTS = ("balance_sheet", "profit_loss", "cash_flow")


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
