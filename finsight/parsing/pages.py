"""Split annual-report PDFs into printed pages.

Several reports are laid out as two-page spreads (one PDF page holds two printed
pages side by side). Each PDF page wider than it is tall is split down the middle
so that every record, and every citation built on it, refers to a single printed
page.

Printed page numbers sit in the header or footer, but their position differs by
publisher, and some footers also carry navigation numbers (section start pages)
that repeat on every page. Numbers are therefore read from the header/footer
bands, values that repeat across many pages are discarded, and the remaining
candidates are resolved against the previous page number. Pages without a usable
number get previous + 1 and are marked as inferred.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass

import pymupdf

# Header/footer band height as a fraction of the page height.
BAND = 0.08
# A span that is only a number, optionally beside a "|" separator: "45", "Report 2024-25 | 46".
PAGE_NUMBER = re.compile(r"^(?:[^|]*\|\s*)?(\d{1,3})(?:\s*\|[^|]*)?$")


@dataclass
class Page:
    doc_id: str
    page_no: int               # 1-based position among the document's printed pages
    pdf_page: int              # 1-based page of the PDF file
    side: str                  # "full", "left" or "right"
    printed_page: int | None
    printed_page_source: str   # "detected", "inferred" or "none"
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def split_rects(page: pymupdf.Page) -> list[tuple[str, pymupdf.Rect]]:
    """Return the printed-page regions of a PDF page."""
    r = page.rect
    if r.width <= r.height:
        return [("full", r)]
    mid = r.x0 + r.width / 2
    return [
        ("left", pymupdf.Rect(r.x0, r.y0, mid, r.y1)),
        ("right", pymupdf.Rect(mid, r.y0, r.x1, r.y1)),
    ]


def page_text(page: pymupdf.Page, clip: pymupdf.Rect, row_tolerance: float = 3.0) -> str:
    """Text of a region in reading order, one visual row per line.

    Lines whose vertical centres are within `row_tolerance` points form one row,
    so a statement row keeps its label and figures together
    ("Revenue from operations  1  4,39,695  4,37,928"). PyMuPDF's own `sort=True`
    is not used: it drops zero-width characters, and some reports encode the
    second letter of the "fi"/"ti" ligatures that way ("Proft", "actvites").
    """
    lines = []
    for block in page.get_text("dict", clip=clip)["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                x0, y0, _, y1 = line["bbox"]
                lines.append(((y0 + y1) / 2, x0, text))
    lines.sort()

    rows: list[list[tuple[float, str]]] = []
    last_y = None
    for y, x, text in lines:
        if last_y is None or y - last_y > row_tolerance:
            rows.append([])
            last_y = y
        rows[-1].append((x, text))
    text = "\n".join("  ".join(t for _, t in sorted(row)) for row in rows)
    # Rupee fonts in older reports map the ₹ glyph to the backtick.
    return text.replace("`", "₹")


def number_candidates(page: pymupdf.Page, clip: pymupdf.Rect) -> list[int]:
    """Numbers that could be the printed page number of the region `clip`."""
    band = clip.height * BAND
    found = []
    for block in page.get_text("dict", clip=clip)["blocks"]:
        for line in block.get("lines", []):
            y0, y1 = line["bbox"][1], line["bbox"][3]
            if y0 > clip.y0 + band and y1 < clip.y1 - band:
                continue
            for span in line["spans"]:
                m = PAGE_NUMBER.match(span["text"].strip())
                if m:
                    found.append(int(m.group(1)))
    return found


def resolve_page_numbers(candidates: list[list[int]]) -> list[tuple[int | None, str]]:
    """Choose one printed page number per page from its candidates.

    Values seen on more than 5% of pages (navigation numbers, years in a running
    header) are ignored. When several candidates remain, the one continuing the
    sequence from the previous page wins.
    """
    freq = Counter(v for c in candidates for v in set(c))
    limit = max(3, 0.05 * len(candidates))

    resolved: list[tuple[int | None, str]] = []
    prev: int | None = None
    for cands in candidates:
        cands = [v for v in cands if freq[v] <= limit]
        choice = None
        if prev is not None and prev + 1 in cands:
            choice = prev + 1
        elif len(cands) == 1:
            choice = cands[0]
        elif cands:
            target = prev + 1 if prev is not None else 0
            choice = min(cands, key=lambda v: abs(v - target))

        if choice is not None:
            prev = choice
            resolved.append((choice, "detected"))
        elif prev is not None:
            prev += 1
            resolved.append((prev, "inferred"))
        else:
            resolved.append((None, "none"))
    return _repair_outliers(resolved)


def _repair_outliers(resolved: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    """Replace a single number that breaks an otherwise continuous sequence.

    Reports occasionally misprint a header (a page between 75 and 77 printed as
    "05"). When the neighbours on both sides agree, the middle value is inferred.
    """
    out = list(resolved)
    for i in range(1, len(out) - 1):
        prev, cur, nxt = out[i - 1][0], out[i][0], out[i + 1][0]
        if None in (prev, cur, nxt):
            continue
        if cur != prev + 1 and nxt == prev + 2:
            out[i] = (prev + 1, "inferred")
    return out


def pdf_page_map(pdf_path) -> list[int]:
    """The PDF page of each printed page, in order: the page numbering of extract_pages
    without reading any text."""
    with pymupdf.open(pdf_path) as doc:
        return [i for i, page in enumerate(doc, start=1) for _ in split_rects(page)]


def extract_pages(pdf_path, doc_id: str) -> list[Page]:
    """Read a PDF into printed pages with text and printed page numbers."""
    doc = pymupdf.open(pdf_path)
    regions = []  # (pdf_page, side, text, candidates)
    for i, page in enumerate(doc, start=1):
        for side, rect in split_rects(page):
            text = page_text(page, rect)
            regions.append((i, side, text, number_candidates(page, rect)))
    doc.close()

    numbers = resolve_page_numbers([r[3] for r in regions])
    return [
        Page(doc_id=doc_id, page_no=n, pdf_page=pdf_page, side=side,
             printed_page=printed, printed_page_source=source, text=text)
        for n, ((pdf_page, side, text, _), (printed, source)) in enumerate(zip(regions, numbers), start=1)
    ]
