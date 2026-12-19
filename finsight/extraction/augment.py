"""Re-render NSE statement tables in other units and number formats.

NSE prints its tables in rupees or lakhs, while annual reports use crores and
millions, with either Indian (1,23,456.78) or international (123,456.78) digit
grouping, and always state the unit above the table. Each training table is
therefore also rendered in other units and styles, with a unit line on top.
Labels are rescaled with the same rounding as the printed figures, so the label
always equals a number visible in the input.
"""

from __future__ import annotations

import copy
import random
import re

from finsight.extraction.nse import METRICS, UNITS, Example, parse_number

UNIT_LINES = {
    "INR crore": ["(₹ in crore)", "(₹ in crores)", "Rupees crores", "(All amounts in ₹ crore, unless otherwise stated)"],
    "INR million": ["(₹ in million)", "(in ₹ million, unless otherwise stated)", "(All amounts in ₹ million)"],
    "INR lakh": ["(₹ in lakh)", "(₹ in lakhs)", "(Rupees in lakhs)"],
    "INR thousand": ["(₹ in thousands)"],
    "INR": ["(Amount in ₹)", "(in ₹)"],
}
# Rows whose figures are not money amounts and must not be rescaled.
NOT_MONEY = re.compile(r"per\s+share|face\s+value|number\s+of\s+shares|\bratios?\b|%", re.I)


def group_indian(whole: str) -> str:
    if len(whole) <= 3:
        return whole
    head, tail = whole[:-3], whole[-3:]
    return re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head) + "," + tail


def format_number(value: float, style: str, decimals: int = 2) -> str:
    text = f"{abs(value):.{decimals}f}"
    whole, _, frac = text.partition(".")
    whole = group_indian(whole) if style == "indian" else f"{int(whole):,}"
    text = whole + (f".{frac}" if frac else "")
    return f"({text})" if value < 0 else text


def _is_value_cell(cell: str) -> bool:
    return bool(cell) and parse_number(cell) is not None


def rescale(example: Example, unit: str, style: str, unit_line: str, decimals: int = 2) -> Example:
    """Copy of `example` with money figures shown in `unit` and formatted in `style`."""
    factor = UNITS[example.unit] / UNITS[unit]
    rows = []
    for row in example.rows:
        label = " ".join(c for c in row if not _is_value_cell(c))
        if NOT_MONEY.search(label) or not any(_is_value_cell(c) for c in row[1:]):
            rows.append(list(row))
            continue
        # The first cell can be a serial number ("1", "2"); only later cells are figures.
        rows.append([row[0]] + [format_number(round(parse_number(c) * factor, decimals), style, decimals)
                                if _is_value_cell(c) else c for c in row[1:]])

    out = copy.deepcopy(example)
    out.rows, out.unit, out.unit_line = rows, unit, unit_line
    out.values = {m: [None if v is None else round(v * factor, decimals) for v in vals]
                  for m, vals in example.values.items()}
    return out


# --------------------------------------------------------------------------- annual-report layout
#
# Annual-report statements differ from NSE tables in ways a model trained only on NSE
# tables gets wrong: a "Note No." column of small integers sits between the line item and
# its figures, the periods are given as column headings ("Year ended 31st March, 2025",
# often just "2025") rather than start/end date rows, labels are padded with leader dots,
# and rows carry no serial numbers. `report_style` re-renders an NSE table that way. The
# figures and labels do not change.

META_ROW = re.compile(r"date of (start|end) of reporting period|whether results are audited|"
                      r"nature of report|\(dd-mm-yyyy\)", re.I)
SERIAL = re.compile(r"^(\d{1,2}|\(?[a-z]{1,3}\)|[A-H])$", re.I)
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]
STATEMENT_TITLES = {
    "profit_loss": ["Statement of Profit and Loss"],
    "balance_sheet": ["Balance Sheet"],
    "cash_flow": ["Statement of Cash Flows", "Cash Flow Statement"],
}


def _date_text(iso: str, rng: random.Random) -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    suffix = "th" if 11 <= d <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    return rng.choice([f"{d}{suffix} {MONTH_NAMES[m - 1]}, {y}", f"{MONTH_NAMES[m - 1]} {d}, {y}",
                       f"{d} {MONTH_NAMES[m - 1]} {y}", f"{d:02d}.{m:02d}.{y}"])


def column_heading(period_end: str, months: int | None, rng: random.Random, year_only: bool) -> str:
    if year_only:
        return period_end[:4]
    when = _date_text(period_end, rng)
    if months is None:
        return rng.choice(["As at ", "As at ", ""]) + when
    span = {3: ["Quarter ended", "Three months ended"], 6: ["Half year ended", "Six months ended"],
            9: ["Nine months ended"], 12: ["Year ended", "For the year ended"]}.get(months, [f"{months} months ended"])
    return f"{rng.choice(span)} {when}"


def _next_ref(kind: str, last: float, rng: random.Random) -> tuple[str, float]:
    """Next entry of a reference column: note numbers ("24", "23.1") or page numbers ("350", "431-432")."""
    if kind == "note":
        last = int(last) + rng.choice([1, 1, 1, 2])
        return (f"{last}.{rng.randint(1, 3)}" if rng.random() < 0.1 else str(last)), last
    last = int(last) + rng.choice([0, 1, 1, 2, 3])
    return (f"{last}-{last + 1}" if rng.random() < 0.15 else str(last)), last


def report_style(example: Example, rng: random.Random) -> Example:
    """Copy of `example` laid out like an annual-report statement page."""
    cols = example.columns
    # A bare year heading ("2025  2024") is only unambiguous for March year-end columns.
    year_only = (all(c.period_end.endswith("-03-31") and c.months in (None, 12) for c in cols)
                 and len({c.period_end for c in cols}) == len(cols) and rng.random() < 0.5)
    # Reference columns between the line item and its figures: a note number, and in some
    # reports also the page the note is on. Neither is a figure of the statement.
    refs = rng.choices([[], ["note"], ["note", "page"]], weights=[0.15, 0.5, 0.35])[0]
    last = {"note": rng.randint(1, 30), "page": rng.randint(110, 520)}
    ref_heads = {"note": ["Note No.", "Notes", "Note"], "page": ["Page No.", "Page no.", "Page"]}
    dots = rng.random() < 0.5
    keep_serials = rng.random() < 0.25

    head = ["Particulars"] + [rng.choice(ref_heads[k]) for k in refs] + \
        [column_heading(c.period_end, c.months, rng, year_only) for c in cols]
    rows = []
    if rng.random() < 0.6:
        scope = next((w for w in ("Consolidated", "Standalone") if w.lower() in example.source.lower()), "")
        title = rng.choice(STATEMENT_TITLES[example.statement])
        rows.append([f"{scope} {title}".strip() if rng.random() < 0.5 else title])
    rows.append(head)
    for row in example.rows:
        text = " ".join(row)
        if META_ROW.search(text) or text.strip().lower().startswith("particulars"):
            continue
        cells = list(row)
        if len(cells) > 1 and SERIAL.match(cells[0].strip()) and not keep_serials:
            cells = cells[1:]
        first_value = next((i for i, c in enumerate(cells) if i > 0 and _is_value_cell(c)), None)
        if first_value is None:
            rows.append(cells)
            continue
        label = " ".join(c for c in cells[:first_value] if c)
        if dots:
            label += " " + "." * rng.randint(8, 60)
        mid = []
        if refs and not NOT_MONEY.search(label) and rng.random() < 0.5:
            for kind in refs:
                text, last[kind] = _next_ref(kind, last[kind], rng)
                mid.append(text)
        rows.append([label] + mid + cells[first_value:])

    out = copy.deepcopy(example)
    out.rows = rows
    out.separator = rng.choice(["  ", "  ", " | "])
    return out


def _label_key(row: list[str]) -> str:
    return re.sub(r"[^a-z]+", " ", " ".join(row[1:2]).lower()).strip()


def comparative(current: Example, prior: Example) -> Example | None:
    """Tables of one company for the same period one year apart, merged into a
    current-period / prior-period table.

    Annual reports print each statement with the previous year alongside; a single NSE
    filing covers one period. The last column of each table is used (the year-to-date
    column of a profit and loss table). Rows are matched on their line-item label (the
    tables change slightly between years); a prior-year label is kept only where that
    figure is printed in the prior-year column of the merged table.
    """
    if prior.unit != current.unit:
        # NSE changed the unit some companies report in between years.
        prior = rescale(prior, current.unit, "indian", "")
    nc, npr = len(current.columns), len(prior.columns)
    ci, pi = nc - 1, npr - 1
    a, b = current.columns[ci], prior.columns[pi]
    if (current.statement != prior.statement or a.months != b.months or a.period_end[4:] != b.period_end[4:]
            or int(a.period_end[:4]) - int(b.period_end[:4]) != 1):
        return None

    prior_rows: dict[str, list[list[str]]] = {}
    for row in prior.rows:
        if len(row) == 2 + npr:
            prior_rows.setdefault(_label_key(row), []).append(row)

    rows, cur_cells, prior_cells = [], set(), set()
    for row in current.rows:
        if len(row) != 2 + nc:
            rows.append(list(row))
            continue
        cur = row[2 + ci]
        match = prior_rows.get(_label_key(row))
        old = (match.pop(0)[2 + pi] if match else "") or "-"  # nil prior-year figures print as a dash
        rows.append(row[:2] + [cur, old])
        cur_cells.add(parse_number(cur) if cur else None)
        prior_cells.add(parse_number(old))

    values = {}
    for metric in (m for m in METRICS if m in current.values or m in prior.values):
        a = (current.values.get(metric) or [None] * nc)[ci]
        b = (prior.values.get(metric) or [None] * npr)[pi]
        a = a if a is not None and a in cur_cells else None
        b = b if b is not None and b in prior_cells else None
        if a is not None or b is not None:
            values[metric] = [a, b]
    if not values:
        return None

    out = copy.deepcopy(current)
    out.rows, out.values = rows, values
    out.columns = [current.columns[ci], prior.columns[pi]]
    return out


def variants(example: Example, n_extra: int, rng: random.Random) -> list[Example]:
    """The original table with a unit line, plus `n_extra` renderings in other units."""
    original = copy.deepcopy(example)
    original.unit_line = rng.choice(UNIT_LINES[example.unit])
    out = [original]
    others = [u for u in ("INR crore", "INR million", "INR lakh") if u != example.unit]
    for unit in rng.sample(others, k=min(n_extra, len(others))):
        style = "international" if unit == "INR million" and rng.random() < 0.7 else rng.choice(["indian", "international"])
        out.append(rescale(example, unit, style, rng.choice(UNIT_LINES[unit])))
    for ex in out:
        ex.separator = rng.choice([" | ", "  "])
    return out
