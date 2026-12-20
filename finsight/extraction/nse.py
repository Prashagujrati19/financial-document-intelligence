"""Training examples for statement extraction from NSE quarterly filings.

Each NSE filing contains the same results twice: an HTML statement (what a reader
sees) and an XBRL instance (the same facts, machine-readable). The HTML tables
become model inputs and the XBRL facts become their labels.

One example is built per statement table (profit and loss, balance sheet, cash
flow). The label lists each metric's value for every column of the table, in
the unit the table is printed in. The unit is not stated in the HTML; it is
recovered by checking which scale makes the XBRL values appear verbatim in the
table, and a metric is labelled only if its value is printed in the table. The
labels can therefore always be read off the input; nothing has to be computed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from lxml import etree, html

# Canonical metric -> XBRL element (in-capmkt taxonomy) and the statement it belongs to.
METRICS: dict[str, tuple[str, str]] = {
    "revenue_from_operations": ("RevenueFromOperations", "profit_loss"),
    "other_income": ("OtherIncome", "profit_loss"),
    "total_income": ("Income", "profit_loss"),
    "cost_of_materials_consumed": ("CostOfMaterialsConsumed", "profit_loss"),
    "employee_benefit_expense": ("EmployeeBenefitExpense", "profit_loss"),
    "finance_costs": ("FinanceCosts", "profit_loss"),
    "depreciation_and_amortisation": ("DepreciationDepletionAndAmortisationExpense", "profit_loss"),
    "total_expenses": ("Expenses", "profit_loss"),
    # printed by US GAAP and IFRS statements; Indian statements have no such lines
    "cost_of_revenue": (None, "profit_loss"),
    "gross_profit": (None, "profit_loss"),
    "operating_income": (None, "profit_loss"),
    "profit_before_tax": ("ProfitBeforeTax", "profit_loss"),
    "tax_expense": ("TaxExpense", "profit_loss"),
    "net_profit": ("ProfitLossForPeriod", "profit_loss"),
    "total_assets": ("Assets", "balance_sheet"),
    "current_assets": ("CurrentAssets", "balance_sheet"),
    "inventories": ("Inventories", "balance_sheet"),
    "trade_receivables": ("TradeReceivablesCurrent", "balance_sheet"),
    "cash_and_cash_equivalents": ("CashAndCashEquivalents", "balance_sheet"),
    "total_equity": ("Equity", "balance_sheet"),
    "borrowings_non_current": ("BorrowingsNoncurrent", "balance_sheet"),
    "borrowings_current": ("BorrowingsCurrent", "balance_sheet"),
    "current_liabilities": ("CurrentLiabilities", "balance_sheet"),
    "total_liabilities": ("Liabilities", "balance_sheet"),
    "operating_cash_flow": ("CashFlowsFromUsedInOperatingActivities", "cash_flow"),
    "capital_expenditure": ("PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities", "cash_flow"),
}

# Display scales, largest first.
UNITS = {"INR crore": 1e7, "INR million": 1e6, "INR lakh": 1e5, "INR thousand": 1e3, "INR": 1.0}

TABLE_MARKERS = {
    "profit_loss": re.compile(r"revenue\s+from\s+operations", re.I),
    "balance_sheet": re.compile(r"non-current\s+assets", re.I),
    "cash_flow": re.compile(r"statement\s+of\s+cash\s+flows", re.I),
}
NUMBER = re.compile(r"\(?-?[\d,]+(?:\.\d+)?\)?")


@dataclass
class Column:
    period_end: str
    months: int | None  # None for balance-sheet instants

    def as_dict(self) -> dict:
        return {"period_end": self.period_end, "months": self.months}


@dataclass
class Example:
    source: str                       # path of the HTML file
    statement: str                    # profit_loss / balance_sheet / cash_flow
    rows: list[list[str]]             # table cells
    unit: str
    columns: list[Column]
    values: dict[str, list[float | None]] = field(default_factory=dict)
    unit_line: str = ""               # e.g. "(₹ in crore)"; NSE tables do not state their unit
    separator: str = " | "            # annual-report page text separates cells with spaces

    @property
    def text(self) -> str:
        body = render(self.rows, self.separator)
        return f"{self.unit_line}\n{body}" if self.unit_line else body

    def target(self) -> dict:
        return {"statement": self.statement, "unit": self.unit,
                "columns": [c.as_dict() for c in self.columns], "values": self.values}


# --------------------------------------------------------------------------- XBRL

def _months(start: str, end: str) -> int:
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    return (e.year - s.year) * 12 + e.month - s.month + 1


def read_xbrl(path: Path, elements: set[str] | None = None) -> dict[str, dict[tuple, float]]:
    """element -> {(period_end, months): value in rupees}, dimensionless contexts only.

    `elements` defaults to the extraction metrics.
    """
    root = etree.parse(str(path)).getroot()
    contexts = {}
    for ctx in root.iter("{http://www.xbrl.org/2003/instance}context"):
        if ctx.find(".//{http://xbrl.org/2006/xbrldi}explicitMember") is not None:
            continue
        get = lambda tag: ctx.findtext(f".//{{http://www.xbrl.org/2003/instance}}{tag}")  # noqa: E731
        if get("instant"):
            contexts[ctx.get("id")] = (get("instant"), None)
        elif get("startDate") and get("endDate"):
            contexts[ctx.get("id")] = (get("endDate"), _months(get("startDate"), get("endDate")))

    wanted = elements or {element for element, _ in METRICS.values() if element}
    facts: dict[str, dict[tuple, float]] = {}
    for el in root:
        if not isinstance(el.tag, str):
            continue
        name = etree.QName(el).localname
        if name in wanted and el.get("contextRef") in contexts and el.text and el.text.strip():
            facts.setdefault(name, {})[contexts[el.get("contextRef")]] = float(el.text)
    return facts


# --------------------------------------------------------------------------- HTML

def _cell_text(cell) -> str:
    return " ".join(cell.text_content().split())


def read_tables(path: Path) -> dict[str, list[list[str]]]:
    """statement -> rows of cell texts, for the three financial statement tables."""
    doc = html.parse(str(path)).getroot()
    tables = {}
    for table in doc.iter("table"):
        rows = [[_cell_text(c) for c in tr.xpath("./td|./th")] for tr in table.iter("tr")]
        rows = [r for r in rows if any(r)]
        flat = " ".join(" ".join(r) for r in rows[:15])
        for statement, marker in TABLE_MARKERS.items():
            if statement not in tables and marker.search(flat):
                tables[statement] = rows
                break
    return tables


def render(rows: list[list[str]], separator: str = " | ") -> str:
    """Rows as text, empty cells dropped."""
    return "\n".join(separator.join(c for c in r if c) for r in rows)


def parse_number(token: str) -> float | None:
    """'(1,23,456.70)' -> -123456.7; Indian and international grouping both accepted."""
    t = token.strip()
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()").replace(",", "")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", t):
        return None
    v = float(t)
    return -v if neg else v


def _iso_date(text: str) -> str | None:
    """'30-09-2025' or '30-Sep-2025' -> '2025-09-30'."""
    for fmt in ("%d-%m-%Y", "%d-%b-%Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def _columns(rows: list[list[str]]) -> list[Column]:
    """Read the reporting-period rows that head every NSE statement table."""
    starts = ends = None
    for r in rows[:8]:
        label = " ".join(r).lower()
        dates = [d for c in r if (d := _iso_date(c))]
        if "date of start of reporting period" in label:
            starts = dates
        elif "date of end of reporting period" in label:
            ends = dates
    if not ends:
        return []
    return [Column(e, _months(s, e) if s else None)
            for s, e in zip(starts or [None] * len(ends), ends)]


def _choose_unit(values_rupees: list[float], printed: set[float]) -> str | None:
    best, best_hits = None, 0
    for unit, scale in UNITS.items():
        hits = sum(1 for v in values_rupees if v != 0 and round(v / scale, 2) in printed)
        if hits > best_hits:
            best, best_hits = unit, hits
    return best


def build_examples(html_path: Path, xbrl_path: Path) -> list[Example]:
    facts = read_xbrl(xbrl_path)
    examples = []
    for statement, rows in read_tables(html_path).items():
        columns = _columns(rows)
        if not columns:
            continue
        if statement == "balance_sheet":  # balance sheet figures are at an instant
            columns = [Column(c.period_end, None) for c in columns]
        printed = {round(v, 2) for r in rows for c in r[1:] for tok in NUMBER.findall(c)
                   if (v := parse_number(tok)) is not None}
        printed |= {-v for v in printed}

        metrics = [m for m, (el, s) in METRICS.items() if s == statement and el]
        raw = [facts.get(METRICS[m][0], {}).get((c.period_end, c.months)) for m in metrics for c in columns]
        unit = _choose_unit([v for v in raw if v is not None], printed)
        if unit is None:
            continue
        scale = UNITS[unit]

        values = {}
        for m in metrics:
            row = []
            for c in columns:
                v = facts.get(METRICS[m][0], {}).get((c.period_end, c.months))
                shown = None if v is None else round(v / scale, 2)
                row.append(shown if shown is not None and (shown in printed or shown == 0) else None)
            if any(x is not None for x in row):
                values[m] = row
        if values:
            examples.append(Example(str(html_path), statement, rows, unit, columns, values))
    return examples
