"""Financial analysis of the figures extracted from annual reports.

Turns the stored, validated figures (finsight/storage/db.py) into one row per
company, scope and fiscal year, in INR crore, and runs the ratios, scores and
red flags of finsight/analysis/ratios.py on them.

A year's figures come from that year's own report. A report also prints the
prior year beside the current one; those figures fill a year for which there is
no report (FY2023 from the FY2024 reports, FY2025 for the demerged Tata Motors
companies) and give opening balances for averages. Figures that failed a
validation check are left out, and every figure keeps the report and pages it
was read from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from finsight.analysis.deep import extended, watch_list
from finsight.analysis.ratios import ratios, red_flags
from finsight.storage.db import Store

CRORE = 1e7

# extraction metric -> field name used by finsight.analysis.ratios
FIELDS = {
    "revenue_from_operations": "revenue",
    "other_income": "other_income",
    "total_income": "total_income",
    "cost_of_materials_consumed": "cost_of_materials",
    "employee_benefit_expense": "employee_expense",
    "finance_costs": "finance_costs",
    "depreciation_and_amortisation": "depreciation",
    "total_expenses": "total_expenses",
    "profit_before_tax": "profit_before_tax",
    "tax_expense": "tax_expense",
    "net_profit": "net_profit",
    "total_assets": "total_assets",
    "current_assets": "current_assets",
    "inventories": "inventories",
    "trade_receivables": "trade_receivables",
    "cash_and_cash_equivalents": "cash",
    "total_equity": "total_equity",
    "borrowings_non_current": "borrowings_non_current",
    "borrowings_current": "borrowings_current",
    "current_liabilities": "current_liabilities",
    "total_liabilities": "total_liabilities",
    "operating_cash_flow": "operating_cash_flow",
    "capital_expenditure": "capex",
}
STOCKS = {"total_assets", "current_assets", "inventories", "trade_receivables", "cash", "total_equity",
          "borrowings_non_current", "borrowings_current", "current_liabilities", "total_liabilities"}


@dataclass
class Source:
    doc_id: str
    page_nos: list[int]
    prior_year_column: bool   # read from the comparative column of the next year's report


@dataclass
class Year:
    company: str
    scope: str
    fiscal_year: int
    figures: dict[str, float | None] = field(default_factory=dict)
    sources: dict[str, Source] = field(default_factory=dict)
    ratios: dict = field(default_factory=dict)
    red_flags: list[str] = field(default_factory=list)
    watch: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"company": self.company, "scope": self.scope, "fiscal_year": self.fiscal_year,
                "figures": self.figures, "ratios": self.ratios, "red_flags": self.red_flags, "watch": self.watch,
                "sources": {k: vars(v) for k, v in self.sources.items()}}


def _fiscal_year(period_end: str | None) -> int | None:
    # Indian companies close their year on 31 March: 2026-03-31 is FY2026
    if not period_end or len(period_end) < 10 or period_end[5:10] != "03-31":
        return None
    return int(period_end[:4])


def _value(metric: str, fact: dict) -> float | None:
    if fact["value_inr"] is None:
        return None
    v = fact["value_inr"] / CRORE
    # capital expenditure is printed as an outflow, in brackets; the ratios take it as a positive amount
    return abs(v) if metric == "capital_expenditure" else v


def collect(store: Store) -> dict[tuple[str, str, int], Year]:
    """Every (company, scope, fiscal year) with its figures and their sources."""
    years: dict[tuple[str, str, int], Year] = {}
    # own-report figures first, so a comparative column never overrides them
    facts = []
    for doc in store.documents():
        for f in store.facts(doc["doc_id"]):
            facts.append((doc, f))
    facts.sort(key=lambda df: df[1]["column_index"] != 0)

    for doc, f in facts:
        name = FIELDS.get(f["metric"])
        fy = _fiscal_year(f["period_end"])
        if name is None or fy is None:
            continue
        flow = f["statement"] != "balance_sheet"
        if flow and f["months"] not in (12, None):
            continue
        own = fy == doc["fiscal_year"]
        if not own and fy != doc["fiscal_year"] - 1:
            continue
        key = (doc["company"], f["scope"], fy)
        year = years.setdefault(key, Year(doc["company"], f["scope"], fy))
        if name in year.figures:
            continue
        value = _value(f["metric"], f)
        if value is None:
            continue
        year.figures[name] = value
        year.sources[name] = Source(doc["doc_id"], f["page_nos"], not own)
    for year in years.values():
        _tax_sign(year.figures)
    return years


def _tax_sign(f: dict) -> None:
    """Take tax printed as a deduction, in brackets, as an expense.

    Some statements print "Tax expense (4,851.93)" under profit before tax. The
    sign is kept only when it is a real credit: when profit before tax plus the
    credit comes closer to net profit than profit before tax less it.
    """
    tax, pbt, np_ = f.get("tax_expense"), f.get("profit_before_tax"), f.get("net_profit")
    if tax is None or tax >= 0 or pbt is None or np_ is None:
        return
    if abs(pbt - abs(tax) - np_) < abs(pbt + abs(tax) - np_):
        f["tax_expense"] = abs(tax)


def analyse(store: Store, scope: str | None = None) -> list[Year]:
    """Ratios and red flags for every company, scope and year with figures."""
    years = collect(store)
    out = []
    for (company, sc, fy), year in sorted(years.items()):
        if scope and sc != scope:
            continue
        prev = years.get((company, sc, fy - 1))
        row = dict(year.figures)
        if prev:
            for name in STOCKS:
                if prev.figures.get(name) is not None:
                    row[f"{name}_opening"] = prev.figures[name]
        prev_row = dict(prev.figures) if prev else None
        year.ratios = ratios(row, prev_row)
        prev_ratios = ratios(prev_row) if prev_row else None
        year.red_flags = red_flags(row, prev_row, year.ratios, prev_ratios)
        more = extended(row, prev_row)
        prev_more = extended(prev_row) if prev_row else None
        year.watch = watch_list(more, prev_more, year.ratios)
        year.ratios.update(more)
        out.append(year)
    return out
