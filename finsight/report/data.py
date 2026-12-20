"""Everything a company report shows, gathered from the database.

The report covers one company and one scope (consolidated or standalone) over
every fiscal year with figures. Each figure carries its source, and source pages
are given as the page numbers printed in the annual report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from finsight.analysis.reports import Source, Year, analyse
from finsight.analysis.valuation import Relative, Valuation, compare, latest_years, load_quotes, value_all
from finsight.report.money import Money, for_currency
from finsight.storage.db import Store

STATEMENT_NAMES = {"balance_sheet": "balance sheet", "profit_loss": "statement of profit and loss",
                   "cash_flow": "cash flow statement"}


@dataclass
class HeldBack:
    doc_id: str
    statement: str
    metrics: list[str]
    message: str


@dataclass
class CompanyReport:
    company: str
    scope: str
    years: list[Year]
    printed: dict[str, dict[int, int | None]]       # doc_id -> PDF page -> printed page
    documents: dict[str, dict]                      # doc_id -> document row
    held_back: list[HeldBack] = field(default_factory=list)
    other_scope: list[Year] = field(default_factory=list)   # the same company, the other scope
    peers: list[Year] = field(default_factory=list)         # latest year of every other company
    valuation: Valuation | None = None                      # price multiples, consolidated only
    relative: Relative | None = None                        # the same against sector peers
    peer_values: list[Valuation] = field(default_factory=list)

    @property
    def other_scope_name(self) -> str:
        return "standalone" if self.scope == "consolidated" else "consolidated"

    @property
    def money(self) -> Money:
        """The unit the report shows amounts in: INR crore, or millions of the company's currency."""
        return for_currency(self.years[-1].currency)

    @property
    def latest(self) -> Year:
        return self.years[-1]

    @property
    def previous(self) -> Year | None:
        return self.years[-2] if len(self.years) > 1 else None

    @property
    def focus(self) -> Year:
        """The latest year with revenue: the year compared with the previous one and with peers."""
        for y in reversed(self.years):
            if y.figures.get("revenue") is not None:
                return y
        return self.latest

    @property
    def focus_previous(self) -> Year | None:
        i = self.years.index(self.focus)
        return self.years[i - 1] if i > 0 else None

    def page_ref(self, src: Source) -> str:
        pages = [self.printed.get(src.doc_id, {}).get(n) or n for n in src.page_nos]
        span = f"{pages[0]}" if len(pages) == 1 else f"{pages[0]}-{pages[-1]}"
        return f"{src.doc_id.replace('_', ' ')}, p. {span}"

    def sources_by_year(self) -> dict[int, list[str]]:
        """For each year, the statements its figures were read from, as page references."""
        out: dict[int, list[str]] = {}
        for y in self.years:
            seen = []
            for metric, src in y.sources.items():
                ref = self.page_ref(src) + (" (prior-year column)" if src.prior_year_column else "")
                if ref not in seen:
                    seen.append(ref)
            out[y.fiscal_year] = seen
        return out


def companies(store: Store) -> list[str]:
    return sorted({d["company"] for d in store.documents()})


def gather(store: Store, company: str, scope: str = "consolidated") -> CompanyReport:
    every = [y for y in analyse(store, scope=scope) if y.figures]
    years = [y for y in every if y.company == company]
    if not years:
        raise LookupError(f"no {scope} figures for {company!r}")
    currency = years[-1].currency
    latest: dict[str, Year] = {}
    # peers report in the same currency, so their amounts can sit on one chart
    for y in sorted(every, key=lambda y: y.fiscal_year):
        if y.company != company and y.currency == currency and y.figures.get("revenue") is not None:
            latest[y.company] = y
    other = "standalone" if scope == "consolidated" else "consolidated"
    other_years = sorted((y for y in analyse(store, scope=other) if y.company == company and y.figures),
                         key=lambda y: y.fiscal_year)
    docs = {d["doc_id"]: d for d in store.documents() if d["company"] == company}
    printed = {doc_id: {p["page_no"]: p["printed_page"] for p in store.pages(doc_id)} for doc_id in docs}
    held = []
    for doc_id in docs:
        for issue in store.issues(doc_id):
            if issue["scope"] == scope:
                held.append(HeldBack(doc_id, STATEMENT_NAMES.get(issue["statement"], issue["statement"]),
                                     issue["metrics"], issue["message"]))
    rep = CompanyReport(company, scope, sorted(years, key=lambda y: y.fiscal_year), printed, docs, held,
                        other_years, sorted(latest.values(), key=lambda y: y.company))
    if scope == "consolidated":
        _add_valuation(rep, store)
    return rep


def _add_valuation(rep: CompanyReport, store: Store) -> None:
    """Multiples from the saved share prices (scripts/value_companies.py); none without a price."""
    quotes = load_quotes()
    if not quotes:
        return
    latest = latest_years(store)
    vals = value_all(latest, quotes)
    rep.valuation = vals.get(rep.company)
    rep.relative = compare(rep.company, latest, vals)
    if rep.relative:
        rep.peer_values = [vals[p] for p in rep.relative.peers]
