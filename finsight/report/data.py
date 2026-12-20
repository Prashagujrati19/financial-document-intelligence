"""Everything a company report shows, gathered from the database.

The report covers one company and one scope (consolidated or standalone) over
every fiscal year with figures. Each figure carries its source, and source pages
are given as the page numbers printed in the annual report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from finsight.analysis.reports import Source, Year, analyse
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

    @property
    def latest(self) -> Year:
        return self.years[-1]

    @property
    def previous(self) -> Year | None:
        return self.years[-2] if len(self.years) > 1 else None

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
    years = [y for y in analyse(store, scope=scope) if y.company == company and y.figures]
    if not years:
        raise LookupError(f"no {scope} figures for {company!r}")
    docs = {d["doc_id"]: d for d in store.documents() if d["company"] == company}
    printed = {doc_id: {p["page_no"]: p["printed_page"] for p in store.pages(doc_id)} for doc_id in docs}
    held = []
    for doc_id in docs:
        for issue in store.issues(doc_id):
            if issue["scope"] == scope:
                held.append(HeldBack(doc_id, STATEMENT_NAMES.get(issue["statement"], issue["statement"]),
                                     issue["metrics"], issue["message"]))
    return CompanyReport(company, scope, sorted(years, key=lambda y: y.fiscal_year), printed, docs, held)
