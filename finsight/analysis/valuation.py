"""Market valuation: price multiples from a share price and the latest annual figures.

The share price and share count come from Yahoo Finance (yfinance) and are kept in
results/analysis/quotes.json with the date they were read, so a report can be rebuilt
offline and says which price it used. Earnings are the latest fiscal year's, so the
multiples are trailing: today's price over last year's profit.

Multiples, all on consolidated figures:
    P/E          market capitalisation / net profit
    P/B          market capitalisation / total equity
    EV/EBITDA    enterprise value / EBITDA, EV = market cap + borrowings - cash
    EV/revenue   enterprise value / revenue from operations
    FCF yield    (cash from operations - capex) / market capitalisation

A company is compared with the median of its sector peers (at least two with the multiple).
Each peer multiple is checked the same way as the company's own: a positive denominator, and
no profit-based multiple in a year whose net profit is above EBITDA, which only happens when a
one-off gain (a demerger, a sale) dominates it. So a loss year or a one-off gain does not move
the median.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from finsight.config import ROOT
from finsight.extraction.units import display_scale

QUOTES = ROOT / "results" / "analysis" / "quotes.json"
# the NSE companies' latest consolidated figures, kept with the results so valuation works
# without the downloaded filings (a fresh clone, the Docker image)
PEER_FIGURES = ROOT / "results" / "analysis" / "peer_figures.csv"
PEER_FIELDS = ["revenue", "net_profit", "total_equity", "cash", "borrowings_non_current", "borrowings_current",
               "operating_cash_flow", "capex", "ebitda"]

# report companies (as stored) and NSE symbols -> Yahoo Finance ticker
TICKERS = {
    "Mahindra & Mahindra": "M&M.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Tata Motors Passenger Vehicles": "TMPV.NS",
    "Tata Motors (Commercial Vehicles)": "TMCV.NS",
    "Tesla": "TSLA",
}

# sector of each company; the NSE XBRL companies are the peer universe for Indian reports
SECTORS = {
    "automobiles": ["Mahindra & Mahindra", "Maruti Suzuki", "Tata Motors Passenger Vehicles",
                    "Tata Motors (Commercial Vehicles)", "M&M", "MARUTI", "BAJAJ-AUTO", "Tesla"],
    "it_services": ["TCS", "INFY", "HCLTECH", "WIPRO"],
    "consumer": ["ITC", "HINDUNILVR", "NESTLEIND", "ASIANPAINT", "TITAN"],
    "energy_materials": ["RELIANCE", "NTPC", "TATASTEEL", "ULTRACEMCO", "LT"],
    "other": ["SUNPHARMA", "BHARTIARTL"],
}
# the same company under its report name and its NSE symbol; never its own peer
SAME = {"Mahindra & Mahindra": "M&M", "Maruti Suzuki": "MARUTI"}

MULTIPLES = ["pe", "pb", "ev_ebitda", "ev_revenue", "fcf_yield"]
LABELS = {"pe": "P/E", "pb": "P/B", "ev_ebitda": "EV/EBITDA", "ev_revenue": "EV/revenue",
          "fcf_yield": "FCF yield"}


def ticker(company: str) -> str | None:
    if company in TICKERS:
        return TICKERS[company]
    return f"{company}.NS" if company.isupper() else None


def sector(company: str) -> str | None:
    return next((s for s, names in SECTORS.items() if company in names), None)


@dataclass
class Quote:
    ticker: str
    currency: str
    price: float
    shares: float
    as_of: str

    @property
    def market_cap(self) -> float:
        return self.price * self.shares


def fetch_quotes(tickers: list[str]) -> dict[str, Quote]:
    """Last price and share count per ticker; tickers Yahoo does not know are left out."""
    import yfinance as yf

    out = {}
    for t in tickers:
        try:
            fi = yf.Ticker(t).fast_info
            if fi.last_price and fi.shares:
                out[t] = Quote(t, fi.currency, float(fi.last_price), float(fi.shares), date.today().isoformat())
        except Exception:  # delisted or unknown symbol
            continue
    return out


def load_quotes(path: Path = QUOTES) -> dict[str, Quote]:
    if not path.exists():
        return {}
    return {t: Quote(**q) for t, q in json.loads(path.read_text(encoding="utf-8")).items()}


def save_quotes(quotes: dict[str, Quote], path: Path = QUOTES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({t: asdict(q) for t, q in sorted(quotes.items())}, indent=1), encoding="utf-8")


@dataclass
class Valuation:
    company: str
    fiscal_year: int
    currency: str
    quote: Quote
    market_cap: float               # in the report's display unit (INR crore, or millions)
    enterprise_value: float | None
    multiples: dict[str, float | None]
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["unit"] = f"{self.currency} {display_scale(self.currency)[0]}"
        return d


def _div(a, b):
    return None if a is None or b is None or b <= 0 else a / b


def value(company: str, fiscal_year: int, currency: str, figures: dict, ebitda: float | None,
          quote: Quote) -> Valuation | None:
    """Multiples for one company year; None when the price is in another currency than the figures."""
    if quote.currency != currency:
        return None
    scale = display_scale(currency)[1]
    mcap = quote.market_cap / scale
    debt_parts = [figures.get("borrowings_non_current"), figures.get("borrowings_current")]
    cash = figures.get("cash")
    ev = None
    if any(d is not None for d in debt_parts) and cash is not None:
        ev = mcap + sum(d or 0.0 for d in debt_parts) - cash
    profit = figures.get("net_profit")
    fcf = None
    if figures.get("operating_cash_flow") is not None and figures.get("capex") is not None:
        fcf = figures["operating_cash_flow"] - figures["capex"]
    m = {
        "pe": _div(mcap, profit),
        "pb": _div(mcap, figures.get("total_equity")),
        "ev_ebitda": _div(ev, ebitda),
        "ev_revenue": _div(ev, figures.get("revenue")),
        "fcf_yield": None if fcf is None else fcf / mcap,
    }
    notes = []
    if profit is not None and profit <= 0:
        notes.append("P/E not shown: net profit is not positive")
    if profit is not None and ebitda is not None and profit > ebitda > 0:
        # EBITDA is built up from profit before tax, so the same gain sits in both
        m["pe"] = m["ev_ebitda"] = None
        notes.append("P/E and EV/EBITDA not shown: net profit is above EBITDA, so a one-off gain "
                     "dominates the year")
    if ev is None:
        notes.append("Enterprise value not shown: borrowings or cash are missing")
    return Valuation(company, fiscal_year, currency, quote, mcap, ev, m, notes)


@dataclass
class Relative:
    """A company's multiples against the median of its sector peers."""
    peers: list[str]
    median: dict[str, float | None]
    premium: dict[str, float | None]        # own / median - 1
    implied_price: dict[str, float | None]  # share price at the peer median multiple


def relative(own: Valuation, peers: list[Valuation], figures: dict, ebitda: float | None) -> Relative:
    peers = [p for p in peers if p.currency == own.currency and p.company != own.company]
    median, premium = {}, {}
    for k in MULTIPLES:
        vals = [p.multiples[k] for p in peers if p.multiples.get(k) is not None]
        median[k] = statistics.median(vals) if len(vals) >= 2 else None
        o = own.multiples.get(k)
        # a ratio of two multiples means something only when both are positive
        premium[k] = o / median[k] - 1 if o is not None and o > 0 and median[k] and median[k] > 0 else None
    scale = display_scale(own.currency)[1]
    shares = own.quote.shares
    implied = {"pe": None, "ev_ebitda": None}
    if median["pe"] and own.multiples.get("pe") is not None:
        implied["pe"] = median["pe"] * figures["net_profit"] * scale / shares
    if median["ev_ebitda"] and own.multiples.get("ev_ebitda") is not None:
        net_debt = own.enterprise_value - own.market_cap
        implied["ev_ebitda"] = (median["ev_ebitda"] * ebitda - net_debt) * scale / shares
    return Relative(sorted(p.company for p in peers), median, premium, implied)


def peer_names(company: str) -> list[str]:
    """The sector peers of a company, without the company itself under either of its names.
    A company with both a report and an XBRL filing counts once, from the audited XBRL figures."""
    s = sector(company)
    if s is None:
        return []
    own = {company, SAME.get(company)} | {k for k, v in SAME.items() if v == company}
    return [c for c in SECTORS[s] if c not in own and c not in SAME]


@dataclass
class Latest:
    """A company's latest full year of figures, the input to `value`."""
    company: str
    fiscal_year: int
    currency: str
    figures: dict
    ebitda: float | None


def latest_years(store=None, scope: str = "consolidated", fundamentals: Path | None = None) -> dict[str, Latest]:
    """Latest year per company: report companies from the database (a year with its own
    report, not only a prior-year column) and the NSE XBRL companies from fundamentals.csv."""
    import csv

    from finsight.config import PROCESSED

    out: dict[str, Latest] = {}
    fundamentals = fundamentals or PROCESSED / "fundamentals.csv"
    if not fundamentals.exists():
        fundamentals = PEER_FIGURES
    if fundamentals.exists():
        with fundamentals.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["scope"] != scope:
                    continue
                fy = int(r["fiscal_year"])
                if r["symbol"] in out and out[r["symbol"]].fiscal_year >= fy:
                    continue
                num = {k: float(v) for k, v in r.items() if k not in ("symbol", "scope", "altman_zone") and v}
                out[r["symbol"]] = Latest(r["symbol"], fy, "INR", num, num.get("ebitda"))
    if store is not None:
        from finsight.analysis.reports import analyse

        for y in sorted(analyse(store, scope=scope), key=lambda y: y.fiscal_year):
            if any(not s.prior_year_column for s in y.sources.values()):
                out[y.company] = Latest(y.company, y.fiscal_year, y.currency, y.figures, y.ratios.get("ebitda"))
    return out


def save_peer_figures(years: dict[str, Latest], path: Path = PEER_FIGURES) -> None:
    """The NSE companies' rows of `latest_years`, in the shape of fundamentals.csv."""
    import csv

    rows = [{"symbol": n, "scope": "consolidated", "fiscal_year": y.fiscal_year,
             **{k: y.figures.get(k) for k in PEER_FIELDS}} for n, y in sorted(years.items()) if n.isupper()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "scope", "fiscal_year", *PEER_FIELDS])
        w.writeheader()
        w.writerows(rows)


def value_all(years: dict[str, Latest], quotes: dict[str, Quote]) -> dict[str, Valuation]:
    out = {}
    for name, y in years.items():
        q = quotes.get(ticker(name) or "")
        v = q and value(name, y.fiscal_year, y.currency, y.figures, y.ebitda, q)
        if v:
            out[name] = v
    return out


def compare(company: str, years: dict[str, Latest], vals: dict[str, Valuation]) -> Relative | None:
    """The company against its sector peers, or None when it has no price."""
    if company not in vals:
        return None
    peers = [vals[p] for p in peer_names(company) if p in vals]
    y = years[company]
    return relative(vals[company], peers, y.figures, y.ebitda)
