"""Section commentary for the company report, computed from the figures.

Every sentence is built from the numbers by fixed rules; no language model is
involved, so nothing here needs checking against the figures afterwards.
"""

from __future__ import annotations

from datetime import date

from finsight.analysis.deep import dupont_attribution
from finsight.analysis.ratios import cagr
from finsight.report.charts import PEER_METRICS, fmt, short_name, value
from finsight.report.data import CompanyReport
from finsight.report.summary import money


def _points(rep: CompanyReport, key: str):
    return [(y.fiscal_year, value(y, key)) for y in rep.years if value(y, key) is not None]


def _move(a, b, tolerance: float) -> str:
    if abs(b - a) <= tolerance:
        return "held at about"
    return "rose to" if b > a else "fell to"


def trend(rep: CompanyReport, key: str, name: str, kind: str, tolerance: float) -> str | None:
    pts = _points(rep, key)
    if len(pts) < 2:
        return None
    (y0, a), (y1, b) = pts[0], pts[-1]
    return f"{name} {_move(a, b, tolerance)} {fmt(b, kind)} in FY{y1}, from {fmt(a, kind)} in FY{y0}"


def compound(rep: CompanyReport, key: str, name: str) -> str | None:
    pts = _points(rep, key)
    if len(pts) < 2:
        return None
    (y0, a), (y1, b) = pts[0], pts[-1]
    n = y1 - y0
    s = f"{name} went from {money(a)} in FY{y0} to {money(b)} in FY{y1}"
    rate = cagr(b, a, n)
    if rate is not None:
        s += f", {'a compound growth rate of ' + fmt(rate, 'pct') + ' a year' if n > 1 else 'a change of ' + fmt(rate, 'pct')}"
    return s


def rank(rep: CompanyReport, key: str, higher_is_better: bool) -> tuple[int, int] | None:
    v = value(rep.focus, key)
    if v is None:
        return None
    others = [value(y, key) for y in rep.peers if value(y, key) is not None]
    better = sum(1 for o in others if (o > v if higher_is_better else o < v))
    return better + 1, len(others) + 1


def _list(items) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _join(parts) -> str:
    parts = [p for p in parts if p]
    return " ".join(p if p.endswith(".") else p + "." for p in parts)


# ---- sections ------------------------------------------------------------------------------------

def growth(rep: CompanyReport) -> str:
    parts = [compound(rep, "revenue", "Revenue from operations"), compound(rep, "ebitda", "EBITDA"),
             compound(rep, "net_profit", "Net profit")]
    y = rep.focus
    rg, eg = y.ratios.get("revenue_growth"), y.ratios.get("ebitda_growth")
    if rg is not None and eg is not None:
        faster = "faster than" if eg > rg else "more slowly than"
        parts.append(f"In FY{y.fiscal_year} EBITDA changed by {fmt(eg, 'pct')} against {fmt(rg, 'pct')} for revenue, "
                     f"so operating profit moved {faster} sales")
    return _join(parts)


COSTS = [("cost_of_materials", "materials"), ("employee_expense", "employee costs"),
         ("other_costs", "other costs"), ("depreciation", "depreciation"), ("finance_costs", "finance costs")]


def margins(rep: CompanyReport) -> str:
    parts = []
    for y in reversed(rep.years):
        rev = y.figures.get("revenue")
        costs = [(name, value(y, k)) for k, name in COSTS if value(y, k) is not None]
        if rev and costs:
            name, v = max(costs, key=lambda c: c[1])
            parts.append(f"The largest cost in FY{y.fiscal_year} was {name}, at {fmt(v / rev, 'pct')} of revenue")
            break
    parts += [trend(rep, "ebitda_margin", "EBITDA margin", "pct", 0.002),
              trend(rep, "net_margin", "Net margin", "pct", 0.002)]
    y = rep.focus
    oi = y.ratios.get("other_income_to_pbt")
    if oi is not None and oi > 0.10:
        parts.append(f"Other income was {fmt(oi, 'pct')} of profit before tax in FY{y.fiscal_year}, "
                     f"so part of the profit does not come from operations")
    etr = y.ratios.get("effective_tax_rate")
    if etr is not None:
        parts.append(f"The effective tax rate was {fmt(etr, 'pct')}")
    return _join(parts)


def returns(rep: CompanyReport) -> str:
    parts = [trend(rep, "roe", "Return on equity", "pct", 0.002),
             trend(rep, "roce", "Return on capital employed", "pct", 0.002)]
    cur, prev = rep.focus, rep.focus_previous
    if prev:
        split = dupont_attribution(cur.ratios, prev.ratios)
        if split:
            names = {"net_margin": "net margin", "asset_turnover": "asset turnover",
                     "equity_multiplier": "leverage (equity multiplier)"}
            change = sum(split.values())
            items = ", ".join(f"{names[k]} {v * 100:+.1f}" for k, v in split.items())
            main = max(split, key=lambda k: abs(split[k]))
            parts.append(f"From FY{prev.fiscal_year} to FY{cur.fiscal_year} return on equity changed by "
                         f"{change * 100:+.1f} points: {items} points. The largest part came from {names[main]}")
    tb, ib = cur.ratios.get("tax_burden"), cur.ratios.get("interest_burden")
    if tb is not None and ib is not None and 0 < ib <= 1.5 and 0 < tb <= 1.5:
        parts.append(f"In FY{cur.fiscal_year}, {fmt(ib, 'pct')} of operating profit (EBIT) remained after finance "
                     f"costs, and net profit was {fmt(tb, 'pct')} of profit before tax")
    return _join(parts)


def balance(rep: CompanyReport) -> str:
    parts = [compound(rep, "total_assets", "Total assets"), compound(rep, "total_equity", "Total equity")]
    y = rep.focus
    f, r = y.figures, y.ratios
    if r.get("non_current_assets") is not None and f.get("total_assets"):
        parts.append(f"Non-current assets were {fmt(r['non_current_assets'] / f['total_assets'], 'pct')} of the total "
                     f"in FY{y.fiscal_year}, and equity funded {fmt(r.get('equity_ratio'), 'pct')}")
    parts += [trend(rep, "receivable_days", "Receivable days", "days", 1),
              trend(rep, "inventory_days", "Inventory days", "days", 1)]
    nwc = r.get("net_working_capital")
    if nwc is not None:
        parts.append(f"Net working capital was {money(nwc)}"
                     + (" (current liabilities above current assets)" if nwc < 0 else ""))
    return _join(parts)


def solvency(rep: CompanyReport) -> str:
    y = rep.focus
    r = y.ratios
    parts = [trend(rep, "current_ratio", "The current ratio", "x", 0.02),
             trend(rep, "debt_to_equity", "Debt to equity", "x", 0.02)]
    nd = r.get("net_debt")
    if nd is not None:
        if nd < 0:
            parts.append(f"Cash exceeded borrowings in FY{y.fiscal_year}: net cash of {money(-nd)}")
        else:
            s = f"Net debt was {money(nd)} in FY{y.fiscal_year}"
            if r.get("net_debt_to_ebitda") is not None:
                s += f", {fmt(r['net_debt_to_ebitda'], 'x')} EBITDA"
            parts.append(s)
    if r.get("interest_coverage") is not None:
        parts.append(f"EBIT covered finance costs {fmt(r['interest_coverage'], 'x')}")
    return _join(parts)


def cash(rep: CompanyReport) -> str:
    rows = [y for y in rep.years if all(value(y, k) is not None for k in ("operating_cash_flow", "net_profit", "capex"))]
    parts = []
    if rows:
        cfo = sum(value(y, "operating_cash_flow") for y in rows)
        np_ = sum(value(y, "net_profit") for y in rows)
        capex = sum(value(y, "capex") for y in rows)
        span = f"FY{rows[0].fiscal_year}" + (f"-FY{rows[-1].fiscal_year}" if len(rows) > 1 else "")
        s = (f"Over {span}, cash from operations totalled {money(cfo)} against net profit of "
             f"{money(np_)}")
        if np_ > 0:
            s += f" ({fmt(cfo / np_, 'x')})"
        parts.append(s)
        parts.append(f"Capital expenditure took {money(capex)}, leaving free cash flow of "
                     f"{money(cfo - capex)}")
    y = rep.focus
    cd = y.ratios.get("capex_to_depreciation")
    if cd is not None:
        parts.append(f"Capital expenditure was {fmt(cd, 'x')} depreciation in FY{y.fiscal_year}, "
                     + ("more than the wear on existing assets" if cd >= 1 else "less than the wear on existing assets"))
    acc = y.ratios.get("accruals_ratio")
    if acc is not None:
        parts.append(f"The accruals ratio was {fmt(acc, 'pct')}"
                     + (": operating cash ran ahead of profit" if acc < 0 else ": profit ran ahead of operating cash"))
    return _join(parts)


def group(rep: CompanyReport) -> str:
    other = {y.fiscal_year: y for y in rep.other_scope}
    for y in reversed(rep.years):
        o = other.get(y.fiscal_year)
        if not o:
            continue
        cons, stand = (y, o) if rep.scope == "consolidated" else (o, y)
        parts = []
        for key, name in (("revenue", "revenue"), ("net_profit", "net profit"), ("total_assets", "total assets")):
            c, s = cons.figures.get(key), stand.figures.get(key)
            if c and s is not None and c > 0:
                parts.append(f"{fmt(s / c, 'pct')} of consolidated {name}")
        if parts:
            return (f"In FY{y.fiscal_year} the parent company alone (standalone statements) accounted for "
                    + ", ".join(parts) + ". The rest comes from subsidiaries, joint ventures and associates, "
                    "less transactions within the group.")
    return ""


def peers(rep: CompanyReport) -> str:
    if not rep.peers:
        return ""
    top, bottom = [], []
    for key, name, _, higher in PEER_METRICS:
        r = rank(rep, key, higher)
        if r is None:
            continue
        name = name if name[:2].isupper() else name[0].lower() + name[1:]
        if r[0] == 1:
            top.append(name)
        elif r[0] == r[1]:
            bottom.append(name)
    years = ", ".join(sorted(f"{short_name(y.company)} FY{y.fiscal_year}" for y in rep.peers))
    s = (f"Compared with the other {len(rep.peers)} companies processed (latest year of each: {years}), "
         f"{rep.company} in FY{rep.focus.fiscal_year}")
    ranks = []
    if top:
        ranks.append(f"ranks first on {_list(top)}")
    if bottom:
        ranks.append(f"last on {_list(bottom)}")
    s += " " + (", and ".join(ranks) if ranks else "ranks neither first nor last on any of the eight measures")
    return s + "."


def valuation(rep: CompanyReport) -> str:
    v, rel = rep.valuation, rep.relative
    if v is None:
        return ""
    name = short_name(rep.company)
    price = f"{v.currency} {v.quote.price:,.2f}"
    day = date.fromisoformat(v.quote.as_of)
    s = (f"At {price} a share on {day.day} {day:%B %Y}, {rep.company} has a market capitalisation of "
         f"{money(v.market_cap)}")
    if v.enterprise_value is not None:
        s += f" and an enterprise value of {money(v.enterprise_value)}"
    parts = []
    if v.multiples["pe"] is not None:
        parts.append(f"{v.multiples['pe']:.1f} times its FY{v.fiscal_year} net profit")
    if v.multiples["ev_ebitda"] is not None:
        parts.append(f"{v.multiples['ev_ebitda']:.1f} times EBITDA")
    s += (", " + " and ".join(parts) if parts else "") + "."
    if not parts and v.notes:
        s += " " + v.notes[0] + "."
    if not rel or not rep.peer_values:
        return s + " No listed peer in the same currency has figures in FinSight, so there is no peer comparison."
    peers = ", ".join(short_name(p) for p in rel.peers)
    cmp = []
    for k, label in (("pe", "P/E"), ("ev_ebitda", "EV/EBITDA")):
        if rel.premium[k] is not None:
            word = "premium" if rel.premium[k] > 0 else "discount"
            cmp.append(f"a {abs(rel.premium[k]):.0%} {word} on {label} (peer median {rel.median[k]:.1f}x)")
    if cmp:
        s += f" Against its sector peers ({peers}) that is {_list(cmp)}."
    implied = [f"{v.currency} {rel.implied_price[k]:,.0f} at the peer median {label}"
               for k, label in (("pe", "P/E"), ("ev_ebitda", "EV/EBITDA")) if rel.implied_price[k]]
    if implied:
        s += f" Priced like its peers, the {name} share would be worth {_list(implied)}."
    return s
