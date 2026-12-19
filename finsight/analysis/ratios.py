"""Financial ratios, scores and red flags.

All functions take plain dicts of figures (INR crore) for the current year and,
where needed, the prior year. Missing inputs give None rather than an error, so
partial data from extraction can still be analysed.

Definitions
-----------
EBITDA            profit before tax + finance costs + depreciation - other income
EBIT              profit before tax + finance costs
Total debt        current + non-current borrowings
Capital employed  total equity + total debt
Average balances  (opening + closing) / 2 when the opening balance is known,
                  otherwise the closing balance
Altman Z''        6.56 X1 + 3.26 X2 + 6.72 X3 + 1.05 X4 (Altman's version for
                  non-US and non-manufacturing firms), with X1 = working capital /
                  total assets, X2 = other equity (retained earnings and reserves) /
                  total assets, X3 = EBIT / total assets, X4 = total equity / total
                  liabilities. Zones: > 2.6 safe, 1.1-2.6 grey, < 1.1 distress.
Piotroski F       nine binary signals on profitability, leverage/liquidity and
                  efficiency (Piotroski 2000); needs the prior year.
"""

from __future__ import annotations

Row = dict[str, float | None]


def _div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def _sum(*xs):
    return None if any(x is None for x in xs) else sum(xs)


def _avg(row: Row, field: str):
    close, opening = row.get(field), row.get(f"{field}_opening")
    if close is None:
        return None
    return close if opening is None else (close + opening) / 2


def ebitda(r: Row):
    return _sum(r.get("profit_before_tax"), r.get("finance_costs"), r.get("depreciation"),
                None if r.get("other_income") is None else -r["other_income"])


def ebit(r: Row):
    return _sum(r.get("profit_before_tax"), r.get("finance_costs"))


def total_debt(r: Row):
    nc, c = r.get("borrowings_non_current"), r.get("borrowings_current")
    if nc is None and c is None:
        return None
    return (nc or 0.0) + (c or 0.0)


def gross_margin(r: Row):
    cogs = _sum(r.get("cost_of_materials"), r.get("purchases_of_stock") or 0.0, r.get("change_in_inventories") or 0.0)
    return _div(None if cogs is None or r.get("revenue") is None else r["revenue"] - cogs, r.get("revenue"))


def growth(cur, prev):
    if cur is None or prev is None or prev <= 0:
        return None
    return cur / prev - 1


def cagr(end, start, years: int):
    if end is None or start is None or start <= 0 or end <= 0:
        return None
    return (end / start) ** (1 / years) - 1


def ratios(r: Row, prev: Row | None = None) -> dict[str, float | None]:
    prev = prev or {}
    debt = total_debt(r)
    equity_avg = _avg(r, "total_equity")
    assets_avg = _avg(r, "total_assets")
    capital_employed = _sum(r.get("total_equity"), debt)
    out = {
        # growth
        "revenue_growth": growth(r.get("revenue"), prev.get("revenue")),
        "net_profit_growth": growth(r.get("net_profit"), prev.get("net_profit")),
        # profitability
        "ebitda": ebitda(r),
        "ebitda_margin": _div(ebitda(r), r.get("revenue")),
        "net_margin": _div(r.get("net_profit"), r.get("revenue")),
        "gross_margin": gross_margin(r),
        "roe": _div(r.get("net_profit"), equity_avg),
        "roa": _div(r.get("net_profit"), assets_avg),
        "roce": _div(ebit(r), capital_employed),
        # DuPont: ROE = net margin x asset turnover x equity multiplier
        "asset_turnover": _div(r.get("revenue"), assets_avg),
        "equity_multiplier": _div(assets_avg, equity_avg),
        # liquidity
        "current_ratio": _div(r.get("current_assets"), r.get("current_liabilities")),
        "quick_ratio": _div(None if r.get("current_assets") is None or r.get("inventories") is None
                            else r["current_assets"] - r["inventories"], r.get("current_liabilities")),
        # leverage
        "debt_to_equity": _div(debt, r.get("total_equity")),
        "interest_coverage": _div(ebit(r), r.get("finance_costs")),
        # cash flow
        "free_cash_flow": _sum(r.get("operating_cash_flow"), None if r.get("capex") is None else -r["capex"]),
        "cfo_to_net_profit": _div(r.get("operating_cash_flow"), r.get("net_profit")),
    }
    out["dupont_roe"] = (None if None in (out["net_margin"], out["asset_turnover"], out["equity_multiplier"])
                         else out["net_margin"] * out["asset_turnover"] * out["equity_multiplier"])
    out["altman_z"], out["altman_zone"] = altman_z(r)
    out["piotroski_f"], out["piotroski_signals"] = piotroski(r, prev) if prev else (None, None)
    return out


def altman_z(r: Row) -> tuple[float | None, str | None]:
    ta = r.get("total_assets")
    wc = _sum(r.get("current_assets"), None if r.get("current_liabilities") is None else -r["current_liabilities"])
    x = [_div(wc, ta), _div(r.get("other_equity"), ta), _div(ebit(r), ta),
         _div(r.get("total_equity"), r.get("total_liabilities"))]
    if any(v is None for v in x):
        return None, None
    z = 6.56 * x[0] + 3.26 * x[1] + 6.72 * x[2] + 1.05 * x[3]
    return z, "safe" if z > 2.6 else "grey" if z >= 1.1 else "distress"


def piotroski(r: Row, prev: Row) -> tuple[int | None, dict[str, bool | None]]:
    def roa(x):
        return _div(x.get("net_profit"), x.get("total_assets"))

    def lt_leverage(x):
        return _div(x.get("borrowings_non_current"), x.get("total_assets"))

    def current(x):
        return _div(x.get("current_assets"), x.get("current_liabilities"))

    def turnover(x):
        return _div(x.get("revenue"), x.get("total_assets"))

    def better(a, b, higher=True):
        if a is None or b is None:
            return None
        return a > b if higher else a < b

    signals = {
        "positive_roa": None if roa(r) is None else roa(r) > 0,
        "positive_cfo": None if r.get("operating_cash_flow") is None else r["operating_cash_flow"] > 0,
        "improving_roa": better(roa(r), roa(prev)),
        "cfo_exceeds_profit": better(r.get("operating_cash_flow"), r.get("net_profit")),
        "lower_long_term_leverage": better(lt_leverage(r), lt_leverage(prev), higher=False),
        "higher_current_ratio": better(current(r), current(prev)),
        "no_new_shares": (None if r.get("share_capital") is None or prev.get("share_capital") is None
                          else r["share_capital"] <= prev["share_capital"]),
        "higher_gross_margin": better(gross_margin(r), gross_margin(prev)),
        "higher_asset_turnover": better(turnover(r), turnover(prev)),
    }
    known = [v for v in signals.values() if v is not None]
    if len(known) < 7:  # too little data for a meaningful score
        return None, signals
    return sum(known), signals


def red_flags(r: Row, prev: Row | None, rat: dict, prev_rat: dict | None) -> list[str]:
    flags = []
    if prev:
        exp_g, rev_g = growth(r.get("total_expenses"), prev.get("total_expenses")), rat.get("revenue_growth")
        if exp_g is not None and rev_g is not None and exp_g > rev_g + 0.02:
            flags.append(f"Expenses grew {exp_g:.1%} against revenue growth of {rev_g:.1%}")
        rec_g = growth(r.get("trade_receivables"), prev.get("trade_receivables"))
        if rec_g is not None and rev_g is not None and rec_g > rev_g + 0.10:
            flags.append(f"Receivables grew {rec_g:.1%} against revenue growth of {rev_g:.1%}")
    if rat.get("cfo_to_net_profit") is not None and rat["cfo_to_net_profit"] < 0.8:
        flags.append(f"Operating cash flow is {rat['cfo_to_net_profit']:.2f}x net profit (below 0.8x)")
    if prev_rat:
        if None not in (rat.get("debt_to_equity"), prev_rat.get("debt_to_equity")) \
                and rat["debt_to_equity"] > prev_rat["debt_to_equity"] + 0.1:
            flags.append(f"Debt-to-equity rose from {prev_rat['debt_to_equity']:.2f} to {rat['debt_to_equity']:.2f}")
        if None not in (rat.get("ebitda_margin"), prev_rat.get("ebitda_margin")) \
                and rat["ebitda_margin"] < prev_rat["ebitda_margin"] - 0.01:
            flags.append(f"EBITDA margin fell from {prev_rat['ebitda_margin']:.1%} to {rat['ebitda_margin']:.1%}")
    if rat.get("interest_coverage") is not None and rat["interest_coverage"] < 3:
        flags.append(f"Interest coverage is {rat['interest_coverage']:.1f}x (below 3x)")
    if rat.get("altman_zone") == "distress":
        flags.append(f"Altman Z'' of {rat['altman_z']:.2f} is in the distress zone")
    return flags
