"""Further measures for the company report, beyond finsight/analysis/ratios.py.

Cost structure, the five-step DuPont split, working-capital days, net debt and
solvency, cash conversion and accruals, growth of every main line, and a watch
list of conditions worth a closer look. Inputs are the same rows of figures in
INR crore as ratios(); a missing input gives None.

Definitions
-----------
Other costs           total expenses less materials, employee costs, finance
                      costs and depreciation (purchases of traded goods, the
                      change in inventories and other expenses)
Tax burden            net profit / profit before tax
Interest burden       profit before tax / EBIT
Receivable days       average trade receivables / revenue x 365
Inventory days        average inventories / revenue x 365 (on revenue, as cost
                      of goods sold is not extracted in full)
Net debt              borrowings less cash and cash equivalents
Accruals ratio        (net profit - cash from operations) / average total assets
Operating leverage    EBITDA growth / revenue growth
"""

from __future__ import annotations

import math

from finsight.analysis.ratios import Row, _avg, _div, _sum, ebit, ebitda, growth, total_debt

DAYS = 365


def _minus(a, b):
    return None if a is None or b is None else a - b


def other_costs(r: Row):
    named = [r.get(k) for k in ("cost_of_materials", "employee_expense", "finance_costs", "depreciation")]
    if r.get("total_expenses") is None or any(v is None for v in named):
        return None
    return r["total_expenses"] - sum(named)


def extended(r: Row, prev: Row | None = None) -> dict[str, float | None]:
    prev = prev or {}
    rev = r.get("revenue")
    debt, cash = total_debt(r), r.get("cash")
    net_debt = _minus(debt, cash)
    e, eb = ebit(r), ebitda(r)
    assets_avg = _avg(r, "total_assets")
    out = {
        # income statement
        "ebit": e,
        "ebit_margin": _div(e, rev),
        "pbt_margin": _div(r.get("profit_before_tax"), rev),
        "effective_tax_rate": _div(r.get("tax_expense"), r.get("profit_before_tax"))
        if (r.get("profit_before_tax") or 0) > 0 else None,
        "other_income_to_pbt": _div(r.get("other_income"), r.get("profit_before_tax"))
        if (r.get("profit_before_tax") or 0) > 0 else None,
        "other_costs": other_costs(r),
        "materials_to_revenue": _div(r.get("cost_of_materials"), rev),
        "employee_to_revenue": _div(r.get("employee_expense"), rev),
        "finance_to_revenue": _div(r.get("finance_costs"), rev),
        "depreciation_to_revenue": _div(r.get("depreciation"), rev),
        "other_costs_to_revenue": _div(other_costs(r), rev),
        "expenses_to_revenue": _div(r.get("total_expenses"), rev),
        # growth
        "total_income_growth": growth(r.get("total_income"), prev.get("total_income")),
        "expense_growth": growth(r.get("total_expenses"), prev.get("total_expenses")),
        "ebitda_growth": growth(eb, ebitda(prev)) if prev else None,
        "pbt_growth": growth(r.get("profit_before_tax"), prev.get("profit_before_tax")),
        "total_assets_growth": growth(r.get("total_assets"), prev.get("total_assets")),
        "equity_growth": growth(r.get("total_equity"), prev.get("total_equity")),
        "cfo_growth": growth(r.get("operating_cash_flow"), prev.get("operating_cash_flow")),
        # five-step DuPont: ROE = tax burden x interest burden x EBIT margin x asset turnover x equity multiplier
        "tax_burden": _div(r.get("net_profit"), r.get("profit_before_tax")),
        "interest_burden": _div(r.get("profit_before_tax"), e),
        # balance sheet
        "non_current_assets": _minus(r.get("total_assets"), r.get("current_assets")),
        "other_current_assets": _minus(r.get("current_assets"),
                                       _sum(r.get("inventories"), r.get("trade_receivables"), r.get("cash"))),
        "other_liabilities": _minus(_minus(r.get("total_assets"), r.get("total_equity")), debt),
        "net_working_capital": _minus(r.get("current_assets"), r.get("current_liabilities")),
        "equity_ratio": _div(r.get("total_equity"), r.get("total_assets")),
        "cash_to_assets": _div(cash, r.get("total_assets")),
        # efficiency
        "receivable_days": None if _div(_avg(r, "trade_receivables"), rev) is None
        else _div(_avg(r, "trade_receivables"), rev) * DAYS,
        "inventory_days": None if _div(_avg(r, "inventories"), rev) is None
        else _div(_avg(r, "inventories"), rev) * DAYS,
        # liquidity and solvency
        "cash_ratio": _div(cash, r.get("current_liabilities")),
        "total_debt": debt,
        "net_debt": net_debt,
        "net_debt_to_ebitda": _div(net_debt, eb) if (eb or 0) > 0 else None,
        "net_debt_to_equity": _div(net_debt, r.get("total_equity")),
        "debt_to_assets": _div(debt, r.get("total_assets")),
        # cash flow
        "capex_to_revenue": _div(r.get("capex"), rev),
        "capex_to_depreciation": _div(r.get("capex"), r.get("depreciation")),
        "fcf_margin": _div(_minus(r.get("operating_cash_flow"), r.get("capex")), rev),
        "cfo_margin": _div(r.get("operating_cash_flow"), rev),
        "accruals_ratio": _div(_minus(r.get("net_profit"), r.get("operating_cash_flow")), assets_avg),
    }
    out["non_current_asset_turnover"] = _div(rev, out["non_current_assets"])
    out["nwc_to_revenue"] = _div(out["net_working_capital"], rev)
    rev_g = growth(rev, prev.get("revenue"))
    out["operating_leverage"] = (_div(out["ebitda_growth"], rev_g)
                                 if rev_g is not None and abs(rev_g) >= 0.01 else None)
    return out


def dupont_attribution(cur: dict, prev: dict) -> dict[str, float] | None:
    """Split the change in ROE between net margin, asset turnover and equity multiplier.

    ROE is their product, so log(ROE1 / ROE0) is the sum of the logs of each
    factor's ratio; each factor gets that share of the change in ROE (in ROE
    points). Needs all factors positive in both years.
    """
    keys = ("net_margin", "asset_turnover", "equity_multiplier")
    if any((cur.get(k) or 0) <= 0 or (prev.get(k) or 0) <= 0 for k in keys):
        return None
    roe1 = math.prod(cur[k] for k in keys)
    roe0 = math.prod(prev[k] for k in keys)
    logs = {k: math.log(cur[k] / prev[k]) for k in keys}
    total = sum(logs.values())
    if abs(total) < 1e-12:
        return {k: 0.0 for k in keys}
    return {k: (roe1 - roe0) * logs[k] / total for k in keys}


def watch_list(x: dict, prev_x: dict | None, rat: dict) -> list[str]:
    """Conditions worth a closer look; milder than the red flags."""
    out = []
    prev_x = prev_x or {}
    for key, name in (("receivable_days", "Receivable days"), ("inventory_days", "Inventory days")):
        if x.get(key) is not None and prev_x.get(key) is not None and x[key] - prev_x[key] > 10:
            out.append(f"{name} rose from {prev_x[key]:.0f} to {x[key]:.0f}")
    if x.get("other_income_to_pbt") is not None and x["other_income_to_pbt"] > 0.25:
        out.append(f"Other income is {x['other_income_to_pbt']:.1%} of profit before tax")
    if x.get("effective_tax_rate") is not None and not 0.15 <= x["effective_tax_rate"] <= 0.40:
        out.append(f"Effective tax rate is {x['effective_tax_rate']:.1%}, outside 15-40%")
    if rat.get("current_ratio") is not None and rat["current_ratio"] < 1:
        out.append(f"Current liabilities exceed current assets (current ratio {rat['current_ratio']:.2f}x)")
    if rat.get("free_cash_flow") is not None and rat["free_cash_flow"] < 0:
        out.append("Free cash flow is negative")
    if x.get("net_debt_to_ebitda") is not None and x["net_debt_to_ebitda"] > 3:
        out.append(f"Net debt is {x['net_debt_to_ebitda']:.2f}x EBITDA (above 3x)")
    if x.get("accruals_ratio") is not None and x["accruals_ratio"] > 0.10:
        out.append(f"Accruals are {x['accruals_ratio']:.1%} of average assets (profit well ahead of cash)")
    if x.get("capex_to_depreciation") is not None and x["capex_to_depreciation"] < 1:
        out.append(f"Capital expenditure is {x['capex_to_depreciation']:.2f}x depreciation (below 1x)")
    if x.get("equity_ratio") is not None and x["equity_ratio"] < 0.25:
        out.append(f"Equity funds {x['equity_ratio']:.1%} of assets (below 25%)")
    return out
