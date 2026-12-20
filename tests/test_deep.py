import pytest

from finsight.analysis.deep import dupont_attribution, extended, other_costs, watch_list
from finsight.analysis.reports import _tax_sign

ROW = {"revenue": 1000.0, "other_income": 50.0, "cost_of_materials": 600.0, "employee_expense": 80.0,
       "finance_costs": 20.0, "depreciation": 40.0, "total_expenses": 900.0, "profit_before_tax": 150.0,
       "tax_expense": 40.0, "net_profit": 110.0, "total_assets": 2000.0, "total_assets_opening": 1800.0,
       "current_assets": 800.0, "inventories": 100.0, "trade_receivables": 50.0, "cash": 150.0,
       "total_equity": 900.0, "borrowings_non_current": 300.0, "borrowings_current": 100.0,
       "current_liabilities": 700.0, "operating_cash_flow": 130.0, "capex": 30.0}


def test_cost_structure_and_dupont_parts():
    x = extended(ROW)
    assert other_costs(ROW) == pytest.approx(160.0)
    assert x["other_costs_to_revenue"] == pytest.approx(0.16)
    assert x["ebit"] == pytest.approx(170.0)
    assert x["tax_burden"] * x["interest_burden"] * x["ebit_margin"] == pytest.approx(0.11)
    assert x["effective_tax_rate"] == pytest.approx(40 / 150)


def test_balance_sheet_and_cash_measures():
    x = extended(ROW)
    assert x["total_debt"] == pytest.approx(400.0)
    assert x["net_debt"] == pytest.approx(250.0)
    assert x["non_current_assets"] == pytest.approx(1200.0)
    assert x["other_current_assets"] == pytest.approx(500.0)
    assert x["other_liabilities"] == pytest.approx(700.0)
    assert x["receivable_days"] == pytest.approx(50 / 1000 * 365)
    assert x["accruals_ratio"] == pytest.approx(-20 / 1900)
    assert x["capex_to_depreciation"] == pytest.approx(0.75)


def test_growth_and_operating_leverage_need_the_prior_year():
    prev = dict(ROW, revenue=800.0, profit_before_tax=100.0)
    x = extended(ROW, prev)
    assert x["pbt_growth"] == pytest.approx(0.5)
    assert x["operating_leverage"] == pytest.approx(x["ebitda_growth"] / 0.25)
    assert extended(ROW)["operating_leverage"] is None


def test_dupont_attribution_adds_up_to_the_change_in_roe():
    prev = {"net_margin": 0.10, "asset_turnover": 1.0, "equity_multiplier": 2.0}
    cur = {"net_margin": 0.12, "asset_turnover": 1.1, "equity_multiplier": 1.8}
    parts = dupont_attribution(cur, prev)
    assert sum(parts.values()) == pytest.approx(0.12 * 1.1 * 1.8 - 0.2)
    assert parts["net_margin"] > 0 > parts["equity_multiplier"]
    assert dupont_attribution(dict(cur, net_margin=-0.01), prev) is None


def test_watch_list():
    x = extended(dict(ROW, capex=20.0))
    items = watch_list(x, {"receivable_days": 5.0}, {"current_ratio": 0.9, "free_cash_flow": -5.0})
    assert any("Receivable days rose" in i for i in items)
    assert any("current ratio 0.90x" in i for i in items)
    assert "Free cash flow is negative" in items
    assert any("below 1x" in i for i in items)


def test_tax_in_brackets_is_an_expense_but_a_real_credit_stays():
    printed = {"profit_before_tax": 19079.62, "tax_expense": -4851.93, "net_profit": 14073.17}
    _tax_sign(printed)
    assert printed["tax_expense"] == pytest.approx(4851.93)
    credit = {"profit_before_tax": 27960.0, "tax_expense": -3847.0, "net_profit": 31807.0}
    _tax_sign(credit)
    assert credit["tax_expense"] == pytest.approx(-3847.0)
