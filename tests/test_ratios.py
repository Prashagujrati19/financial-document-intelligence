import math

from finsight.analysis.ratios import altman_z, cagr, ratios, red_flags

CUR = {
    "revenue": 1000.0, "other_income": 20.0, "profit_before_tax": 150.0, "finance_costs": 10.0,
    "depreciation": 40.0, "net_profit": 110.0, "total_expenses": 870.0,
    "cost_of_materials": 600.0, "purchases_of_stock": 0.0, "change_in_inventories": 0.0,
    "total_assets": 2000.0, "total_assets_opening": 1800.0,
    "total_equity": 1000.0, "total_equity_opening": 900.0, "other_equity": 950.0, "share_capital": 50.0,
    "current_assets": 800.0, "current_liabilities": 500.0, "inventories": 200.0,
    "borrowings_non_current": 150.0, "borrowings_current": 50.0, "total_liabilities": 1000.0,
    "trade_receivables": 120.0, "operating_cash_flow": 70.0, "capex": 30.0,
}
PREV = {**CUR, "revenue": 900.0, "net_profit": 100.0, "total_expenses": 760.0, "trade_receivables": 100.0,
        "borrowings_non_current": 100.0, "cost_of_materials": 560.0}


def test_core_ratios():
    r = ratios(CUR)
    assert r["ebitda"] == 150 + 10 + 40 - 20
    assert math.isclose(r["ebitda_margin"], 0.18)
    assert math.isclose(r["roe"], 110 / 950)          # average equity
    assert math.isclose(r["roce"], 160 / 1200)        # EBIT / (equity + debt)
    assert math.isclose(r["quick_ratio"], 600 / 500)
    assert math.isclose(r["debt_to_equity"], 0.2)
    assert math.isclose(r["interest_coverage"], 16.0)
    assert r["free_cash_flow"] == 40.0


def test_dupont_identity():
    r = ratios(CUR)
    assert math.isclose(r["dupont_roe"], r["roe"])


def test_growth_and_cagr():
    r = ratios(CUR, PREV)
    assert math.isclose(r["revenue_growth"], 1000 / 900 - 1)
    assert math.isclose(cagr(121.0, 100.0, 2), 0.1)
    assert cagr(100.0, -5.0, 2) is None


def test_altman_z_zones():
    z, zone = altman_z(CUR)
    expected = 6.56 * 300 / 2000 + 3.26 * 950 / 2000 + 6.72 * 160 / 2000 + 1.05 * 1.0
    assert math.isclose(z, expected) and zone == "safe"
    assert altman_z({}) == (None, None)


def test_piotroski_counts_signals():
    r = ratios(CUR, PREV)
    s = r["piotroski_signals"]
    assert s["positive_roa"] and s["positive_cfo"]
    assert s["cfo_exceeds_profit"] is False       # 70 < 110
    assert s["lower_long_term_leverage"] is False  # 150 vs 100 borrowings
    assert r["piotroski_f"] == sum(v for v in s.values() if v is not None)


def test_red_flags():
    r, rp = ratios(CUR, PREV), ratios(PREV)
    flags = red_flags(CUR, PREV, r, rp)
    assert any("Operating cash flow" in f for f in flags)
    assert any("Expenses grew" in f for f in flags)   # 14.5% vs 11.1%


def test_missing_inputs_give_none():
    r = ratios({"revenue": 100.0})
    assert r["roe"] is None and r["ebitda_margin"] is None and r["piotroski_f"] is None
