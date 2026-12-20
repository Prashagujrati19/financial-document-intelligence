import pytest

from finsight.analysis.reports import analyse, collect
from finsight.storage.db import Store
from finsight.validation.rules import Issue

COLS = [{"period_end": "2026-03-31", "months": 12}, {"period_end": "2025-03-31", "months": 12}]
BS_COLS = [{"period_end": "2026-03-31", "months": None}, {"period_end": "2025-03-31", "months": None}]


def _store():
    store = Store(":memory:")
    for doc_id, fy in (("ACME_FY2025", 2025), ("ACME_FY2026", 2026)):
        store.replace_document(doc_id, "Acme", fy, None, [])
    cols25 = [{"period_end": "2025-03-31", "months": 12}, {"period_end": "2024-03-31", "months": 12}]
    store.add_statement("ACME_FY2025", "profit_loss", "consolidated", [10], {
        "unit": "INR crore", "columns": cols25,
        "values": {"revenue_from_operations": [1000.0, 900.0], "net_profit": [100.0, 80.0]}}, "", "m", [])
    store.add_statement("ACME_FY2025", "balance_sheet", "consolidated", [9], {
        "unit": "INR crore", "columns": [{"period_end": "2025-03-31", "months": None}],
        "values": {"total_equity": [500.0], "total_assets": [2000.0]}}, "", "m", [])
    # the FY2026 report restates FY2025 revenue in its comparative column
    store.add_statement("ACME_FY2026", "profit_loss", "consolidated", [20, 21], {
        "unit": "INR million", "columns": COLS,
        "values": {"revenue_from_operations": [12000.0, 10100.0], "net_profit": [1500.0, 1000.0],
                   "other_income": [99999.0, None]}}, "", "m",
        [Issue("total_income_is_sum", ("other_income",), "flagged on purpose")])
    store.add_statement("ACME_FY2026", "balance_sheet", "consolidated", [19], {
        "unit": "INR crore", "columns": BS_COLS,
        "values": {"total_equity": [700.0, 500.0], "total_assets": [2400.0, 2000.0]}}, "", "m", [])
    store.add_statement("ACME_FY2026", "cash_flow", "consolidated", [22], {
        "unit": "INR crore", "columns": COLS,
        "values": {"operating_cash_flow": [180.0, None], "capital_expenditure": [-60.0, None]}}, "", "m", [])
    return store


def test_figures_come_from_the_own_report_in_crore_with_sources():
    years = collect(_store())
    fy26 = years[("Acme", "consolidated", 2026)]
    assert fy26.figures["revenue"] == pytest.approx(1200.0)          # INR million -> crore
    assert fy26.figures["capex"] == pytest.approx(60.0)              # outflow taken as a positive amount
    assert "other_income" not in fy26.figures                        # flagged by validation
    assert fy26.sources["revenue"].doc_id == "ACME_FY2026" and fy26.sources["revenue"].page_nos == [20, 21]

    # FY2025 revenue: the FY2025 report itself wins over the FY2026 comparative column
    fy25 = years[("Acme", "consolidated", 2025)]
    assert fy25.figures["revenue"] == pytest.approx(1000.0)
    assert not fy25.sources["revenue"].prior_year_column
    # FY2024 exists only as the FY2025 report's comparative column
    fy24 = years[("Acme", "consolidated", 2024)]
    assert fy24.figures["revenue"] == pytest.approx(900.0) and fy24.sources["revenue"].prior_year_column


def test_ratios_use_prior_year_and_opening_balances():
    fy26 = {y.fiscal_year: y for y in analyse(_store(), scope="consolidated")}[2026]
    assert fy26.ratios["revenue_growth"] == pytest.approx(0.2)
    assert fy26.ratios["roe"] == pytest.approx(150.0 / 600.0)        # profit over average equity
    assert fy26.ratios["free_cash_flow"] == pytest.approx(120.0)
    assert fy26.ratios["net_margin"] == pytest.approx(0.125)


def test_other_currencies_in_millions_on_their_own_year_end():
    store = Store(":memory:")
    store.replace_document("TSLA_FY2025", "Tesla", 2025, None, [])
    cols = [{"period_end": "2025-12-31", "months": 12}, {"period_end": "2024-12-31", "months": 12},
            {"period_end": "2025-09-30", "months": 3}]                  # an odd column is not a year
    store.add_statement("TSLA_FY2025", "profit_loss", "consolidated", [50], {
        "unit": "USD thousand", "columns": cols,
        "values": {"revenue_from_operations": [94827000.0, 97690000.0, 28095000.0]}}, "", "m", [])
    years = collect(store)
    assert sorted(fy for (_, _, fy) in years) == [2024, 2025]
    fy25 = years[("Tesla", "consolidated", 2025)]
    assert fy25.currency == "USD" and fy25.figures["revenue"] == pytest.approx(94827.0)
    assert fy25.as_dict()["unit"] == "USD million"
