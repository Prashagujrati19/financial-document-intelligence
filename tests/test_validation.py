from finsight.validation.rules import check, check_restatement, check_statement

BS = {"total_assets": 1000.0, "total_equity": 600.0, "total_liabilities": 400.0, "current_assets": 500.0,
      "inventories": 100.0, "current_liabilities": 300.0}
YEARS = [{"period_end": "2026-03-31", "months": 12}, {"period_end": "2025-03-31", "months": 12}]
QUARTER_YTD = [{"period_end": "2025-09-30", "months": 3}, {"period_end": "2025-09-30", "months": 6}]


def test_clean_balance_sheet_passes():
    assert check("balance_sheet", BS) == []


def test_rounding_is_tolerated():
    assert check("balance_sheet", {**BS, "total_assets": 1001.0}) == []


def test_assets_identity_violation():
    issues = check("balance_sheet", {**BS, "total_assets": 1100.0})
    assert [i.rule for i in issues] == ["assets_equal_equity_plus_liabilities"]


def test_component_above_total():
    issues = check("balance_sheet", {**BS, "inventories": 900.0})
    assert any(i.rule == "component_not_above_total" and "inventories" in i.metrics for i in issues)


def test_total_income_identity():
    pl = {"revenue_from_operations": 900.0, "other_income": 50.0, "total_income": 950.0}
    assert check("profit_loss", pl) == []
    assert check("profit_loss", {**pl, "total_income": 9500.0})


def test_year_to_date_smaller_than_quarter():
    values = {"revenue_from_operations": [500.0, 450.0]}
    assert check_statement("profit_loss", QUARTER_YTD, values)
    assert check_statement("profit_loss", QUARTER_YTD, {"revenue_from_operations": [500.0, 980.0]}) == []


def test_implausible_yearly_change():
    assert check_statement("profit_loss", YEARS, {"revenue_from_operations": [10000.0, 900.0]})
    assert check_statement("profit_loss", YEARS, {"revenue_from_operations": [1100.0, 900.0]}) == []


def test_restatement():
    assert check_restatement("total_assets", 1000.0, 1000.5) is None
    assert check_restatement("total_assets", 1000.0, 1040.0).rule == "restated"


def test_total_income_allows_an_extra_income_line_but_not_a_shortfall():
    # M&M prints income from investments in subsidiaries between revenue and other income
    ok = {"revenue_from_operations": 116483.68, "other_income": 1711.87, "total_income": 120336.40}
    assert check("profit_loss", ok) == []
    short = dict(ok, total_income=110000.0)
    assert [i.rule for i in check("profit_loss", short)] == ["total_income_is_sum"]
    far_above = dict(ok, total_income=140000.0)
    assert [i.rule for i in check("profit_loss", far_above)] == ["total_income_is_sum"]


def test_liabilities_read_from_the_equity_and_liabilities_total_flags_only_liabilities():
    v = {"total_assets": 99648.91, "total_equity": 61585.10, "total_liabilities": 99648.91}
    issues = check("balance_sheet", v)
    assert len(issues) == 1 and issues[0].metrics == ("total_liabilities",)


def test_liabilities_read_from_the_non_current_subtotal_flags_only_liabilities():
    # Tata Motors FY2025 consolidated: no "Total liabilities" line on the page
    v = {"total_assets": 378642.0, "total_equity": 122754.0, "total_liabilities": 89204.0,
         "current_liabilities": 166684.0}
    issues = check("balance_sheet", v)
    assert [i.metrics for i in issues] == [("total_liabilities",)]
