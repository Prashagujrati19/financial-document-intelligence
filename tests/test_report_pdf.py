import pymupdf
import pytest

from finsight.report import commentary as cm
from finsight.report.data import gather
from finsight.report.pdf import render
from finsight.report.summary import template
from finsight.report.summary import Summary
from finsight.storage.db import Store

COLS = [{"period_end": "2026-03-31", "months": 12}, {"period_end": "2025-03-31", "months": 12}]
BS = [{"period_end": "2026-03-31", "months": None}, {"period_end": "2025-03-31", "months": None}]


def _company(store, doc_id, company, scale):
    store.replace_document(doc_id, company, 2026, None, [{"page_no": n, "printed_page": n + 100} for n in range(1, 6)])

    def v(a, b):
        return [a * scale, b * scale]

    for scope in ("consolidated", "standalone"):
        k = 1.0 if scope == "consolidated" else 0.7
        store.add_statement(doc_id, "profit_loss", scope, [2], {"unit": "INR crore", "columns": COLS, "values": {
            "revenue_from_operations": v(1200 * k, 1000 * k), "other_income": v(30, 20),
            "total_income": v(1200 * k + 30, 1000 * k + 20), "cost_of_materials_consumed": v(700 * k, 600 * k),
            "employee_benefit_expense": v(100 * k, 90 * k), "finance_costs": v(20, 25),
            "depreciation_and_amortisation": v(40, 35), "total_expenses": v(1000 * k, 860 * k),
            "profit_before_tax": v(1200 * k + 30 - 1000 * k, 1000 * k + 20 - 860 * k),
            "tax_expense": v(-50 * k, -40 * k),   # printed in brackets
            "net_profit": v(1200 * k + 30 - 1000 * k - 50 * k, 1000 * k + 20 - 860 * k - 40 * k)}}, "", "m", [])
        store.add_statement(doc_id, "balance_sheet", scope, [3], {"unit": "INR crore", "columns": BS, "values": {
            "total_assets": v(2000, 1800), "current_assets": v(800, 700), "inventories": v(100, 90),
            "trade_receivables": v(60, 50), "cash_and_cash_equivalents": v(150, 120), "total_equity": v(900, 800),
            "borrowings_non_current": v(300, 320), "borrowings_current": v(100, 90),
            "current_liabilities": v(700, 650)}}, "", "m", [])
        store.add_statement(doc_id, "cash_flow", scope, [4], {"unit": "INR crore", "columns": COLS, "values": {
            "operating_cash_flow": v(220, 150), "capital_expenditure": v(-60, -50)}}, "", "m", [])


@pytest.fixture
def store():
    s = Store(":memory:")
    _company(s, "ACME_FY2026", "Acme", 1.0)
    _company(s, "BOLT_FY2026", "Bolt & Sons", 2.0)
    return s


def test_report_has_every_section_peers_and_the_other_scope(store):
    rep = gather(store, "Acme")
    assert [p.company for p in rep.peers] == ["Bolt & Sons"]
    assert [y.fiscal_year for y in rep.other_scope] == [2025, 2026]
    assert rep.latest.figures["tax_expense"] == pytest.approx(50.0)   # brackets read as an expense
    text = "".join(page.get_text() for page in pymupdf.open(stream=render(rep, Summary(template(rep), "template"))))
    for title in ("Scorecard", "1. Growth", "2. Profitability and cost structure", "3. Returns and DuPont analysis",
                  "4. Balance sheet and working capital", "5. Liquidity and solvency",
                  "6. Cash flow and earnings quality", "7. Scores", "8. Parent company and group",
                  "9. Comparison with the other companies", "10. Red flags and watch list",
                  "Appendix A", "Appendix C. Definitions"):
        assert title in text, title
    assert "Bolt & Sons" in text and "Bolt &amp;" not in text


def test_commentary_is_computed_from_the_figures(store):
    rep = gather(store, "Acme")
    assert "Revenue from operations went from INR 1,000 crore in FY2025 to INR 1,200 crore in FY2026" in cm.growth(rep)
    assert "a change of 20.0%" in cm.growth(rep)
    assert "The largest cost in FY2026 was materials, at 58.3% of revenue" in cm.margins(rep)
    assert "Net debt was INR 250 crore in FY2026" in cm.solvency(rep)
    assert "70.0% of consolidated revenue" in cm.group(rep)
    assert cm.rank(rep, "debt_to_equity", higher_is_better=False) == (1, 2)   # same ratio, Acme is not worse


def test_focus_falls_back_to_the_latest_year_with_revenue(store):
    rep = gather(store, "Acme")
    assert rep.focus is rep.latest
    del rep.latest.figures["revenue"]
    assert rep.focus.fiscal_year == 2025 and rep.focus_previous is None
