"""Statements from outside India: units, page titles, validation and inline XBRL labels."""

from finsight.extraction import ixbrl
from finsight.extraction.blocks import apply_headings, heading_label
from finsight.extraction.prompt import messages, metrics_for, output_schema, version_for
from finsight.extraction.units import display_scale, parse_unit
from finsight.storage.db import Store
from finsight.validation.rules import check, normalise_signs

FIGURES = "\n".join(f"Line item {i}  {i * 1000:,}.0  {i * 900:,}.0" for i in range(1, 20))


def test_parse_unit():
    assert parse_unit("USD million") == ("USD", 1e6)
    assert parse_unit("EUR thousands") == ("EUR", 1e3)
    assert parse_unit("INR crore") == ("INR", 1e7)
    assert parse_unit("GBP") == ("GBP", 1.0)
    assert parse_unit("dollars") is None
    assert display_scale("INR") == ("crore", 1e7) and display_scale("USD") == ("million", 1e6)


def test_prompt_versions():
    assert version_for("finsight-extractor") == 1 and version_for("finsight-extractor-v4") == 2
    assert "gross_profit" not in metrics_for("profit_loss", 1)
    assert "gross_profit" in metrics_for("profit_loss", 2)
    assert "Indian" in messages("profit_loss", "x", version=1)[0]["content"]
    assert "USD million" in output_schema("balance_sheet", 2)["properties"]["unit"]["enum"]
    assert output_schema("balance_sheet", 1)["properties"]["unit"]["enum"][-1] == "INR crore"


def test_heading_rule():
    assert heading_label("Tesla, Inc.\nConsolidated Statements of Operations\n(in millions)\n" + FIGURES) == "profit_loss"
    assert heading_label("Consolidated statement of financial position\nat 31 December 2025\n" + FIGURES) == "balance_sheet"
    assert heading_label("Standalone Statement of Cash Flows for the year ended 31st March, 2026\n" + FIGURES) == "cash_flow"
    # a statement of comprehensive income alone is not the income statement
    assert heading_label("Consolidated Statements of Comprehensive Income\n" + FIGURES) is None
    # an index lists every title; a sentence that wraps onto a title-like line is not a title
    index = "Index\nConsolidated Balance Sheets\nConsolidated Statements of Operations\n" + FIGURES
    assert heading_label(index) is None
    assert heading_label("selected items from our\nconsolidated cash flow statement:\n" + FIGURES) is None
    assert heading_label("Notes to Consolidated Financial Statements\nNote 1\n" + FIGURES) == "notes"
    assert heading_label("Consolidated Balance Sheets\nNot many figures here") is None


def test_headings_override_classifier():
    texts = {1: "Consolidated Balance Sheets\n" + FIGURES, 2: "Consolidated Statements of Operations\n" + FIGURES,
             3: "Continued\n" + FIGURES, 9: "Leases\n" + FIGURES}
    labels = {1: "balance_sheet", 2: "other", 3: "profit_loss", 9: "cash_flow"}
    out = apply_headings(texts, labels)
    assert out[2] == "profit_loss"
    assert out[3] == "profit_loss"      # continues the titled page before it
    assert out[9] == "cash_flow"        # no titled cash flow page in this report: the classifier decides
    texts[5] = "Consolidated Statements of Cash Flows\n" + FIGURES
    labels[5] = "cash_flow"
    assert apply_headings(texts, labels)[9] == "other"


def test_mezzanine_equity_allowed():
    bs = {"total_assets": 1000.0, "total_equity": 590.0, "total_liabilities": 400.0}
    assert check("balance_sheet", bs) == []
    assert check("balance_sheet", {**bs, "total_assets": 1100.0})


def test_same_figure_twice():
    issues = check("profit_loss", {"total_income": 5000.0, "profit_before_tax": 5000.0, "net_profit": 4000.0})
    assert [i.rule for i in issues] == ["same_figure_twice"]
    assert check("profit_loss", {"profit_before_tax": 5000.0, "net_profit": 5000.0}) == []


def test_bracketed_liabilities():
    values = {"current_liabilities": [-399.4, -298.3], "total_assets": [2000.0, 1800.0]}
    out = normalise_signs("balance_sheet", values)
    assert out["current_liabilities"] == [399.4, 298.3]
    assert normalise_signs("cash_flow", {"capital_expenditure": [-14.1]}) == {"capital_expenditure": [-14.1]}


def test_store_keeps_currency(tmp_path):
    store = Store(tmp_path / "t.db")
    store.replace_document("T", "Tesla", 2025, None, [])
    pred = {"unit": "USD million", "columns": [{"period_end": "2025-12-31", "months": 12}],
            "values": {"revenue_from_operations": [94827.0]}}
    store.add_statement("T", "profit_loss", "consolidated", [53], pred, "{}", "m", [])
    fact = store.facts("T")[0]
    assert fact["currency"] == "USD" and fact["amount"] == 94827.0e6 and fact["value_inr"] is None


IXBRL = """<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"
 xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:iso4217="http://www.xbrl.org/2003/iso4217"
 xmlns:ifrs-full="https://xbrl.ifrs.org/taxonomy/2024-03-27/ifrs-full"><body>
<ix:header><ix:resources>
<xbrli:context id="c1"><xbrli:entity/><xbrli:period><xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-12-31</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:context id="c0"><xbrli:entity/><xbrli:period><xbrli:startDate>2024-01-01</xbrli:startDate><xbrli:endDate>2024-12-31</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:unit id="eur"><xbrli:measure>iso4217:EUR</xbrli:measure></xbrli:unit>
</ix:resources></ix:header>
<p>Consolidated income statement</p><p>in EUR million</p>
<table>
<tr><td></td><td>2025</td><td>2024</td></tr>
<tr><td>Revenue</td><td><ix:nonFraction name="ifrs-full:Revenue" contextRef="c1" unitRef="eur" scale="6" decimals="-5">1,234.5</ix:nonFraction></td><td><ix:nonFraction name="ifrs-full:Revenue" contextRef="c0" unitRef="eur" scale="6" decimals="-5">1,100.0</ix:nonFraction></td></tr>
<tr><td>Cost of sales</td><td>(<ix:nonFraction name="ifrs-full:CostOfSales" contextRef="c1" unitRef="eur" scale="6" decimals="-5">800.0</ix:nonFraction>)</td><td>(<ix:nonFraction name="ifrs-full:CostOfSales" contextRef="c0" unitRef="eur" scale="6" decimals="-5">700.0</ix:nonFraction>)</td></tr>
<tr><td>Gross profit</td><td><ix:nonFraction name="ifrs-full:GrossProfit" contextRef="c1" unitRef="eur" scale="6" decimals="-5">434.5</ix:nonFraction></td><td><ix:nonFraction name="ifrs-full:GrossProfit" contextRef="c0" unitRef="eur" scale="6" decimals="-5">400.0</ix:nonFraction></td></tr>
<tr><td>Profit for the year</td><td><ix:nonFraction name="ifrs-full:ProfitLoss" contextRef="c1" unitRef="eur" scale="6" decimals="-5">120.0</ix:nonFraction></td><td><ix:nonFraction name="ifrs-full:ProfitLoss" contextRef="c0" unitRef="eur" scale="6" decimals="-5">90.0</ix:nonFraction></td></tr>
</table></body></html>"""


def test_ixbrl_example(tmp_path):
    path = tmp_path / "r.xhtml"
    path.write_text(IXBRL, encoding="utf-8")
    [ex] = ixbrl.build_examples(path)
    assert ex.statement == "profit_loss" and ex.unit == "EUR million"
    assert [c.period_end for c in ex.columns] == ["2025-12-31", "2024-12-31"]
    assert ex.values == {"revenue_from_operations": [1234.5, 1100.0], "cost_of_revenue": [-800.0, -700.0],
                         "gross_profit": [434.5, 400.0], "net_profit": [120.0, 90.0]}
    # lines the statement does not print are not labelled
    assert "total_expenses" not in ex.values and "profit_before_tax" not in ex.values
    assert "Consolidated income statement" in ex.text and "1,234.5" in ex.text


def _fact(concept, ctx, shown, fmt="ixt:num-dot-decimal"):
    return (f'<ix:nonFraction name="ifrs-full:{concept}" contextRef="{ctx}" unitRef="eur" scale="3" '
            f'decimals="-3" format="{fmt}">{shown}</ix:nonFraction>')


# a page converted from PDF (pdf2htmlEX): no table, every line placed by its CSS classes,
# a label and its figures sometimes in separate elements on the same line
LAYOUT = IXBRL.split("<p>")[0].replace("in EUR million", "") + """
<style>.x1{left:40px;}.x2{left:300px;}.x3{left:400px;}.y1{bottom:700px;}.y2{bottom:680px;}
.y3{bottom:660px;}.y4{bottom:640px;}.y5{bottom:620px;}
@media print{.y1{bottom:10pt;}.y2{bottom:10pt;}.y3{bottom:10pt;}}</style>
<div id="page-container"><div class="pf w0 h0" id="pf1"><div class="pc">
<div class="t x1 y1">Consolidated income statement</div>
<div class="t x1 y2">EUR thousand<span class="_ _1"> </span>2025<span class="_ _1"> </span>2024</div>
<div class="t x1 y3">Revenue</div><div class="t x2 y3">""" + _fact("Revenue", "c1", "1.234.567", "ixt:num-comma-decimal") + """</div>
<div class="t x3 y3">""" + _fact("Revenue", "c0", "1.100.000", "ixt:num-comma-decimal") + """</div>
<div class="t x1 y4">Cost of sales<span class="_ _2"> </span>(""" + _fact("CostOfSales", "c1", "800.000", "ixt:num-comma-decimal") + """)<span class="_ _2"> </span>(""" + _fact("CostOfSales", "c0", "700.000", "ixt:num-comma-decimal") + """)</div>
<div class="t x1 y5">Profit for the year<span class="_ _2"> </span>""" + _fact("ProfitLoss", "c1", "434.567", "ixt:num-comma-decimal") + """<span class="_ _2"> </span>""" + _fact("ProfitLoss", "c0", "400.000", "ixt:num-comma-decimal") + """</div>
</div></div></div></body></html>"""


def test_layout_page_example(tmp_path):
    path = tmp_path / "page.xhtml"
    path.write_text(LAYOUT, encoding="utf-8")
    [ex] = ixbrl.build_examples(path)
    assert ex.statement == "profit_loss" and ex.unit == "EUR thousand"
    assert [c.period_end for c in ex.columns] == ["2025-12-31", "2024-12-31"]
    # comma-decimal figures read in full, brackets negative, rows rebuilt from the positions
    assert ex.values == {"revenue_from_operations": [1234567.0, 1100000.0], "cost_of_revenue": [-800000.0, -700000.0],
                         "net_profit": [434567.0, 400000.0]}
    lines = ex.text.splitlines()
    assert lines.index("Consolidated income statement") < lines.index("Revenue  1.234.567  1.100.000")
    assert "Cost of sales  (800.000)  (700.000)" in lines
