import random

from finsight.evaluation.extraction import ExtractionScores, printed_numbers
from finsight.extraction.augment import comparative, format_number, report_style, rescale
from finsight.extraction.nse import Column, Example, parse_number
from finsight.extraction.prompt import parse_output


def test_parse_number_formats():
    assert parse_number("1,38,279.00") == 138279.0
    assert parse_number("138,279") == 138279.0
    assert parse_number("(1,566)") == -1566.0
    assert parse_number("-12.5") == -12.5
    assert parse_number("31-03-2025") is None


def test_format_number_styles():
    assert format_number(4234420.0, "indian") == "42,34,420.00"
    assert format_number(4234420.0, "international") == "4,234,420.00"
    assert format_number(-1566, "indian", 0) == "(1,566)"
    assert format_number(999, "indian") == "999.00"


def _example():
    rows = [["Particulars", "Quarter"],
            ["", "Revenue from operations", "42,34,420.00"],
            ["", "Basic earnings per share", "106.50"]]
    return Example("x.html", "profit_loss", rows, "INR lakh", [Column("2025-09-30", 3)],
                   {"revenue_from_operations": [4234420.0]})


def test_rescale_changes_amounts_not_per_share_figures():
    out = rescale(_example(), "INR crore", "indian", "(₹ in crore)")
    assert out.values["revenue_from_operations"] == [42344.2]
    assert "42,344.20" in out.text
    assert "106.50" in out.text          # EPS untouched
    assert out.text.startswith("(₹ in crore)")


def test_scores_exact_and_hallucination():
    gold = {"unit": "INR crore", "columns": [{"period_end": "2026-03-31", "months": 12}],
            "values": {"revenue_from_operations": [100.5], "net_profit": [10.0]}}
    source = "Revenue from operations 100.50\nProfit for the year 10.00"
    s = ExtractionScores()
    pred = {"unit": "INR crore", "columns": [{"period_end": "2026-03-31", "months": 12}],
            "values": {"revenue_from_operations": [100.5], "net_profit": [11.0], "other_income": [7.0]}}
    s.add(pred, gold, source)
    r = s.summary()
    assert r["exact_match"] == 0.5               # 1 of 2 gold cells
    assert r["precision"] == 0.5                 # other_income not judged
    assert abs(r["hallucination_rate"] - 2 / 3) < 1e-9  # 11.0 and 7.0 are not on the page
    assert r["unit_accuracy"] == 1.0 and r["column_accuracy"] == 1.0


def test_invalid_output_scores_zero():
    s = ExtractionScores()
    s.add(parse_output("not json"), {"unit": "INR", "columns": [{}], "values": {"a": [1.0]}}, "1")
    assert s.summary()["schema_validity"] == 0.0 and s.summary()["recall"] == 0.0


def test_parse_output_fenced():
    assert parse_output('```json\n{"unit": "INR"}\n```') == {"unit": "INR"}


def _year_table(year: int, revenue: str, unit: str = "INR lakh") -> Example:
    rows = [["", "Particulars", "Year ended (dd-mm-yyyy)"],
            ["A", "Date of end of reporting period", f"31-03-{year}"],
            ["1", "Revenue from operations", revenue],
            ["2", "Other income", "120.00"]]
    return Example(source="x", statement="profit_loss", rows=rows, unit=unit,
                   columns=[Column(f"{year}-03-31", 12)],
                   values={"revenue_from_operations": [parse_number(revenue)], "other_income": [120.0]})


def test_report_style_keeps_labels_printed_and_drops_date_rows():
    ex = _year_table(2026, "5,400.00")
    for seed in range(20):
        out = report_style(ex, random.Random(seed))
        assert "reporting period" not in out.text
        assert out.values == ex.values
        printed = printed_numbers(out.text)
        assert all(v in printed for vals in out.values.values() for v in vals)


def test_comparative_merges_years_and_aligns_units():
    cur = _year_table(2026, "5,400.00")
    prior = _year_table(2025, "500000000", unit="INR")   # 5,000 lakh, in rupees
    merged = comparative(cur, prior)
    assert [c.period_end for c in merged.columns] == ["2026-03-31", "2025-03-31"]
    assert merged.values["revenue_from_operations"] == [5400.0, 5000.0]
    assert comparative(cur, _year_table(2024, "1.00")) is None   # not consecutive years
