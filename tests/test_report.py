from finsight.report.money import for_currency, using
from finsight.report.summary import Fact, amount, check, full_name, money


def test_crore_uses_indian_grouping():
    assert amount(183316.4) == "1,83,316"
    assert amount(952) == "952"
    assert amount(-1234567) == "-12,34,567"


def test_other_currencies_in_millions_with_western_grouping():
    with using(for_currency("USD")):
        assert amount(94827.4) == "94,827"
        assert money(-1234567) == "USD -1,234,567 million"
    assert money(5278) == "INR 5,278 crore"     # back to the default once the report is done


GIVEN = [Fact("Revenue from operations, FY2026: INR 1,83,316 crore (FY2025: INR 1,52,913 crore)"),
         Fact("Change in revenue from FY2025 to FY2026: 19.9% increase", growth=0.199),
         Fact("Change in net profit from FY2025 to FY2026: 4.2% decrease", growth=-0.042),
         Fact("Net margin, FY2026: 8.1%")]


def test_sentences_with_numbers_not_given_are_dropped():
    text = ("Revenue rose 19.9% to INR 1,83,316 crore in FY2026. "
            "Net margin was 8.1%. "
            "Operating profit reached INR 25,000 crore.")
    kept, dropped = check(text, GIVEN, {2025, 2026})
    assert kept == ["Revenue rose 19.9% to INR 1,83,316 crore in FY2026.", "Net margin was 8.1%."]
    assert dropped == ["Operating profit reached INR 25,000 crore."]


def test_growth_in_the_wrong_direction_is_dropped():
    kept, dropped = check("Net profit grew 4.2% over the year. Net profit fell 4.2%.", GIVEN, {2026})
    assert kept == ["Net profit fell 4.2%."] and dropped == ["Net profit grew 4.2% over the year."]


def test_numbers_are_matched_whatever_the_grouping_and_markdown():
    kept, dropped = check("**Revenue** was INR 183,316 crore.", GIVEN, {2026})
    assert kept == ["Revenue was INR 183,316 crore."] and not dropped


RATIOS = [Fact("EBITDA margin, FY2026: 19.5% (FY2025: 20.2%)", current=19.5, prior=20.2),
          Fact("Debt to equity, FY2026: 1.18x (FY2025: 1.36x)", current=1.18, prior=1.36, higher_is_better=False),
          Fact("Return on equity, FY2026: 26.0% (FY2025: 30.3%)", current=26.0, prior=30.3)]


def test_ratio_comparisons_in_the_wrong_direction_are_dropped():
    text = ("The EBITDA margin expanded from 20.2% in FY2025 to 19.5% in FY2026. "
            "Return on equity improved to 26.0%, surpassing the 30.3% seen in FY2025. "
            "Leverage improved as debt to equity fell from 1.36x to 1.18x. "
            "Return on equity declined to 26.0%, while debt to equity fell to 1.18x.")
    kept, dropped = check(text, RATIOS, {2025, 2026})
    assert kept == ["Leverage improved as debt to equity fell from 1.36x to 1.18x.",
                    "Return on equity declined to 26.0%, while debt to equity fell to 1.18x."]
    assert len(dropped) == 2


def test_stable_and_threshold_wording_is_checked_against_the_change():
    facts = [Fact("Debt to equity, FY2026: 0.59x (FY2025: 0.51x)", current=0.59, prior=0.51, higher_is_better=False),
             Fact("Interest coverage, FY2026: 6.34x (FY2025: 4.79x)", current=6.34, prior=4.79),
             Fact("Current ratio, FY2026: 0.96x (FY2025: 0.95x)", current=0.96, prior=0.95)]
    text = ("Debt to equity remained relatively stable at 0.59x. "
            "Interest coverage was 6.34x, well above the 4.79x threshold. "
            "The current ratio was stable at 0.96x.")
    kept, dropped = check(text, facts, {2025, 2026})
    assert kept == ["The current ratio was stable at 0.96x."] and len(dropped) == 2


def test_a_shortened_company_name_is_written_in_full():
    name = "Tata Motors Commercial Vehicles"
    assert full_name("Tata Motors reported growth.", name) == "Tata Motors Commercial Vehicles reported growth."
    assert full_name("Tata Motors Commercial Vehicles grew.", name) == "Tata Motors Commercial Vehicles grew."
    assert full_name("Tata Motors grew.", "Tata Motors") == "Tata Motors grew."


def test_improvement_wording_spread_over_a_sentence_and_slight_changes():
    facts = [Fact("Debt to equity, FY2026: 0.59x (FY2025: 0.51x)", current=0.59, prior=0.51, higher_is_better=False),
             Fact("Current ratio, FY2026: 0.84x (FY2025: 0.96x)", current=0.84, prior=0.96),
             Fact("Interest coverage, FY2026: 14.71x (FY2025: 10.93x)", current=14.71, prior=10.93)]
    text = ("Debt to equity was 0.59x and the current ratio 0.84x, both showing slight improvements. "
            "Debt to equity rose to 0.59x but interest coverage improved to 14.71x. "
            "Interest coverage rose slightly to 14.71x.")
    kept, dropped = check(text, facts, {2025, 2026})
    assert kept == ["Debt to equity rose to 0.59x but interest coverage improved to 14.71x."]
    assert len(dropped) == 2
