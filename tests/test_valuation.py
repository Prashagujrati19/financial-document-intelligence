import pytest

from finsight.analysis.valuation import Latest, Quote, compare, peer_names, value, value_all

Q = Quote("X.NS", "INR", 100.0, 1e8, "2026-12-21")       # market cap INR 1,000 crore


def _fig(profit=100.0, debt=300.0, cash=100.0):
    return {"net_profit": profit, "total_equity": 500.0, "revenue": 2000.0, "borrowings_non_current": debt,
            "cash": cash, "operating_cash_flow": 150.0, "capex": 50.0}


def test_multiples_in_display_units():
    v = value("X", 2026, "INR", _fig(), 200.0, Q)
    assert v.market_cap == pytest.approx(1000.0)
    assert v.enterprise_value == pytest.approx(1200.0)              # + borrowings - cash
    assert v.multiples["pe"] == pytest.approx(10.0)
    assert v.multiples["ev_ebitda"] == pytest.approx(6.0)
    assert v.multiples["fcf_yield"] == pytest.approx(0.1)


def test_price_in_another_currency_is_not_used():
    assert value("X", 2026, "USD", _fig(), 200.0, Q) is None


def test_one_off_gain_holds_back_profit_multiples():
    v = value("X", 2026, "INR", _fig(profit=900.0), 200.0, Q)       # profit above EBITDA
    assert v.multiples["pe"] is None and v.multiples["ev_ebitda"] is None
    assert v.multiples["pb"] == pytest.approx(2.0) and v.notes


def test_against_peer_median_and_implied_price():
    years = {"M&M": Latest("M&M", 2026, "INR", _fig(), 200.0),
             "MARUTI": Latest("MARUTI", 2026, "INR", _fig(profit=50.0), 200.0),
             "BAJAJ-AUTO": Latest("BAJAJ-AUTO", 2026, "INR", _fig(profit=25.0), 200.0),
             "Mahindra & Mahindra": Latest("Mahindra & Mahindra", 2026, "INR", _fig(), 200.0)}
    quotes = {t: Quote(t, "INR", 100.0, 1e8, "2026-12-21") for t in ("M&M.NS", "MARUTI.NS", "BAJAJ-AUTO.NS")}
    vals = value_all(years, quotes)
    rel = compare("Mahindra & Mahindra", years, vals)
    assert rel.peers == ["BAJAJ-AUTO", "MARUTI"]                    # not M&M: the same company
    assert rel.median["pe"] == pytest.approx(30.0)                  # P/E 20 and 40
    assert rel.premium["pe"] == pytest.approx(10.0 / 30.0 - 1)
    assert rel.implied_price["pe"] == pytest.approx(300.0)          # 30 x 100 crore / 1e8 shares


def test_peers_exclude_the_company_under_either_name():
    assert "M&M" not in peer_names("Mahindra & Mahindra")
    assert "Mahindra & Mahindra" not in peer_names("MARUTI")
    assert peer_names("Unknown Ltd") == []
