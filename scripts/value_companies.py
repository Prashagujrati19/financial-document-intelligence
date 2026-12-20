"""Price multiples for the report companies against their sector peers.

Reads share prices from Yahoo Finance (--refresh) or the saved results/analysis/quotes.json,
the report companies' figures from the database and the NSE XBRL companies' figures from
data/processed/fundamentals.csv (scripts/build_fundamentals.py), and writes
results/analysis/valuation.csv.

    python scripts/value_companies.py --refresh
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.analysis.valuation import (  # noqa: E402
    MULTIPLES, compare, fetch_quotes, latest_years, load_quotes, save_peer_figures, save_quotes, ticker, value_all,
)
from finsight.config import PROCESSED  # noqa: E402
from finsight.config import DATA  # noqa: E402
from finsight.storage.db import Store  # noqa: E402

OUT = ROOT / "results" / "analysis" / "valuation.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DATA / "finsight.db")
    ap.add_argument("--refresh", action="store_true", help="read today's prices from Yahoo Finance")
    args = ap.parse_args()

    years = latest_years(Store(args.db))
    if (PROCESSED / "fundamentals.csv").exists():
        save_peer_figures(years)
    quotes = load_quotes()
    if args.refresh:
        wanted = sorted({t for t in map(ticker, years) if t})
        fresh = fetch_quotes(wanted)
        quotes.update(fresh)
        save_quotes(quotes)
        print(f"prices for {len(fresh)} of {len(wanted)} tickers; missing: {sorted(set(wanted) - set(fresh))}")
    vals = value_all(years, quotes)

    rows = []
    for name, v in sorted(vals.items()):
        rel = compare(name, years, vals)
        row = {"company": name, "fiscal_year": v.fiscal_year, "currency": v.currency,
               "price": round(v.quote.price, 2), "price_date": v.quote.as_of,
               "market_cap": round(v.market_cap), "enterprise_value": None if v.enterprise_value is None
               else round(v.enterprise_value)}
        for k in MULTIPLES:
            row[k] = None if v.multiples[k] is None else round(v.multiples[k], 4)
            row[f"{k}_peer_median"] = None if rel is None or rel.median[k] is None else round(rel.median[k], 4)
        for k in ("pe", "ev_ebitda"):
            row[f"price_at_peer_{k}"] = None if rel is None or rel.implied_price[k] is None \
                else round(rel.implied_price[k], 2)
        row["peers"] = " ".join(rel.peers) if rel else ""
        row["notes"] = "; ".join(v.notes)
        rows.append(row)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['company']:34} P/E {r['pe'] or '-':>8}  peers {r['pe_peer_median'] or '-':>8}   "
              f"EV/EBITDA {r['ev_ebitda'] or '-':>8}  peers {r['ev_ebitda_peer_median'] or '-':>8}  {r['notes']}")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} companies)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
