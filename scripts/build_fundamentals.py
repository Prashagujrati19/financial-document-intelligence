"""Compute ratios, scores, flags and peer statistics for the 19 XBRL companies.

Outputs:
    data/processed/fundamentals.csv        figures and ratios per company, scope and year
    results/analysis/peer_ratios.csv       FY2026 consolidated ratios with percentile and z-score
    results/analysis/correlations.csv      Spearman correlations between ratios
    results/analysis/red_flags.json        flags per company (FY2026 consolidated)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.analysis.fundamentals import Key, load_fundamentals  # noqa: E402
from finsight.analysis.peers import PEER_RATIOS, correlations, peer_table  # noqa: E402
from finsight.analysis.ratios import ratios, red_flags  # noqa: E402
from finsight.config import PROCESSED  # noqa: E402

OUT = ROOT / "results" / "analysis"
YEAR, SCOPE = 2026, "consolidated"


def main() -> int:
    table = load_fundamentals()
    rows, flags = [], {}
    for key, figures in sorted(table.items(), key=lambda kv: (kv[0].symbol, kv[0].scope, kv[0].fiscal_year)):
        prev_key = Key(key.symbol, key.scope, key.fiscal_year - 1)
        prev = table.get(prev_key)
        rat = ratios(figures, prev)
        rat.pop("piotroski_signals")
        rows.append({"symbol": key.symbol, "scope": key.scope, "fiscal_year": key.fiscal_year,
                     **{k: v for k, v in figures.items() if not k.endswith("_opening")}, **rat})
        if key.scope == SCOPE and key.fiscal_year == YEAR:
            prev_rat = ratios(prev) if prev else None
            flags[key.symbol] = red_flags(figures, prev, rat, prev_rat)

    df = pd.DataFrame(rows)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "fundamentals.csv", index=False)

    current = df[(df.fiscal_year == YEAR) & (df.scope == SCOPE)].set_index("symbol")
    peers = current[PEER_RATIOS].join(peer_table(current))
    OUT.mkdir(parents=True, exist_ok=True)
    peers.round(4).to_csv(OUT / "peer_ratios.csv")
    correlations(current).round(3).to_csv(OUT / "correlations.csv")
    (OUT / "red_flags.json").write_text(json.dumps(flags, indent=2))

    print(f"{len(df)} company-years; FY{YEAR} {SCOPE}: {len(current)} companies")
    show = ["ebitda_margin", "roe", "roce", "debt_to_equity", "altman_z", "piotroski_f", "roe_pctile"]
    print(peers[show].round(3).sort_values("roe", ascending=False).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
