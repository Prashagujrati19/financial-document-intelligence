"""Peer statistics: where a company's ratios sit among the 19 XBRL companies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PEER_RATIOS = ["revenue_growth", "ebitda_margin", "net_margin", "roe", "roce", "asset_turnover",
               "current_ratio", "debt_to_equity", "interest_coverage", "cfo_to_net_profit", "altman_z",
               "piotroski_f"]
# Ratios where a lower value is better.
LOWER_IS_BETTER = {"debt_to_equity"}


def peer_table(df: pd.DataFrame) -> pd.DataFrame:
    """Percentile rank and robust z-score of each ratio, per company.

    The z-score uses the median and the median absolute deviation (scaled to be
    comparable with a standard deviation), so that one extreme company - interest
    coverage of a debt-free firm, say - does not dominate the scale.
    """
    out = pd.DataFrame(index=df.index)
    for col in PEER_RATIOS:
        x = df[col].astype(float)
        valid = x.notna()
        pct = x[valid].rank(pct=True)
        if col in LOWER_IS_BETTER:
            pct = 1 - pct + 1 / valid.sum()
        out[f"{col}_pctile"] = pct
        med = x[valid].median()
        mad = stats.median_abs_deviation(x[valid], scale="normal")
        out[f"{col}_z"] = (x - med) / mad if mad else np.nan
    return out


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank correlation between ratios (robust to outliers and skew)."""
    return df[PEER_RATIOS].astype(float).corr(method="spearman")
