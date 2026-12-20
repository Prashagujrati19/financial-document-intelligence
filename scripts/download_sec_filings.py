"""Download US annual reports (10-K) in inline XBRL from SEC EDGAR.

Every 10-K filed since 2019 is an inline XBRL document: the report itself, with
the US GAAP statements tagged. The primary document of each filing is saved.

SEC asks automated clients to identify themselves with a contact address in the
User-Agent header. Set it in the environment before running:

    export FINSIGHT_SEC_CONTACT="name@example.com"

Files are saved to data/raw/ixbrl/sec/<TICKER>/<TICKER>_<report_date>.htm and
described in data/raw/ixbrl/sec/manifest.csv.

Usage:
    python scripts/download_sec_filings.py                    # default companies, two 10-Ks each
    python scripts/download_sec_filings.py --tickers TSLA F --per-company 1
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "ixbrl" / "sec"
MANIFEST = OUT_DIR / "manifest.csv"
GAP_S = 0.25   # SEC allows 10 requests a second

# Non-financial companies across sectors; banks and insurers use other statement templates.
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "ADBE", "INTC", "IBM", "QCOM", "TXN",      # technology
    "KO", "PEP", "PG", "WMT", "COST", "HD", "NKE", "MCD", "SBUX", "TGT", "LOW",       # consumer
    "JNJ", "PFE", "MRK", "ABBV", "LLY", "TMO", "ABT", "BMY", "AMGN",                  # health care
    "CAT", "DE", "HON", "GE", "MMM", "UPS", "LMT", "BA", "RTX", "EMR",                # industrials
    "XOM", "CVX", "COP", "SLB",                                                       # energy
    "LIN", "DOW", "NEM", "FCX", "NUE",                                                # materials
    "T", "VZ", "CMCSA", "DIS", "NFLX",                                                # telecom and media
    "TSLA", "F", "GM",                                                                # automobiles
    "NEE", "DUK", "SO",                                                               # utilities
    "AMZN", "GOOGL", "META",                                                          # internet
]
FIELDS = ["ticker", "cik", "company", "form", "report_date", "filing_date", "file", "url"]


def session(contact: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": f"finsight-research {contact}", "Accept-Encoding": "gzip, deflate"})
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=2,
                                                      status_forcelist=[429, 500, 502, 503, 504])))
    return s


def ciks(s: requests.Session) -> dict[str, tuple[int, str]]:
    r = s.get("https://www.sec.gov/files/company_tickers.json", timeout=60)
    r.raise_for_status()
    return {row["ticker"]: (int(row["cik_str"]), row["title"]) for row in r.json().values()}


def annual_reports(s: requests.Session, cik: int, n: int) -> list[dict]:
    r = s.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", timeout=60)
    r.raise_for_status()
    recent = r.json()["filings"]["recent"]
    out = []
    for i, form in enumerate(recent["form"]):
        if form != "10-K" or not recent["isInlineXBRL"][i]:
            continue
        acc = recent["accessionNumber"][i].replace("-", "")
        out.append({"form": form, "report_date": recent["reportDate"][i], "filing_date": recent["filingDate"][i],
                    "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{recent['primaryDocument'][i]}"})
        if len(out) >= n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--per-company", type=int, default=2)
    args = ap.parse_args()

    contact = os.environ.get("FINSIGHT_SEC_CONTACT", "").strip()
    if "@" not in contact:
        sys.exit("Set FINSIGHT_SEC_CONTACT to a contact e-mail address first (SEC requires one in the User-Agent).")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = {}
    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8", newline="") as f:
            rows = {(r["ticker"], r["report_date"]): r for r in csv.DictReader(f)}

    s = session(contact)
    table = ciks(s)
    for ticker in args.tickers:
        if ticker not in table:
            print(f"{ticker}: not found")
            continue
        cik, name = table[ticker]
        time.sleep(GAP_S)
        for rep in annual_reports(s, cik, args.per_company):
            dest = OUT_DIR / ticker / f"{ticker}_{rep['report_date']}.htm"
            if not dest.exists():
                time.sleep(GAP_S)
                r = s.get(rep["url"], timeout=180)
                if r.status_code != 200:
                    print(f"{ticker} {rep['report_date']}: HTTP {r.status_code}")
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(r.content)
            rows[(ticker, rep["report_date"])] = {"ticker": ticker, "cik": cik, "company": name, **rep,
                                                  "file": str(dest.relative_to(ROOT)).replace("\\", "/")}
            print(f"{ticker:6s} {rep['report_date']}  {dest.stat().st_size / 1e6:.1f} MB", flush=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (r["ticker"], r["report_date"])))
    print(f"{len(rows)} reports in {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
