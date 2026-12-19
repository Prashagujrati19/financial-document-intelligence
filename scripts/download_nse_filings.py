"""Download NSE Integrated Filing (Financials) results for a set of companies.

For every quarterly filing NSE publishes two files:
  * XBRL (.xml)  - machine-readable facts; used as exact labels
  * iXBRL (.html) - the human-readable results statement; used as model input

Files are saved to data/raw/nse/<SYMBOL>/ and described in data/raw/nse/manifest.csv.

Usage:
    python scripts/download_nse_filings.py                 # default company list
    python scripts/download_nse_filings.py --symbols TCS INFY

Manifest rows of companies not named in the run are kept, so companies can be added
without downloading the others again.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from lxml import etree
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "nse"
MANIFEST = OUT_DIR / "manifest.csv"

BASE = "https://www.nseindia.in"
API = BASE + "/api/integrated-filing-results"
FILING_TYPE = "Integrated Filing- Financials"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/140.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": BASE + "/companies-listing/corporate-integrated-filing"
               "?integratedType=integratedfilingfinancials",
}
REQUEST_GAP_S = 1.0  # be polite to NSE

# Large, non-financial companies across sectors (banks/NBFCs use a different XBRL template).
DEFAULT_SYMBOLS = [
    "M&M", "MARUTI", "BAJAJ-AUTO",                       # automobiles
    "RELIANCE", "NTPC", "TATASTEEL", "ULTRACEMCO", "LT",  # energy, metals, materials, industrials
    "TCS", "INFY", "HCLTECH", "WIPRO",                    # IT services
    "ITC", "HINDUNILVR", "NESTLEIND", "ASIANPAINT", "TITAN",  # consumer
    "SUNPHARMA", "BHARTIARTL",                            # pharma, telecom
]

FIELDS = ["symbol", "company", "period_end", "statement", "audited", "filing_type",
          "broadcast_date", "seq_id", "xbrl_file", "html_file", "xbrl_facts", "status",
          "xbrl_url", "html_url"]


def new_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    # retry transient network failures (DNS, connection resets, 429/5xx) with backoff
    retry = Retry(total=6, connect=6, read=3, backoff_factor=2,
                  status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.get(BASE + "/", timeout=30)  # sets the cookies the API requires
    return s


def list_filings(session: requests.Session, symbol: str) -> list[dict]:
    params = {"index": "equity", "symbol": symbol, "type": FILING_TYPE}
    r = session.get(API, params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("data", [])


def fetch(session: requests.Session, url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    r = session.get(url, timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)
    time.sleep(REQUEST_GAP_S)


def count_facts(xml_path: Path) -> int:
    root = etree.parse(str(xml_path)).getroot()
    return sum(1 for el in root if el.text and el.text.strip())


def process_symbol(session: requests.Session, symbol: str) -> list[dict]:
    rows = []
    folder = OUT_DIR / symbol
    folder.mkdir(parents=True, exist_ok=True)
    for f in list_filings(session, symbol):
        period = datetime.strptime(f["qe_Date"], "%d-%b-%Y").date().isoformat()
        statement = f["consolidated"].strip().lower()
        stem = f"{period}_{statement}_{f['seq_Id']}"
        row = {
            "symbol": symbol,
            "company": f.get("cmName", ""),
            "period_end": period,
            "statement": statement,
            "audited": f.get("audited", ""),
            "filing_type": f.get("type_Sub", ""),
            "broadcast_date": f.get("broadcast_Date", ""),
            "seq_id": f["seq_Id"],
            "xbrl_file": "", "html_file": "", "xbrl_facts": 0, "status": "ok",
            "xbrl_url": f.get("xbrl") or "", "html_url": f.get("ixbrl") or "",
        }
        try:
            if row["xbrl_url"]:
                xml_path = folder / f"{stem}.xml"
                fetch(session, row["xbrl_url"], xml_path)
                row["xbrl_facts"] = count_facts(xml_path)
                row["xbrl_file"] = xml_path.relative_to(ROOT).as_posix()
            if row["html_url"]:
                html_path = folder / f"{stem}.html"
                fetch(session, row["html_url"], html_path)
                row["html_file"] = html_path.relative_to(ROOT).as_posix()
            if not (row["xbrl_file"] and row["html_file"]):
                row["status"] = "incomplete"
        except etree.XMLSyntaxError:
            (folder / f"{stem}.xml").unlink(missing_ok=True)  # not a valid XBRL instance
            row["status"] = "invalid xbrl"
        except requests.RequestException as exc:
            row["status"] = f"error: {type(exc).__name__}"
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = new_session()
    all_rows: list[dict] = []
    for symbol in args.symbols:
        try:
            rows = process_symbol(session, symbol)
        except requests.RequestException as exc:
            print(f"{symbol:<12} failed to list filings: {exc}", file=sys.stderr)
            continue
        ok = sum(r["status"] == "ok" for r in rows)
        print(f"{symbol:<12} {ok:>3}/{len(rows):<3} filings complete")
        all_rows.extend(rows)
        time.sleep(REQUEST_GAP_S)

    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8") as fh:
            all_rows += [r for r in csv.DictReader(fh) if r["symbol"] not in args.symbols]
    all_rows.sort(key=lambda r: (r["symbol"], r["period_end"], r["statement"], int(r["seq_id"])))
    with MANIFEST.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    ok = sum(r["status"] == "ok" for r in all_rows)
    print(f"\n{ok}/{len(all_rows)} filings complete; manifest: {MANIFEST.relative_to(ROOT).as_posix()}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
