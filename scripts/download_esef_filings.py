"""Download European annual reports in inline XBRL (ESEF) from filings.xbrl.org.

Since 2021 listed companies in the EU and the UK publish their annual financial
report as an XHTML document with the IFRS statements tagged. filings.xbrl.org
collects them; each filing has a direct link to the report itself.

One report per company: the most recent with a full-year period. Banks and
insurers are skipped by name, since their statements have no revenue, cost of
sales or current assets and follow other templates.

Files are saved to data/raw/ixbrl/esef/<COUNTRY>/<LEI>_<period_end>.xhtml and
described in data/raw/ixbrl/esef/manifest.csv.

Usage:
    python scripts/download_esef_filings.py                          # default countries, 25 each
    python scripts/download_esef_filings.py --countries GB DE --per-country 40
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "ixbrl" / "esef"
MANIFEST = OUT_DIR / "manifest.csv"
BASE = "https://filings.xbrl.org"
HEADERS = {"User-Agent": "finsight-research/1.0 (annual report extraction study)"}
GAP_S = 0.5

DEFAULT_COUNTRIES = ["GB", "DE", "FR", "NL", "ES", "IT", "SE", "DK", "FI", "NO", "PL", "BE", "AT", "IE", "PT"]
SKIP_NAME = re.compile(
    r"(\bbank\b|sparebank|handelsbank|\bbanca\b|\bbanco\b|\bbanque\b|bancorp|bancaire|sparkasse|kredit|cr[eé]dit|"
    r"insurance|assurance|assicurazion|"
    r"versicherung|seguros|reinsurance|re\s*insurance|mortgage|building society|capital trust|investment trust|"
    r"investments? plc|fund|fonds|reit|leasing|finance|financial)",
    re.I)
FIELDS = ["country", "lei", "company", "period_end", "file", "report_url", "filing_id", "error_count"]


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=2,
                                                      status_forcelist=[429, 500, 502, 503, 504])))
    return s


def filings(s: requests.Session, country: str, pages: int = 6, size: int = 100):
    filt = json.dumps([{"name": "country", "op": "eq", "val": country}])
    for page in range(1, pages + 1):
        r = s.get(f"{BASE}/api/filings", params={"page[size]": size, "page[number]": page,
                                                 "filter": filt, "sort": "-period_end"}, timeout=60)
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            return
        yield from data
        time.sleep(GAP_S)


def entity_name(s: requests.Session, lei: str) -> str:
    r = s.get(f"{BASE}/api/entities/{lei}", timeout=60)
    if r.status_code != 200:
        return ""
    return r.json()["data"]["attributes"].get("name", "")


def full_year(period_end: str) -> bool:
    # ESEF filings are annual reports; quarter ends other than year ends are rare but exist
    return period_end[5:] in ("12-31", "03-31", "06-30", "09-30", "01-31", "02-28", "02-29", "04-30")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # company names in any script
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=DEFAULT_COUNTRIES)
    ap.add_argument("--per-country", type=int, default=25)
    ap.add_argument("--since", default="2023-01-01", help="earliest period end")
    ap.add_argument("--max-mb", type=float, default=60, help="skip reports larger than this")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = {}
    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8", newline="") as f:
            rows = {(r["country"], r["lei"]): r for r in csv.DictReader(f)}

    s = session()
    for country in args.countries:
        have = {lei for (c, lei) in rows if c == country}
        print(f"{country}: {len(have)} already", flush=True)
        seen = set(have)
        for item in filings(s, country):
            if len(have) >= args.per_country:
                break
            a = item["attributes"]
            lei = a["fxo_id"].split("-")[0]
            if lei in seen or not a.get("report_url") or (a.get("period_end") or "") < args.since:
                continue
            seen.add(lei)
            if not full_year(a["period_end"]) or (a.get("error_count") or 0) > 20:
                continue
            name = entity_name(s, lei)
            time.sleep(GAP_S)
            if not name or SKIP_NAME.search(name):
                continue
            dest = OUT_DIR / country / f"{lei}_{a['period_end']}.xhtml"
            if not dest.exists():
                r = s.get(BASE + a["report_url"], timeout=180, stream=True)
                if r.status_code != 200:
                    continue
                size = int(r.headers.get("Content-Length") or 0)
                if size > args.max_mb * 1e6:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(r.content)
                time.sleep(GAP_S)
            rows[(country, lei)] = {"country": country, "lei": lei, "company": name, "period_end": a["period_end"],
                                    "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                                    "report_url": BASE + a["report_url"], "filing_id": item["id"],
                                    "error_count": a.get("error_count") or 0}
            have.add(lei)
            print(f"  {name[:50]:50s} {a['period_end']}  {dest.stat().st_size / 1e6:.1f} MB", flush=True)
        with MANIFEST.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(sorted(rows.values(), key=lambda r: (r["country"], r["company"])))
    print(f"{len(rows)} reports in {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
