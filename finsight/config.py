"""Paths and the list of annual reports covered by the project."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_REPORTS = DATA / "raw" / "annual_reports"
PROCESSED = DATA / "processed"
PAGES_DIR = PROCESSED / "pages"
# Ollama model used for statement extraction (v4 reads statements in any currency)
EXTRACTOR_MODEL = os.environ.get("FINSIGHT_EXTRACTOR", "finsight-extractor-v4")

COMPANIES = {
    "MM": "Mahindra & Mahindra",
    "MSIL": "Maruti Suzuki",
    "TML": "Tata Motors",
    "TMPV": "Tata Motors Passenger Vehicles",
    "TMCV": "Tata Motors (Commercial Vehicles)",
}


@dataclass(frozen=True)
class Report:
    doc_id: str          # file stem, e.g. "MSIL_FY2026"
    company_code: str    # "MSIL"
    company: str         # "Maruti Suzuki"
    fiscal_year: int     # 2026 for the year ended 31 March 2026
    path: Path
    reference_only: bool  # demerger reference reports are not analysed

    @property
    def fy(self) -> str:
        return f"FY{self.fiscal_year}"


def list_reports() -> list[Report]:
    reports = []
    for path in sorted(RAW_REPORTS.glob("*/*.pdf")):
        m = re.match(r"([A-Z]+)_FY(\d{4})", path.stem)
        if not m:
            continue
        code = m.group(1)
        reports.append(Report(
            doc_id=path.stem,
            company_code=code,
            company=COMPANIES.get(code, code),
            fiscal_year=int(m.group(2)),
            path=path,
            reference_only="demerger_ref" in path.stem,
        ))
    return reports


def get_report(doc_id: str) -> Report:
    for r in list_reports():
        if r.doc_id == doc_id:
            return r
    raise KeyError(f"unknown report: {doc_id}")
