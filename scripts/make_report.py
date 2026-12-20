"""Write the PDF analysis report for a company in the database.

    python scripts/make_report.py --company "Maruti Suzuki"
    python scripts/make_report.py --all --out reports/

The reports are built from data/finsight.db (scripts/process_report.py). The
summary is written by Qwen3.5-2B through Ollama and checked against the figures;
with --no-model, or without Ollama, it is generated from the figures alone.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.config import DATA  # noqa: E402
from finsight.report.data import companies, gather  # noqa: E402
from finsight.report.pdf import render  # noqa: E402
from finsight.report.summary import MODEL, write  # noqa: E402
from finsight.storage.db import Store  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", action="append", help="company name as stored; repeat for several")
    ap.add_argument("--all", action="store_true", help="every company in the database")
    ap.add_argument("--scope", default="consolidated", choices=["consolidated", "standalone"])
    ap.add_argument("--db", type=Path, default=DATA / "finsight.db")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--model", default=MODEL, help="Ollama model that writes the summary")
    ap.add_argument("--no-model", action="store_true", help="write the summary from the template only")
    args = ap.parse_args(argv)

    store = Store(args.db)
    names = companies(store) if args.all else (args.company or [])
    if not names:
        ap.error("give --company or --all")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        rep = gather(store, name, args.scope)
        summary = write(rep, model=None if args.no_model else args.model)
        path = args.out / f"{re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')}_{args.scope}.pdf"
        path.write_bytes(render(rep, summary))
        print(f"{path}  ({len(rep.years)} years, summary by {summary.written_by}"
              f"{f', {len(summary.dropped)} sentences removed' if summary.dropped else ''})")
        for s in summary.dropped:
            print(f"    removed: {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
