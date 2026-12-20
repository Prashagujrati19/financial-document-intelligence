"""Process an annual report end to end and store the results.

    python scripts/process_report.py --pdf data/raw/annual_reports/maruti/MSIL_FY2026.pdf \
        --doc-id MSIL_FY2026 --company "Maruti Suzuki India" --fiscal-year 2026

    python scripts/process_report.py --all      # every report in data/raw/annual_reports

Writes to data/finsight.db (see finsight/storage/db.py) and prints the
extracted figures and any validation issues.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.classify.inference import PageClassifier  # noqa: E402
from finsight.config import DATA, list_reports  # noqa: E402
from finsight.pipeline import OllamaExtractor, revalidate, run  # noqa: E402
from finsight.storage.db import Store  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="process every report listed by finsight.config")
    ap.add_argument("--pdf", type=Path)
    ap.add_argument("--doc-id")
    ap.add_argument("--company")
    ap.add_argument("--fiscal-year", type=int)
    ap.add_argument("--model", default=None, help="Ollama model used for extraction (default: FINSIGHT_EXTRACTOR "
                                                   "or finsight-extractor-v4)")
    ap.add_argument("--schema", action="store_true", help="constrain the model output to the JSON schema")
    ap.add_argument("--db", type=Path, default=DATA / "finsight.db")
    ap.add_argument("--revalidate", action="store_true",
                    help="apply the current validation rules to every stored document, without extracting again")
    args = ap.parse_args(argv)
    if args.revalidate:
        store = Store(args.db)
        for doc in store.documents():
            print(f"{doc['doc_id']}: {revalidate(store, doc['doc_id'])} issues")
        return 0
    if args.all:
        jobs = [(r.path, r.doc_id, r.company, r.fiscal_year) for r in list_reports()]
    elif args.pdf and args.doc_id and args.company and args.fiscal_year:
        jobs = [(args.pdf, args.doc_id, args.company, args.fiscal_year)]
    else:
        ap.error("give --all, or --pdf, --doc-id, --company and --fiscal-year")

    store = Store(args.db)
    classifier, extractor = PageClassifier(), OllamaExtractor(args.model, schema=args.schema)
    for job in jobs:
        print(f"\n== {job[1]}", flush=True)
        process(store, classifier, extractor, *job)
    return 0


def process(store: Store, classifier, extractor, pdf: Path, doc_id: str, company: str, fiscal_year: int) -> None:
    start = time.time()
    result = run(pdf, doc_id, company, fiscal_year, store, classifier, extractor,
                 progress=lambda stage, fraction, message: print(f"[{stage:<8} {fraction:4.0%}] {message}", flush=True))
    print(f"\n{result.pages} pages, {len(result.statements)} statements in {time.time() - start:.0f}s "
          f"({', '.join(f'{k} {v:.0f}s' for k, v in result.seconds.items())})")

    facts = store.facts(doc_id, include_flagged=True)
    current = [f for f in facts if f["column_index"] == 0]
    width = max((len(f["metric"]) for f in current), default=10)
    for f in current:
        flag = "  (flagged)" if f["flagged"] else ""
        print(f"  {f['scope'][:4]} {f['statement']:<14} {f['metric']:<{width}} {f['value']:>16,.2f} {f['unit'] or ''}{flag}")
    for issue in store.issues(doc_id):
        print(f"  issue: {issue['scope']} {issue['statement']}: {issue['message']}")


if __name__ == "__main__":
    sys.exit(main())
