"""Process an annual report end to end and store the results.

    python scripts/process_report.py --pdf data/raw/annual_reports/maruti/MSIL_FY2026.pdf \
        --doc-id MSIL_FY2026 --company "Maruti Suzuki India" --fiscal-year 2026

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
from finsight.config import DATA  # noqa: E402
from finsight.pipeline import OllamaExtractor, run  # noqa: E402
from finsight.storage.db import Store  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--doc-id", required=True)
    ap.add_argument("--company", required=True)
    ap.add_argument("--fiscal-year", type=int, required=True)
    ap.add_argument("--model", default="finsight-extractor", help="Ollama model used for extraction")
    ap.add_argument("--schema", action="store_true", help="constrain the model output to the JSON schema")
    ap.add_argument("--db", type=Path, default=DATA / "finsight.db")
    args = ap.parse_args(argv)

    store = Store(args.db)
    start = time.time()
    result = run(args.pdf, args.doc_id, args.company, args.fiscal_year, store,
                 PageClassifier(), OllamaExtractor(args.model, schema=args.schema),
                 progress=lambda stage, fraction, message: print(f"[{stage:<8} {fraction:4.0%}] {message}", flush=True))
    print(f"\n{result.pages} pages, {len(result.statements)} statements in {time.time() - start:.0f}s "
          f"({', '.join(f'{k} {v:.0f}s' for k, v in result.seconds.items())})")

    facts = store.facts(args.doc_id, include_flagged=True)
    current = [f for f in facts if f["column_index"] == 0]
    width = max((len(f["metric"]) for f in current), default=10)
    for f in current:
        flag = "  (flagged)" if f["flagged"] else ""
        print(f"  {f['scope'][:4]} {f['statement']:<14} {f['metric']:<{width}} {f['value']:>16,.2f} {f['unit'] or ''}{flag}")
    for issue in store.issues(args.doc_id):
        print(f"  issue: {issue['scope']} {issue['statement']}: {issue['message']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
