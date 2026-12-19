"""Split every annual report into printed pages and save them as JSON Lines.

Output: data/processed/pages/<doc_id>.jsonl, one record per printed page.

Usage:
    python scripts/parse_reports.py              # all reports
    python scripts/parse_reports.py MSIL_FY2026  # selected reports
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finsight.config import PAGES_DIR, list_reports  # noqa: E402
from finsight.parsing.pages import extract_pages  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("doc_ids", nargs="*", help="reports to parse (default: all)")
    args = ap.parse_args(argv)

    reports = [r for r in list_reports() if not args.doc_ids or r.doc_id in args.doc_ids]
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{'report':<30}{'pdf':>5}{'pages':>7}{'detected':>10}{'inferred':>10}{'none':>6}{'jumps':>7}")
    for report in reports:
        pages = extract_pages(report.path, report.doc_id)
        out = PAGES_DIR / f"{report.doc_id}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for p in pages:
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")

        sources = Counter(p.printed_page_source for p in pages)
        numbered = [p.printed_page for p in pages if p.printed_page is not None]
        jumps = sum(1 for a, b in zip(numbered, numbered[1:]) if b != a + 1)
        print(f"{report.doc_id:<30}{pages[-1].pdf_page:>5}{len(pages):>7}"
              f"{sources['detected']:>10}{sources['inferred']:>10}{sources['none']:>6}{jumps:>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
