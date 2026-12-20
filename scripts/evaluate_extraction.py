"""Evaluate a statement-extraction model served by Ollama.

Sets:
    gold      M&M and Maruti statement pages (data/labels/extraction_gold.jsonl). Errors on
              these pages were read while the training data was designed: a development set.
    report_test  Tata Motors statement pages (data/labels/extraction_test.jsonl), kept aside
              for the final comparison
    nse_test  NSE tables of the three held-out companies
    nse_test_report  the same tables laid out like annual-report statements

Usage:
    python scripts/evaluate_extraction.py --model qwen3.5:2b --set gold
    python scripts/evaluate_extraction.py --model finsight-extractor --set nse_test --limit 60
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.config import DATA, PAGES_DIR, PROCESSED  # noqa: E402
from finsight.evaluation.extraction import ExtractionScores  # noqa: E402
from finsight.extraction.prompt import messages, output_schema, parse_output, version_for  # noqa: E402

OUT = ROOT / "results" / "extraction"


def gold_examples(name: str = "extraction_gold") -> list[dict]:
    pages = {}
    out = []
    for line in (DATA / "labels" / f"{name}.jsonl").open(encoding="utf-8"):
        g = json.loads(line)
        if g["doc_id"] not in pages:
            pages[g["doc_id"]] = {p["page_no"]: p["text"] for p in
                                  map(json.loads, (PAGES_DIR / f"{g['doc_id']}.jsonl").open(encoding="utf-8"))}
        text = "\n".join(pages[g["doc_id"]][n] for n in g["page_nos"])
        out.append({"id": f"{g['doc_id']}_{g['scope']}_{g['statement']}", "statement": g["statement"],
                    "text": text, "gold": {"unit": g["unit"], "columns": g["columns"], "values": g["values"]}})
    return out


def nse_test_examples(name: str = "test", folder: str = "extraction") -> list[dict]:
    out = []
    for line in (PROCESSED / folder / f"{name}.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        user = r["messages"][1]["content"]
        # The table sits between the first blank line and the instruction paragraph.
        text = user.split("\n\n", 1)[1].rsplit("\n\nExtract these metrics", 1)[0]
        out.append({"id": r["id"], "statement": r["statement"], "text": text,
                    "gold": json.loads(r["messages"][2]["content"])})
    return out


def run_ollama(model: str, msgs: list[dict], fmt) -> tuple[str, float, int]:
    import ollama
    t0 = time.time()
    resp = ollama.chat(model=model, messages=msgs, format=fmt, think=False,
                       options={"temperature": 0, "presence_penalty": 0, "repeat_penalty": 1.0,
                                "num_ctx": 6144, "num_predict": 2048})
    return resp["message"]["content"], time.time() - t0, resp.get("eval_count", 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", choices=["gold", "report_test", "nse_test", "nse_test_report", "intl_test", "intl_unseen"],
                    default="gold",
                    help="gold: annual-report pages used during development; report_test: annual-report "
                         "pages of a company kept aside for the final comparison; nse_test: held-out "
                         "companies' NSE tables; nse_test_report: the same tables in annual-report layout; "
                         "intl_test: 10-K and ESEF statements of companies kept out of training")
    ap.add_argument("--limit", type=int, default=None, help="random subset size (seeded)")
    ap.add_argument("--schema", action="store_true",
                    help="constrain decoding to the output JSON schema instead of free-form JSON")
    ap.add_argument("--rescore", action="store_true",
                    help="score the saved outputs of an earlier run against the current labels")
    args = ap.parse_args(argv)
    name = f"{args.model.replace(':', '-').replace('/', '-')}{'_schema' if args.schema else ''}_{args.set}"
    previous = {}
    if args.rescore:
        prev = json.loads((OUT / f"{name}.json").read_text())
        previous = {r["id"]: r["raw"] for r in prev["predictions"]}
        timing = {k: prev["summary"][k] for k in ("seconds_per_example", "output_tokens_per_second")}

    examples = (gold_examples() if args.set == "gold"
                else gold_examples("extraction_test") if args.set == "report_test"
                else nse_test_examples("test_intl", "extraction_v4") if args.set == "intl_test"
                else nse_test_examples("test_unseen", "extraction_v4") if args.set == "intl_unseen"
                else nse_test_examples("test" if args.set == "nse_test" else "test_report"))
    if args.limit and args.limit < len(examples):
        examples = random.Random(0).sample(examples, args.limit)

    scores = ExtractionScores()
    by_statement: dict[str, ExtractionScores] = {}
    records, seconds, tokens = [], 0.0, 0
    if previous:
        examples = [ex for ex in examples if ex["id"] in previous]
    for i, ex in enumerate(examples, 1):
        if previous:
            raw, dt, n_tok = previous[ex["id"]], 0.0, 0
        else:
            version = version_for(args.model)
            fmt = output_schema(ex["statement"], version) if args.schema else "json"
            raw, dt, n_tok = run_ollama(args.model, messages(ex["statement"], ex["text"], version=version), fmt)
        seconds += dt
        tokens += n_tok
        pred = parse_output(raw)
        scores.add(pred, ex["gold"], ex["text"])
        by_statement.setdefault(ex["statement"], ExtractionScores()).add(pred, ex["gold"], ex["text"])
        records.append({"id": ex["id"], "prediction": pred, "raw": raw, "gold": ex["gold"]})
        print(f"\r{i}/{len(examples)}", end="", flush=True)
    print()

    summary = scores.summary()
    if previous:
        summary.update(timing)
    else:
        summary["seconds_per_example"] = seconds / len(examples)
        summary["output_tokens_per_second"] = tokens / seconds if seconds else 0.0
    summary["by_statement"] = {k: {m: v for m, v in s.summary().items() if m != "per_metric_exact"}
                               for k, s in by_statement.items()}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"model": args.model, "set": args.set, "schema": args.schema,
                                                  "summary": summary,
                                                  "predictions": records}, indent=1))
    for k in ("json_parse_rate", "schema_validity", "unit_accuracy", "column_accuracy", "exact_match", "within_0.5pct",
              "precision", "recall", "f1", "hallucination_rate", "seconds_per_example"):
        print(f"{k:<22}{summary[k]:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
