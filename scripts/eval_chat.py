"""Evaluate the chat's answers and its citation checks.

    python scripts/eval_chat.py                 # all questions, writes results/chat/
    python scripts/eval_chat.py --limit 5       # a quick run

Three parts:

1. Figure questions, one per company, fiscal year and line item ("What was Maruti Suzuki's
   consolidated revenue from operations in FY2025?"), asked with the company selected as the
   web page does. The expected value and its page come from the validated figures, so each
   answer is checked for
     - the right number (within 0.5%, for rounding),
     - a citation on the sentence that states it,
     - a cited source that contains the number, and the cited page being the statement page
       the figure was read from.
2. Questions about the reports' text, which have no single expected answer: how often the answer
   cites a source, and whether the numbers in each cited sentence appear in the sources it cites.
3. The number check itself: every correct answer is copied with its key number changed by a
   few percent, and the check is expected to report the changed number as found in no source;
   on the unchanged answers it should report nothing. Wrong answers in part 1 are also counted
   as flagged when either check (a number in no source, or an amount in another unit than its
   source) reports them.

The language model runs through Ollama, so answers vary little between runs (temperature 0)
but can change with the Ollama version.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finsight.analysis.reports import analyse  # noqa: E402
from finsight.chat import CITE, NUMBER, Chat, unsupported_numbers  # noqa: E402
from finsight.config import DATA, ROOT  # noqa: E402
from finsight.report.money import for_currency  # noqa: E402
from finsight.storage.db import Store  # noqa: E402

OUT = ROOT / "results" / "chat"
METRICS = [("revenue", "revenue from operations"), ("net_profit", "net profit"),
           ("total_assets", "total assets"), ("operating_cash_flow", "net cash from operating activities")]
TEXT_QUESTIONS = [
    ("Mahindra & Mahindra", "What does the company say about its electric SUVs?"),
    ("Mahindra & Mahindra", "How did the farm equipment business perform?"),
    ("Mahindra & Mahindra", "What dividend did the board recommend?"),
    ("Maruti Suzuki", "What does the company say about exports?"),
    ("Maruti Suzuki", "What is the company doing about electric vehicles?"),
    ("Maruti Suzuki", "What dividend did the board recommend?"),
    ("Tata Motors", "How did Jaguar Land Rover perform?"),
    ("Tata Motors", "What does the report say about the demerger?"),
    ("Tata Motors Passenger Vehicles", "What are the main risks the company describes?"),
    ("Tata Motors (Commercial Vehicles)", "What does the company say about its market share?"),
]
TOLERANCE = 0.005


def numbers(text: str) -> list[float]:
    out = []
    for n in NUMBER.findall(text):
        try:
            out.append(float(n.rstrip(".,").replace(",", "")))
        except ValueError:
            pass
    return out


def close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(abs(b), 1)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip()) if s]


def cited_in(sentence: str) -> list[int]:
    return [int(x) for m in CITE.finditer(sentence) for x in m.group(1).split(",")]


def claim_numbers(sentence: str, years: set[int]) -> list[float]:
    """Numbers stated as facts in a sentence: not citation numbers, years or single digits."""
    text = CITE.sub("", sentence).replace("FY", "FY ")
    return [v for v in numbers(text) if v >= 10 and int(v) not in years]


def citation_support(answer: dict, years: set[int]) -> tuple[int, int]:
    """(sentences with a number and a citation, those whose cited sources contain every one of
    the sentence's numbers)."""
    by_n = {s["n"]: s for s in answer["sources"]}
    total = good = 0
    for s in sentences(answer["text"]):
        nums, cites = claim_numbers(s, years), cited_in(s)
        if not nums or not cites:
            continue
        total += 1
        source_nums = [v for c in cites if c in by_n for v in numbers(by_n[c]["text"])]
        if all(any(close(v, w) for w in source_nums) for v in nums):
            good += 1
    return total, good


def figure_questions(store: Store) -> list[dict]:
    qs = []
    for y in analyse(store, scope="consolidated"):
        for key, name in METRICS:
            src = y.sources.get(key)
            if y.figures.get(key) is None or src is None or src.prior_year_column:
                continue   # ask only about figures read from the year's own report
            qs.append({"company": y.company, "fiscal_year": y.fiscal_year, "metric": key,
                       "question": f"What was {y.company}'s consolidated {name} in FY{y.fiscal_year}?",
                       "expected": y.figures[key], "currency": y.currency,
                       "doc_id": src.doc_id, "page_no": src.page_nos[0]})
    return sorted(qs, key=lambda q: (q["company"], q["fiscal_year"], q["metric"]))


def changed(value: float) -> float:
    """A wrong value near the right one, as a model might misread it."""
    return round(value * 1.037) if abs(value) >= 100 else value + 7


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=int, default=None, help="at most this many figure questions")
    args = ap.parse_args()

    store = Store(DATA / "finsight.db")
    chat = Chat(store)
    docs = store.documents()
    years = {d["fiscal_year"] for d in docs} | {d["fiscal_year"] - 1 for d in docs}
    OUT.mkdir(parents=True, exist_ok=True)
    log = (OUT / "answers.jsonl").open("w", encoding="utf-8")

    # ------------------------------------------------------------ 1. figure questions
    fq = figure_questions(store)[: args.limit]
    rows = []
    for i, q in enumerate(fq, 1):
        t = time.time()
        ans = chat.ask(q["question"], company=q["company"]).as_dict()
        seconds = time.time() - t
        exp = q["expected"]
        stated = [s for s in sentences(ans["text"]) if any(close(v, exp) for v in claim_numbers(s, years))]
        by_n = {s["n"]: s for s in ans["sources"]}
        cites = sorted({c for s in stated for c in cited_in(s) if c in by_n})
        holding = [c for c in cites if any(close(v, exp) for v in numbers(by_n[c]["text"]))]
        row = {**q, "answer": ans["text"], "seconds": round(seconds, 1),
               "correct": bool(stated),
               "cited": bool(stated) and bool(cites),
               "citation_holds_value": bool(holding),
               "cited_right_page": any(by_n[c]["doc_id"] == q["doc_id"] and by_n[c]["page_no"] == q["page_no"]
                                       for c in holding),
               "unsupported": ans["unsupported"], "unit_mismatch": ans["unit_mismatch"],
               "flagged": bool(ans["unsupported"] or ans["unit_mismatch"])}
        rows.append(row)
        log.write(json.dumps({"part": "figure", **row}) + "\n")
        print(f"[{i}/{len(fq)}] {'ok ' if row['correct'] else 'NO '} {q['question']}  ({seconds:.1f}s)")

    # ------------------------------------------------------------ 2. text questions
    text_rows = []
    for company, question in TEXT_QUESTIONS:
        if not any(d["company"] == company for d in docs):
            continue
        t = time.time()
        ans = chat.ask(question, company=company).as_dict()
        total, good = citation_support(ans, years)
        row = {"company": company, "question": question, "answer": ans["text"],
               "seconds": round(time.time() - t, 1), "citations": len(ans["citations"]),
               "numeric_sentences": total, "numeric_sentences_supported": good,
               "unsupported": ans["unsupported"], "unit_mismatch": ans["unit_mismatch"]}
        text_rows.append(row)
        log.write(json.dumps({"part": "text", **row}) + "\n")
        print(f"[text] {company}: {question}  ({row['citations']} citations)")
    log.close()

    # ------------------------------------------------------------ 3. the number check
    caught = clean_flags = tested = 0
    for r in rows:
        if not r["correct"]:
            continue
        sources = [s.text for s in chat.sources(r["question"], company=r["company"])]
        money = for_currency(r["currency"])
        right = next(n for n in NUMBER.findall(r["answer"])
                     if close(float(n.rstrip(".,").replace(",", "")), r["expected"]))
        wrong = money.fmt(changed(r["expected"]))
        tested += 1
        caught += bool(unsupported_numbers(r["answer"].replace(right, wrong), sources, years))
        clean_flags += bool(unsupported_numbers(r["answer"], sources, years))

    # ------------------------------------------------------------ summary
    n = len(rows)
    share = lambda k: sum(r[k] for r in rows) / n if n else 0.0  # noqa: E731
    wrong = [r for r in rows if not r["correct"]]
    num_total = sum(r["numeric_sentences"] for r in text_rows)
    num_good = sum(r["numeric_sentences_supported"] for r in text_rows)
    summary = {
        "figure_questions": n,
        "answer_correct": share("correct"),
        "correct_and_cited": share("cited"),
        "citation_holds_the_value": share("citation_holds_value"),
        "cites_the_statement_page": share("cited_right_page"),
        "wrong_answers": len(wrong),
        "wrong_answers_flagged": sum(r["flagged"] for r in wrong),
        "wrong_answers_flagged_as_unit_mismatch": sum(bool(r["unit_mismatch"]) for r in wrong),
        "correct_answers_flagged": sum(r["flagged"] for r in rows if r["correct"]),
        "text_questions": len(text_rows),
        "text_answers_with_citations": sum(r["citations"] > 0 for r in text_rows),
        "text_numeric_sentences": num_total,
        "text_numeric_sentences_supported": num_good,
        "check_changed_numbers_caught": caught,
        "check_changed_numbers_tested": tested,
        "check_false_alarms_on_correct_answers": clean_flags,
        "seconds_per_answer": round(sum(r["seconds"] for r in rows + text_rows) / max(len(rows + text_rows), 1), 1),
        "by_metric": {m: f"{sum(r['correct'] for r in rows if r['metric'] == m)}/{sum(r['metric'] == m for r in rows)}"
                      for m in Counter(r["metric"] for r in rows)},
        "model": chat.model, "embedder": Path(chat.embedder).name,
    }
    (OUT / "eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nFigure questions", n)
    for k in ("answer_correct", "correct_and_cited", "citation_holds_the_value", "cites_the_statement_page"):
        print(f"  {k:28s} {summary[k]:.1%}")
    print(f"  wrong answers flagged by the checks: {summary['wrong_answers_flagged']}/{len(wrong)} "
          f"({summary['wrong_answers_flagged_as_unit_mismatch']} as a unit mismatch); "
          f"correct answers flagged: {summary['correct_answers_flagged']}/{n - len(wrong)}")
    print(f"Text questions {len(text_rows)}: {summary['text_answers_with_citations']} cite a source; "
          f"numeric sentences supported by their citations {num_good}/{num_total}")
    print(f"Number check: changed numbers caught {caught}/{tested}; false alarms on correct answers {clean_flags}/{tested}")
    print(f"Written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
