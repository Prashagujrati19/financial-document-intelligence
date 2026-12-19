"""Contrastive fine-tuning of bge-small-en-v1.5 for financial-filing retrieval.

Data: Fin-RATE DR-QA, 2,500 questions each tied to the filing passage that
answers it, over a corpus of 15,311 passages from 43 companies. Companies are
split 80/20, so test questions come from companies the model was not trained on.

Each training example is (question, answering passage, hard negative), where the
hard negative is the highest-ranked BM25 passage from the same company that is
not the answer: text that shares the question's vocabulary but does not answer
it. Loss: multiple-negatives ranking (InfoNCE) - every other passage in the batch
is an additional negative.

The base and fine-tuned models are compared on the held-out companies (search
over the whole corpus). Results: results/retrieval/embedder_finetune.json
Model: checkpoints/bge-small-finsight
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.evaluation.retrieval import paired_permutation_test, score_question  # noqa: E402
from finsight.retrieval.index import DEFAULT_EMBEDDER, QUERY_PREFIX, tokenize  # noqa: E402

FINRATE = ROOT / "data" / "external" / "fin_rate"
OUT_MODEL = ROOT / "checkpoints" / "bge-small-finsight"
OUT_RESULTS = ROOT / "results" / "retrieval" / "embedder_finetune.json"
TEST_FRACTION = 0.2
SEED = 11


def company(title: str) -> str:
    return title.split("_")[0]


def evaluate(model, corpus_ids, corpus_vecs, questions) -> list[dict]:
    q_vecs = model.encode([QUERY_PREFIX + q["question"] for q in questions], batch_size=64,
                          normalize_embeddings=True, convert_to_numpy=True)
    rows = []
    for q, v in zip(questions, q_vecs):
        top = np.argsort(-(corpus_vecs @ v))[:10]
        rows.append(score_question([corpus_ids[i] for i in top], {q["doc_id"]}))
    return rows


def summarise(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main() -> int:
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer, losses
    from sentence_transformers.trainer import SentenceTransformerTrainer
    from sentence_transformers.training_args import SentenceTransformerTrainingArguments
    from datasets import Dataset

    corpus = {d["_id"]: d for d in map(json.loads, (FINRATE / "corpus" / "corpus.jsonl").open(encoding="utf-8"))}
    questions = json.load((FINRATE / "qa" / "DR-QA.json").open(encoding="utf-8"))
    companies = sorted({company(corpus[q["doc_id"]]["title"]) for q in questions})
    random.Random(SEED).shuffle(companies)
    test_companies = set(companies[:round(TEST_FRACTION * len(companies))])
    train_q = [q for q in questions if company(corpus[q["doc_id"]]["title"]) not in test_companies]
    test_q = [q for q in questions if company(corpus[q["doc_id"]]["title"]) in test_companies]
    print(f"companies {len(companies)} (test {len(test_companies)}); questions train {len(train_q)} test {len(test_q)}")

    # Hard negatives: best BM25 passage of the same company that is not the answer.
    by_company = defaultdict(list)
    for cid, d in corpus.items():
        by_company[company(d["title"])].append(cid)
    bm25 = {c: BM25Okapi([tokenize(corpus[i]["text"]) for i in ids]) for c, ids in by_company.items()
            if c not in test_companies}
    triples = []
    for q in train_q:
        c = company(corpus[q["doc_id"]]["title"])
        scores = bm25[c].get_scores(tokenize(q["question"]))
        ranked = [by_company[c][i] for i in np.argsort(-scores)]
        negative = next(cid for cid in ranked if cid != q["doc_id"])
        triples.append({"anchor": QUERY_PREFIX + q["question"], "positive": corpus[q["doc_id"]]["text"],
                        "negative": corpus[negative]["text"]})

    corpus_ids = list(corpus)
    corpus_texts = [corpus[i]["text"] for i in corpus_ids]

    base = SentenceTransformer(DEFAULT_EMBEDDER)
    base.max_seq_length = 512
    base_rows = evaluate(base, corpus_ids, base.encode(corpus_texts, batch_size=64, normalize_embeddings=True,
                                                        convert_to_numpy=True), test_q)

    model = SentenceTransformer(DEFAULT_EMBEDDER)
    model.max_seq_length = 512
    args = SentenceTransformerTrainingArguments(
        output_dir=str(ROOT / "checkpoints" / "_embedder_tmp"), num_train_epochs=1,
        per_device_train_batch_size=16, learning_rate=2e-5, warmup_ratio=0.1, fp16=True,
        batch_sampler="no_duplicates", save_strategy="no", logging_steps=20, report_to="none", seed=SEED)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=Dataset.from_list(triples),
                                         loss=losses.MultipleNegativesRankingLoss(model))
    trainer.train()
    model.save(str(OUT_MODEL))

    tuned_rows = evaluate(model, corpus_ids, model.encode(corpus_texts, batch_size=64, normalize_embeddings=True,
                                                           convert_to_numpy=True), test_q)
    result = {
        "train_questions": len(train_q), "test_questions": len(test_q), "test_companies": sorted(test_companies),
        "base": summarise(base_rows), "fine_tuned": summarise(tuned_rows),
        "permutation_p_mrr": paired_permutation_test(np.array([r["mrr"] for r in tuned_rows]),
                                                     np.array([r["mrr"] for r in base_rows])),
    }
    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.write_text(json.dumps(result, indent=2))
    for name in ("base", "fine_tuned"):
        s = result[name]
        print(f"{name:<11} R@1 {s['recall@1']:.3f}  R@5 {s['recall@5']:.3f}  R@10 {s['recall@10']:.3f}  "
              f"MRR {s['mrr']:.3f}  nDCG@10 {s['ndcg@10']:.3f}")
    print(f"permutation p (MRR): {result['permutation_p_mrr']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
