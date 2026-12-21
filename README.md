# Financial Document Intelligence

FinSight turns company annual reports into a verified, source-linked financial research report.

It reads long annual-report PDFs, locates the financial statements, extracts key figures with a
fine-tuned small language model, checks them against accounting identities, computes financial
analysis in Python, and generates a research report in which every number links back to the page
it came from. A chat interface answers follow-up questions with citations.

The first release focuses on three Indian automobile companies — Mahindra & Mahindra, Maruti Suzuki
and Tata Motors — for FY2024 to FY2026.

> **Status:** every stage works end to end: parsing, page classification, the fine-tuned
> extractor, validation, storage, analysis, valuation, the PDF report, chat with citations, the
> API and web page, and Docker deployment. The trained models are on the GitHub releases and
> [Hugging Face](https://huggingface.co/PrashaGujrati/finsight-models), with ten processed reports in a
> [demo dataset](https://huggingface.co/datasets/PrashaGujrati/finsight-demo). To run it on your own machine
> see the [Quick start](#quick-start) and [GUIDE.md](GUIDE.md); results are in [Results](#results), the full
> [results report](docs/RESULTS.md) and the [Roadmap](#roadmap).

---

## How it works

```
Annual report PDFs
  -> Parse            PyMuPDF; two-page spreads split; printed page numbers preserved
  -> Classify pages   balance sheet / P&L / cash flow / notes / other
  -> Extract          fine-tuned Qwen3.5-2B -> structured JSON per metric
  -> Validate         assets = liabilities + equity, components <= totals, cross-year consistency
  -> Store & search   SQLite (figures + page refs), Qdrant (text), BM25 + dense hybrid retrieval
  -> Analyse          ratios, DuPont, Altman Z, Piotroski F, red flags, peer statistics, valuation
  -> Report & chat    PDF report and web page, figures linked to pages; chat with page citations
```

Design principle: the model **extracts** and **explains**; it never performs arithmetic. All
calculations are deterministic Python, and every reported figure carries its source page.

In chat, a local model (Qwen3.5-2B by default, `FINSIGHT_CHAT_MODEL` to change it) answers from
the retrieved page passages and the company's validated figures, citing each by number. Citations
of sources it was not given are removed. Any number in the answer that appears in no source is
shown as unsupported, which catches the sums and conversions a small model gets wrong, and an amount
stated in a different unit from the source that holds it (crore for a figure printed in million)
is flagged as well.

Everything runs locally on open-weight models. No paid API is required.

## Models

| Component | Model | Training |
|---|---|---|
| Page classifier (baseline) | Logistic regression on TF-IDF | scikit-learn |
| Page classifier | MLP (PyTorch) | Trained from scratch |
| Page classifier, financial entity tagging | DistilBERT | Full fine-tuning |
| Retrieval embeddings | bge-small-en-v1.5 | Contrastive fine-tuning with hard negatives |
| Extraction, narrative, chat | Qwen3.5-2B | 16-bit LoRA |

Qwen3.5-2B is fine-tuned on a Colab T4 GPU and served locally through Ollama. The adapter is merged
on the local machine and its weights are written into the GGUF file Ollama serves for the base model
(`training/patch_gguf.py`), so base and fine-tuned models run at the same quantisation (Q8_0) and
differ only by the fine-tune. QLoRA is not used because 4-bit training is not recommended for the
Qwen3.5 family.

## Data

| Source | Use |
|---|---|
| NSE quarterly filings (21 companies, Mar 2025 – Sep 2026): HTML statement + XBRL | Paired input/label examples for extraction training; peer statistics |
| FiNER-139 | Financial entity tagging |
| TAT-QA, FinQA | Table and numerical reasoning |
| IndFin-Bench, FinanceBench, Fin-RATE | Evaluation only |
| Company annual reports (10 PDFs) | Documents analysed |

Raw data is not stored in this repository. `scripts/download_nse_filings.py` fetches the NSE filings
and writes `data/raw/nse/manifest.csv`; links and licences for all other datasets are in
[data/README.md](data/README.md).

## Evaluation

Each stage is evaluated separately:

- **Page classification:** macro-F1, per-class precision/recall, confusion matrix, calibration (ECE)
- **Extraction:** exact match, numeric accuracy within ±0.5%, unit and period accuracy, JSON validity, hallucination rate
- **Validation:** detection rate on injected errors, false-alarm rate
- **Retrieval:** Recall@K, MRR, nDCG@10
- **Generation:** faithfulness, citation accuracy, numeric consistency, tool-call accuracy
- **Statistics:** bootstrap confidence intervals, McNemar's test, paired permutation tests

Planned comparisons include base vs fine-tuned Qwen3.5-2B, model size (0.8B / 2B / 4B), LoRA rank,
classical vs neural page classifiers, and keyword vs dense vs hybrid retrieval.

## Results

All test sets are held out from training; see [docs/DESIGN.md](docs/DESIGN.md) for how each split is
built and checked, and [docs/RESULTS.md](docs/RESULTS.md) for the full report with error analysis,
significance tests and training details.

**Statement extraction** (exact match on every labelled figure; Tata Motors pages were never used
in training or design and were run once)

| Test set | Base Qwen3.5-2B, schema-constrained | Fine-tuned v1 | Fine-tuned v3 |
|---|---|---|---|
| **Tata Motors annual-report pages (138 figures)** | 0.725 | 0.761 | **0.978** |
| M&M and Maruti report pages, development (207) | 0.855 | 0.642 | 0.986 |
| ITC, NTPC, Titan NSE tables (884) | 0.931 | 1.000 | 1.000 |
| Same tables in annual-report layout (908) | 0.668 | 0.797 | 1.000 |
| Figures not printed on the page, Tata Motors | 9.4% | 0.9% | 0.0% |

![Exact match by model and test set](results/extraction/comparison.png)

The first fine-tune (v1), trained on NSE tables only, was perfect on NSE tables but no better than
the base model on annual-report pages: it dropped the prior-year column and read note numbers as
figures. v3 adds training tables in annual-report layout and with two years side by side, and
gets every period column right on every test set (exact McNemar test against the base model on
the Tata Motors pages: 35 figures to 0, p = 6e-11). A full 512-page report runs through the
pipeline in 55 seconds on a laptop.

**Statements from other countries** (v4: v3 trained further on 322 statements from European
annual reports; full comparison in [docs/INTERNATIONAL.md](docs/INTERNATIONAL.md))

| Test set | v3 | v4 |
|---|---|---|
| 231 statements, 216 from countries not in training (AT, BE, NO, PL, PT), exact match | 0.589 | **0.747** |
| Same, share of returned figures that are right | 0.666 | **0.922** |
| Same, unit (currency and scale) right | 0.000 | **0.944** |
| Same 231 statements, v4 with free-form output (the pipeline default), exact match | | **0.843** |
| Tesla 10-K 2025 through the full pipeline: correct / wrong figures, unit | 15 / 5, INR | 15 / 0, **USD** |
| Indian test sets above | 0.978–1.000 | 0.978–1.000 |

![v3 and v4 on international and Indian test sets](results/extraction/international.png)

**Page classification** (train on FY2024–25 reports, test on the four FY2026 reports, 2,113 pages;
mean ± sd over three seeds)

| Model | Parameters | Macro-F1 | Macro-F1, page headings removed |
|---|---|---|---|
| Logistic regression, TF-IDF | — | 0.918 | 0.891 |
| MLP, TF-IDF (from scratch) | 1.0M | 0.967 ± 0.007 | 0.912 |
| MLP, no class weights | 1.0M | 0.982 ± 0.015 | 0.981 |
| DistilBERT, fine-tuned | 67M | **0.995 ± 0.003** | 0.644 |
| DistilBERT, without rare-class oversampling | 67M | 0.684 ± 0.181 | 0.390 |

DistilBERT is not significantly better than the MLP (McNemar p = 1.0; the two disagree on 23 of
2,113 pages) and depends on page headings: with the first six lines removed its macro-F1 falls to
0.64 while the MLP keeps 0.98. With only 10–20 training pages per statement type, DistilBERT needs
the rare classes oversampled; without it, it labels every statement page as a cash flow statement.

**Validation rules** (394 statements from NSE filings, one error injected at a time)

| | Rate |
|---|---|
| False alarms on correct statements | 0.000 |
| Errors detected: unit slip / extra digit / sign flip | 0.79 / 0.71 / 0.67 |
| Errors detected: wrong row / dropped digit / transposed digits | 0.50 / 0.47 / 0.20 |

**Retrieval** (82 questions over eight reports, answer pages checked by hand; bge-small-en-v1.5 base)

| Method | Recall@10 | MRR | MRR, narrative questions | Recall@10, statement questions |
|---|---|---|---|---|
| BM25 | 0.585 | 0.384 | 0.699 | 0.333 |
| Dense | 0.366 | 0.203 | 0.274 | 0.292 |
| Hybrid (RRF) | 0.512 | 0.328 | 0.567 | 0.354 |

Hybrid does not beat BM25 (permutation test on MRR, p = 0.10) because the general-purpose embedding
model is weak on these number-heavy reports. Questions whose answer is a statement figure are found
poorly by every method: the same figures appear on highlights pages, ten-year summaries and notes.
These questions are routed to the classified statement pages and the extracted figures instead.

**Fine-tuned embedder.** bge-small-en-v1.5 trained with a contrastive loss on 2,020 Fin-RATE
questions about financial filings, each with its answering passage and a hard negative from the
same company (`scripts/finetune_embedder.py`, one epoch, a few minutes on a 4 GB GPU). It never sees
the annual reports above. Chat uses it.

| Same 82 questions | Recall@10 | MRR | MRR, narrative | Recall@10, statement |
|---|---|---|---|---|
| Dense, fine-tuned | 0.549 | **0.333** (base 0.203, p < 0.001) | 0.477 | 0.458 |
| Hybrid, fine-tuned | 0.610 | **0.399** (base 0.328, p = 0.008) | 0.672 | 0.417 |

On held-out Fin-RATE companies (480 questions, search over 15,311 passages) MRR rises from 0.215
to 0.442 and recall@5 from 0.304 to 0.577 (`results/retrieval/embedder_finetune.json`). Hybrid
with the fine-tuned model now edges past BM25 on MRR (0.399 against 0.384), but the difference is
not significant on 82 questions.

**Chat and citation checks** (`scripts/eval_chat.py`, `results/chat/`). 39 questions with a known
answer, one per company, fiscal year and line item (revenue from operations, net profit, total
assets, operating cash flow), asked with the company selected; the expected figure and its page come
from the validated figures. 10 further questions are about the reports' text.

| Measure | Result |
|---|---|
| Answer states the right figure (within 0.5%) | 31/39 (79.5%); every right answer cites a source |
| Cited source holds the figure / cites the statement page it was read from | 76.9% / 74.4% |
| Wrong numbers planted in the right answers (figure changed by 3.7%) caught by the number check | 31/31, no false alarms |
| Real wrong answers flagged by the checks | 4/8 (all four unit errors); right answers flagged 0/31 |
| Text questions answered with a citation | 10/10; 17 of 22 sentences with a number are supported by their citations |

The eight wrong answers all quote a number that is in a source: four state an INR million figure
as crore (flagged by the unit check), two give total revenue for revenue from operations, and two
give another year's or the standalone operating cash flow. Matching an answer's line item to the
source's is the next check to build; until then the citation opens the page with the line item.

## Web page

`uvicorn finsight.api.app:app` serves a single-page app at http://127.0.0.1:8000, plain JavaScript
with no build step and no external fonts or scripts, so it works offline.

- **Overview.** Drop one or more PDFs anywhere on the page. Company, fiscal year and document ID
  are guessed from the file name and can be edited. Each report's progress is followed stage by
  stage (read, classify, extract, check), with a map of its pages coloured by the classifier's
  label and the statement being read highlighted.
- **Companies and Compare.** Headline figures, charts, the figures by year, ratios, valuation
  against peers, and red flags. Clicking any figure opens its source page in a side panel.
- **Ask the reports.** Questions over all reports, one company, or one report. The answer streams
  in as the model writes it. Numbered citations open the cited page, and numbers that appear in
  no source, or in a different unit from their source, are marked.
- **PDF reports.** Builds the written analysis for a company, with the summary written by the
  model or from a template, and shows it in the page for reading or download.
- **Documents.** Where the statements sit in each report, the extracted statements, and which
  validation checks failed.

## Quick start

Nothing has to be trained or processed: the models and ten processed annual reports are published,
and the app opens with every figure, chart, PDF report and question ready.

| What | Where |
|---|---|
| Models: extractor (GGUF and LoRA adapter), page classifier, search embedder | [Hugging Face](https://huggingface.co/PrashaGujrati/finsight-models) and the GitHub releases |
| Ten processed reports: database, PDFs, search vectors | [Hugging Face dataset](https://huggingface.co/datasets/PrashaGujrati/finsight-demo) |

**With Docker** (Docker Desktop, about 15 GB of disk; the first start downloads about 5.5 GB):

```bash
git clone https://github.com/Prashagujrati19/financial-document-intelligence.git
cd financial-document-intelligence
docker compose up --build        # then open http://localhost:8000
```

**With Python** (Python 3.12, [Ollama](https://ollama.com/download), about 10 GB of disk):

```bash
git clone https://github.com/Prashagujrati19/financial-document-intelligence.git
cd financial-document-intelligence
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --torch-backend=auto
uv pip install --python .venv/Scripts/python.exe -r requirements-app.txt
ollama pull qwen3.5:2b
.venv/Scripts/python.exe scripts/fetch_models.py --demo     # models, registered in Ollama, and the ten reports
.venv/Scripts/python.exe -m uvicorn finsight.api.app:app    # then open http://127.0.0.1:8000
```

On Linux and macOS use `.venv/bin/python`. An NVIDIA GPU makes processing new reports and answering
questions fast; browsing works the same on a CPU. [GUIDE.md](GUIDE.md) covers each page of the app,
the command line, settings and troubleshooting.

## Run with Docker

```bash
docker compose up --build        # then open http://localhost:8000
```

Two services: `app` (the API and web page, built from the Dockerfile) and `ollama`. On first start
the app downloads the page classifier, the search embedder and the v4 extractor from the GitHub
releases into a volume, and the ollama service registers the extractor and pulls `qwen3.5:2b` for
summaries and chat. With `FINSIGHT_DEMO=1` (set in the compose file) the ten processed reports are
downloaded too, from the [demo dataset](https://huggingface.co/datasets/PrashaGujrati/finsight-demo),
so the page opens with data in it. The database and uploads are kept in the `data`
volume. Without a GPU the models run on the CPU, which makes processing a report slow; the compose
file has a commented block for an NVIDIA GPU. [GUIDE.md](GUIDE.md) has the full setup.

### On Modal (GPU only while a report is processed)

`deploy/modal_app.py` runs the web page on a CPU container and starts a T4 GPU only when a report
is uploaded; the GPU stops two minutes after the job. Modal needs a payment method on the account
before it runs GPU functions. The models, the ten reports and a starting database can be uploaded
to the volumes with `modal volume put`; then:

```bash
modal run deploy/modal_app.py::setup     # registers the extractor in the GPU's Ollama, pulls qwen3.5:2b
modal deploy deploy/modal_app.py         # prints the URL of the web page
```

## Development setup

For training and evaluation as well as running the app. Requirements: Python 3.12, an NVIDIA GPU
with CUDA for local training of the smaller models, and [Ollama](https://ollama.com) for local
inference.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --torch-backend=auto
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
ollama pull qwen3.5:2b

# trained models from the GitHub releases: page classifier, embedder and extractor (registered
# in Ollama); --source hf for Hugging Face, --demo for the ten processed reports
python scripts/fetch_models.py

# verify the environment
.venv/Scripts/python.exe scripts/env_check.py

# download NSE filings (XBRL + HTML statements)
.venv/Scripts/python.exe scripts/download_nse_filings.py

# split the annual reports into printed pages, then label page types
.venv/Scripts/python.exe scripts/parse_reports.py
.venv/Scripts/python.exe scripts/label_pages.py

# process one annual report end to end (needs the extractor model in Ollama)
python scripts/process_report.py --pdf <report.pdf> --doc-id MSIL_FY2026 --company "Maruti Suzuki" --fiscal-year 2026

# or all ten reports; --revalidate re-runs the checks on stored output without the model
python scripts/process_report.py --all

# PDF report per company (about 13 pages): growth, margins and costs, DuPont, working capital,
# solvency, cash quality, Piotroski, standalone vs consolidated, peers, red flags, page references
# Amounts are in the company's own currency: INR crore for Indian reports, millions otherwise
python scripts/make_report.py --company "Maruti Suzuki"     # or --all; --no-model for a template summary

# share prices (Yahoo Finance) and multiples against sector peers -> results/analysis/valuation.csv;
# the PDF report and the web page read the saved prices
python scripts/value_companies.py --refresh

# API and web page (http://127.0.0.1:8000)
uvicorn finsight.api.app:app
#   POST /api/reports (multipart: file, doc_id, company, fiscal_year) -> job_id
#   GET  /api/jobs, /api/jobs/{job_id}, /api/status (which models are ready)
#   GET  /api/documents, /api/documents/{doc_id}/facts | /issues | /pages | /pdf
#   GET  /api/documents/{doc_id}/page/{page_no} -> the PDF opened at that page (spreads resolved)
#   GET  /api/analysis?scope=consolidated, /api/valuation?company=...
#   GET  /api/report?company=...&scope=consolidated&summary=model|template (PDF; inline=true to view)
#   POST /api/chat {"question": ..., "company": ... | "doc_id": ...} -> answer, cited pages, numbers found in no source
#   POST /api/chat/stream  the same answer as server-sent events, written as the model generates it

# tests
.venv/Scripts/python.exe -m pytest tests
```

On Windows, Qwen3.5's linear-attention kernels additionally need `triton-windows`.

## Roadmap

- [x] Environment and dependency verification
- [x] Data collection: annual reports, XBRL filings, public datasets
- [x] PDF parsing: spread splitting, printed page numbers, row-preserving text
- [x] Page labels for all ten reports
- [x] Page classifiers (logistic regression, MLP, DistilBERT)
- [x] XBRL-derived training data and report-page evaluation sets
- [x] Qwen3.5-2B LoRA fine-tuning and evaluation
- [x] Statements from other countries: ESEF training data, currency-aware prompt (v4)
- [x] Validation rules, SQLite storage, hybrid retrieval
- [x] End-to-end pipeline: PDF to stored, validated figures
- [x] Embedding fine-tuning for retrieval
- [x] Financial analysis: ratios, DuPont, Altman Z'', Piotroski F, red flags, peer statistics
- [x] Valuation: P/E, P/B, EV/EBITDA, EV/revenue and FCF yield against sector peers
- [x] PDF company report: 17 charts, DuPont, working capital, solvency, cash quality, peers, checked summary
- [x] Chat: questions answered from the report pages and validated figures, with page citations
- [x] FastAPI backend with job status tracking
- [x] Web frontend: uploads with live progress, company view, comparison, streamed cited answers, PDF report studio
- [x] Chat evaluation: answer accuracy, citation support, number and unit checks (`scripts/eval_chat.py`)
- [x] Deployment: Docker Compose (tested); models and demo reports on Hugging Face; Modal setup with a GPU only during processing (`deploy/modal_app.py`, not yet run)

## Documentation

- [GUIDE.md](GUIDE.md) — setting up and using FinSight on your own machine
- [docs/DESIGN.md](docs/DESIGN.md) — architecture, design decisions and evaluation plan
- [docs/RESULTS.md](docs/RESULTS.md) — results of every evaluated component
- [docs/INTERNATIONAL.md](docs/INTERNATIONAL.md) — extraction on European and US reports, v3 and v4 compared

## Disclaimer

This project is for research and educational purposes. Its output is not investment advice.
Annual reports and filings belong to their respective companies; datasets are used under their
own licences.
