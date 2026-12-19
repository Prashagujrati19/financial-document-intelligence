# Financial Document Intelligence

FinSight turns company annual reports into a verified, source-linked financial research report.

It reads long annual-report PDFs, locates the financial statements, extracts key figures with a
fine-tuned small language model, checks them against accounting identities, computes financial
analysis in Python, and generates a research report in which every number links back to the page
it came from. A chat interface answers follow-up questions with citations.

The first release focuses on three Indian automobile companies — Mahindra & Mahindra, Maruti Suzuki
and Tata Motors — for FY2024 to FY2026.

> **Status:** under active development. The environment, data collection and design are complete;
> the pipeline components are being implemented. See [Roadmap](#roadmap).

---

## How it works

```
Annual report PDFs
  -> Parse            Docling + PyMuPDF; two-page spreads split; page numbers preserved
  -> Classify pages   balance sheet / P&L / cash flow / notes / other
  -> Extract          fine-tuned Qwen3.5-2B -> structured JSON per metric
  -> Validate         assets = liabilities + equity, components <= totals, cross-year consistency
  -> Store & search   SQLite (figures + page refs), Qdrant (text), BM25 + dense hybrid retrieval
  -> Analyse          ratios, DuPont, Altman Z, Piotroski F, red flags, peer statistics, valuation
  -> Report & chat    HTML report with charts and citations; chat with tool calls
```

Design principle: the model **extracts** and **explains**; it never performs arithmetic. All
calculations are deterministic Python, and every reported figure carries its source page.

Everything runs locally on open-weight models. No paid API is required.

## Models

| Component | Model | Training |
|---|---|---|
| Page classifier (baseline) | Logistic regression on TF-IDF | scikit-learn |
| Page classifier | MLP (PyTorch) | Trained from scratch |
| Page classifier, financial entity tagging | DistilBERT | Full fine-tuning |
| Retrieval embeddings | bge-small-en-v1.5 | Contrastive fine-tuning with hard negatives |
| Extraction, narrative, chat | Qwen3.5-2B | 16-bit LoRA |

Qwen3.5-2B is fine-tuned on a cloud T4 GPU and served locally as a quantised GGUF model through Ollama.
QLoRA is not used because 4-bit training is not recommended for the Qwen3.5 family.

## Data

| Source | Use |
|---|---|
| NSE quarterly filings (19 companies, Mar 2025 – Sep 2026): HTML statement + XBRL | Paired input/label examples for extraction training; peer statistics |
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

## Setup

Requirements: Python 3.12, an NVIDIA GPU with CUDA for local training of the smaller models, and
[Ollama](https://ollama.com) for local inference.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --torch-backend=auto
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
ollama pull qwen3.5:2b

# verify the environment
.venv/Scripts/python.exe scripts/env_check.py

# download NSE filings (XBRL + HTML statements)
.venv/Scripts/python.exe scripts/download_nse_filings.py

# split the annual reports into printed pages, then label page types
.venv/Scripts/python.exe scripts/parse_reports.py
.venv/Scripts/python.exe scripts/label_pages.py

# tests
.venv/Scripts/python.exe -m pytest tests
```

On Windows, Qwen3.5's linear-attention kernels additionally need `triton-windows`.

## Roadmap

- [x] Environment and dependency verification
- [x] Data collection: annual reports, XBRL filings, public datasets
- [x] PDF parsing: spread splitting, printed page numbers, row-preserving text
- [x] Page labels for all ten reports
- [ ] Statement table extraction
- [ ] Page classifiers (logistic regression, MLP, DistilBERT)
- [ ] Gold evaluation set and XBRL-derived training data
- [ ] Qwen3.5-2B LoRA fine-tuning and evaluation
- [ ] Validation rules, storage and hybrid retrieval
- [ ] Financial analysis engine
- [ ] Report generation and chat interface
- [ ] FastAPI backend with job status tracking, web frontend, deployment

## Documentation

- [docs/DESIGN.md](docs/DESIGN.md) — architecture, design decisions and evaluation plan

## Disclaimer

This project is for research and educational purposes. Its output is not investment advice.
Annual reports and filings belong to their respective companies; datasets are used under their
own licences.
