# Design

## 1. Problem

Comparing companies from their annual reports means reading 250–600 pages per report, finding the
financial statements, transcribing figures, computing ratios, and connecting changes in the numbers
with explanations in the narrative sections. The difficult parts are:

- statements occupy a handful of pages inside long narrative documents;
- tables mix units (₹ crore, ₹ lakh), Indian digit grouping (1,38,279), standalone and consolidated
  statements, and restated prior-year figures;
- reasons for changes are in text, not tables;
- every claim in a research note needs a source.

## 2. Scope

| Company | Reports | Notes |
|---|---|---|
| Mahindra & Mahindra | FY2024, FY2025, FY2026 | |
| Maruti Suzuki | FY2024, FY2025, FY2026 | |
| Tata Motors | FY2024, FY2025 | Demerged in 2025 into passenger-vehicle (TMPV, incl. JLR) and commercial-vehicle (TMCV) companies; their FY2026 reports are used only to describe the demerger |

Mahindra and Maruti reports are laid out as two-page spreads; each PDF page is split into its two
printed pages before parsing. Consolidated statements are used by default.

## 3. Pipeline

| Stage | Input | Output |
|---|---|---|
| Parse | PDF | Page text and tables with printed page numbers |
| Classify pages | Page text | `balance_sheet`, `profit_loss`, `cash_flow`, `notes`, `other` |
| Extract | Statement table | `{"metric": "revenue", "value": 152341.2, "unit": "INR crore", "year": "FY2026"}` |
| Validate | Extracted figures | Accepted, or flagged with a reason |
| Store | Validated figures, text chunks | SQLite rows with page references; Qdrant vectors |
| Retrieve | Question | Top passages with page references |
| Analyse | Validated figures, market prices | Ratios, scores, flags, peer statistics, valuation |
| Generate | Computed results, retrieved passages | Report narrative and chat answers with citations |

### Extracted metrics

The extraction model reads 23 figures, each for every period column of the statement:

| Statement | Metrics |
|---|---|
| Profit and loss | revenue from operations, other income, total income, cost of materials consumed, employee benefit expense, finance costs, depreciation and amortisation, total expenses, profit before tax, tax expense, net profit |
| Balance sheet | total assets, current assets, inventories, trade receivables, cash and cash equivalents, total equity, current and non-current borrowings, current liabilities, total liabilities |
| Cash flow | net cash from operating activities, purchase of property, plant and equipment |

Figures are copied as printed, in the statement's unit; the unit and period columns are part of the
output. Derived figures (EBITDA, total debt, free cash flow) are computed in Python, never by the
model.

### Extraction training data

NSE filings carry each quarterly result twice: an HTML statement and an XBRL instance. One example is
built per statement table: the HTML table is the input and the XBRL facts, scaled to the unit the
table is printed in, are the label. A label is kept only if its value is printed in the table, so
every target can be read from the input (checked for all 33,564 labels on every build).

The model is used on annual-report pages, which look different from NSE tables, and a first
fine-tune trained on NSE tables alone scored below the base model on report pages. Reading its errors
cell by cell gave two causes: it returned only one period column (report statements print the prior
year beside the current one) and it read the note-number and page-reference columns that sit between
a line item and its figures as the figure. The training data therefore has three layouts:

| Layout | Built from | Share of training examples |
|---|---|---|
| NSE table, original unit | each filing | 24% |
| Annual-report layout: no date rows, period headings ("Year ended 31st March, 2026", or just "2026"), note and page-reference columns, leader dots, report unit lines | each filing, re-rendered in two other units | 48% |
| Annual-report layout with current and prior year side by side | two filings of one company for the same period a year apart, rows matched on their line-item label | 29% |

Each layout keeps the rule that every label is printed in the input. Renderings are seeded per
filing, so the dataset is identical on every build.

Splits are by company, so no company, filing or table appears in two splits:

| Split | Companies | Examples |
|---|---|---|
| Train | Asian Paints, Bajaj Auto, Bharti Airtel, HCLTech, Hindustan Unilever, Infosys, L&T, Nestlé India, Reliance, Sun Pharma, Tata Steel, TCS, UltraTech Cement | 1,620 |
| Validation (checkpoint selection) | Wipro | 120 |
| Test, NSE tables | ITC, NTPC, Titan | 240 (+342 in annual-report layout) |
| Excluded from all of the above | M&M, Maruti, Tata Motors (TMPV, TMCV) | |

The automobile companies are excluded because their annual reports are the report-page test sets
and their year-end NSE filings carry the same full-year figures as those reports.

Two sets are built from annual-report statement pages, labelled with the audited full-year XBRL
figures and kept only where the figure appears on the page with the printed sign:

* **Development set:** Mahindra & Mahindra and Maruti FY2025 and FY2026 (24 statements, 207
  figures). The errors on these pages were read while the training layouts above were designed, so
  scores on it are not an unbiased estimate.
* **Report test set:** Tata Motors FY2025 and the FY2026 reports of the two companies formed by its
  demerger (18 statements, 138 figures). Built after the final training data was fixed and used once,
  for the final comparison.

Results on all of these sets are in [RESULTS.md](RESULTS.md).

Nine development-set cells are left out by a rule rather than by hand: where the page has a row named
exactly like the metric that shows a different figure from the one filed in XBRL. M&M files "Income
from operations" as revenue from operations while its statement also has a row called "Revenue from
operations", and files profit before the share of associates as profit before tax. Neither figure is
the one right answer for such a cell.

### Validation rules

Per period column:

1. Total assets equal total equity plus total liabilities (rounding tolerance 0.2% or two units).
2. Components do not exceed totals (current assets within total assets, inventories within current
   assets, employee cost within total expenses, and so on).
3. Balance-sheet totals are not negative; total income equals revenue plus other income.

Across columns:

4. A year-to-date flow is at least the quarter it contains and at most twice the pro-rata amount.
5. Large stable figures (revenue, total assets, equity) change by less than 5x between years.

Across reports, a prior-year figure is compared with the same figure as first reported; a difference
is recorded as a restatement and the later figure is used.

Two candidate rules were dropped because they fail on correct statements: net profit equal to profit
before tax less tax (the NSE format adds associates' profit and discontinued operations after tax),
and materials cost within total expenses (a fall in inventories can make it exceed the total).

Figures named in a failed check are excluded from analysis until resolved.

## 4. Models

| Model | Parameters | Method | Purpose |
|---|---|---|---|
| Logistic regression (TF-IDF) | — | Classical | Page-classifier baseline |
| MLP | ~1M | Trained from scratch | Page classifier |
| DistilBERT | 67M | Full fine-tuning | Page classifier; financial entity tagging (FiNER-139) |
| bge-small-en-v1.5 | 33M | Contrastive fine-tuning, hard negatives | Retrieval embeddings |
| Qwen3.5-2B | 2B | 16-bit LoRA | Extraction, narrative, chat |
| Qwen3.5-0.8B / 4B | — | 16-bit LoRA | Model-size comparison; 4B also used as a local evaluation judge |

**Training method.** Unsloth's Qwen3.5 guidance advises against 4-bit QLoRA training for this model
family because of larger quantisation error, so LoRA adapters are trained on a 16-bit base. LoRA on
the 2B model needs roughly 5 GB of GPU memory and is trained on a cloud T4. The merged model is
exported to GGUF and served through Ollama for local inference.

**Motivation for fine-tuning.** On the prompt *"Revenue from operations was Rs 1,38,279 crore in
FY2025"*, the base Qwen3.5-2B returned the value as the string `"1,38,279"`, and when served through
Ollama placed `"Rs 1,38,279 crore"` in the value field with an empty unit. Fine-tuning targets the
output schema, numeric parsing, units and Indian number formatting.

## 5. Data

### Training

| Dataset | Content | Labels |
|---|---|---|
| NSE Integrated Filing (Financials) | 301 quarterly filings, 21 companies (19 listed below plus Tata Motors' two successors, TMPV and TMCV), Mar 2025 – Sep 2026, standalone and consolidated; each an HTML statement paired with its XBRL | HTML as model input, XBRL facts as exact labels |
| FiNER-139 | 1.1M sentences, 139 XBRL entity types | Derived from XBRL |
| TAT-QA | 16.5k questions over tables and text | Expert-annotated |
| FinQA | 8.3k numerical reasoning questions | Expert-annotated |

XBRL companies span sectors deliberately: Reliance, TCS, Infosys, HCLTech, Wipro, ITC, Hindustan
Unilever, Nestlé India, Asian Paints, L&T, UltraTech Cement, Sun Pharma, Bharti Airtel, Tata Steel,
NTPC, Titan, Bajaj Auto, Mahindra & Mahindra, Maruti Suzuki.

### Evaluation (held out)

| Dataset | Purpose |
|---|---|
| Report-page extraction sets (XBRL labels, checked against the page) | Development: M&M and Maruti, 207 figures; test: Tata Motors, 138 figures |
| Page labels for all ten reports (rules, hand-checked) | Page classification; FY2026 reports are the test split |
| Retrieval questions (82, hand-checked answer pages) | Retrieval evaluation |
| IndFin-Bench | Questions on Indian filings (evaluation-only licence) |
| FinanceBench (open subset) | Questions over full filings with evidence pages |
| Fin-RATE | Cross-company and cross-year reasoning |

## 6. Financial analysis

All analysis is deterministic Python.

| Area | Measures |
|---|---|
| Growth | Revenue and PAT growth, two-year CAGR |
| Profitability | EBITDA margin, net margin, ROE, ROCE |
| DuPont | ROE = net margin × asset turnover × equity multiplier |
| Liquidity | Current ratio, quick ratio |
| Leverage | Debt-to-equity, interest coverage |
| Cash flow | Free cash flow, CFO/PAT |
| Scores | Altman Z-score, Piotroski F-score |
| Flags | Expense growth above revenue growth, CFO/PAT below 0.8, rising leverage, falling margins |
| Peer statistics | Distribution of each ratio across the 19 XBRL companies; percentile rank, z-score, correlations |
| Valuation | P/E and EV/EBITDA relative to peers |

Definitions used throughout:

| Measure | Definition |
|---|---|
| EBITDA | Profit before tax + finance costs + depreciation − other income |
| EBIT | Profit before tax + finance costs |
| Total debt | Current + non-current borrowings |
| ROE, ROA | Net profit / average equity, average total assets (closing balance when the opening one is unknown) |
| ROCE | EBIT / (total equity + total debt) |
| Altman Z'' | 6.56·WC/TA + 3.26·other equity/TA + 6.72·EBIT/TA + 1.05·equity/liabilities (version for non-US and non-manufacturing firms); safe above 2.6, distress below 1.1 |
| Piotroski F | Nine binary signals: ROA > 0, CFO > 0, ROA up, CFO > net profit, long-term leverage down, current ratio up, no new shares, gross margin up, asset turnover up |
| Peer z-score | (x − median) / (1.4826 · MAD), robust to single extreme companies |

The peer group's fundamentals come from the audited year-end XBRL filings (FY2025 and FY2026,
standalone and consolidated), so peer statistics do not depend on extraction quality. M&M and Bajaj
Auto consolidate lending subsidiaries, which raises their leverage and lowers cash conversion; the
report notes this when it compares them with manufacturers that do not.

## 7. Evaluation

| Stage | Metrics |
|---|---|
| Page classification | Accuracy, macro-F1, per-class P/R/F1, confusion matrix, PR-AUC, ECE |
| Entity tagging | Entity-level P/R/F1 (seqeval) |
| Extraction | Exact match, numeric accuracy (±0.5%), field-level P/R/F1, unit/period accuracy, JSON validity, hallucination rate |
| Validation | Recall on injected errors, false-alarm rate |
| Retrieval | Recall@1/5/10, Precision@K, MRR, nDCG@10 |
| Generation | Faithfulness, answer relevance, citation accuracy, numeric consistency, tool-call accuracy; judge–human agreement (Cohen's kappa) |
| Efficiency | Latency, tokens/s, peak memory, model size |

Uncertainty is reported with bootstrap 95% confidence intervals; paired comparisons use McNemar's
test (classification/extraction) and paired permutation tests (retrieval). Gold-set consistency is
measured with inter-annotator agreement.

### Experiments

1. Base vs fine-tuned Qwen3.5-2B for extraction; 0.8B and 4B for model-size comparison.
2. Logistic regression vs MLP vs DistilBERT for page classification, with MLP ablations.
3. BM25 vs dense vs hybrid vs hybrid with fine-tuned embeddings.
4. Encoder (DistilBERT) vs LLM for financial entity tagging.
5. LoRA rank (8/16/32) and training-set size (10–100%).
6. Error-detection rate of the validation rules.

## 8. Deployment

| Part | Service |
|---|---|
| Code | GitHub |
| Model weights, datasets | Hugging Face Hub |
| Frontend and pre-built reports | GitHub Pages |
| API (FastAPI, Ollama, SQLite, Qdrant) | Hugging Face Space (Docker, CPU) or self-hosted behind Cloudflare Tunnel |

The ten reports are processed offline; the deployed service serves the resulting database, index
and reports, and handles chat and occasional new uploads. Long-running uploads are processed as
background jobs whose per-stage status is exposed through the API and shown in the frontend.

## 9. Design decisions

| Observation | Decision |
|---|---|
| Tata Motors demerged in 2025 | Cover FY2024–FY2025; describe the demerger from the FY2026 TMPV and TMCV reports |
| 4-bit QLoRA not recommended for Qwen3.5 | 16-bit LoRA |
| 2B LoRA exceeds a 4 GB GPU | Cloud training; local quantised inference |
| Qwen3.5 linear-attention kernels need Triton | `triton-windows` locally; training on Linux |
| Mahindra and Maruti reports are two-page spreads | Split pages so citations refer to printed pages |
| Some fonts encode the second letter of "fi"/"ti" ligatures as zero-width glyphs, which sorted PyMuPDF extraction drops | Rebuild reading order from text lines, grouping lines into visual rows |
| Page-number position differs by publisher; Tata footers repeat section start pages | Read numbers from header/footer bands, discard values repeated across pages, resolve against the previous page |
| Reliance is a conglomerate | Used for training and peer statistics, not in the automobile peer comparison |
| Default RAG evaluation libraries call hosted APIs | Metrics implemented locally with a local judge model |
| Gold set is small | Report confidence intervals alongside point estimates |
| The Ollama build used locally cannot load Unsloth's GGUF export (tensor names differ) or LoRA adapters | Merge the adapter locally and write the merged weights into the GGUF Ollama already serves for the base model, quantised to the same Q8_0; base and fine-tuned models then differ only by the fine-tune |
| A fine-tune on NSE tables alone did not transfer to annual-report pages | Add annual-report layouts and two-year tables to the training data; keep a locked report test set (Tata Motors) built after the data was fixed |
