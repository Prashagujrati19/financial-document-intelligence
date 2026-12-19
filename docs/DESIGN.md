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

Revenue, EBITDA, PAT, total assets, total liabilities, equity, current assets, current liabilities,
inventory, receivables, total debt, cash and equivalents, operating cash flow, capital expenditure,
interest expense.

### Validation rules

1. Total assets equal total liabilities plus equity (within rounding tolerance).
2. Components do not exceed their totals.
3. A figure for a given year agrees across reports; when a later report restates it, the restated
   value is used and the change is recorded.

Figures failing a rule are flagged and excluded from analysis until resolved.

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
| NSE Integrated Filing (Financials) | 276 quarterly filings, 19 companies, Mar 2025 – Sep 2026, standalone and consolidated; each an HTML statement paired with its XBRL | HTML as model input, XBRL facts as exact labels |
| FiNER-139 | 1.1M sentences, 139 XBRL entity types | Derived from XBRL |
| TAT-QA | 16.5k questions over tables and text | Expert-annotated |
| FinQA | 8.3k numerical reasoning questions | Expert-annotated |

XBRL companies span sectors deliberately: Reliance, TCS, Infosys, HCLTech, Wipro, ITC, Hindustan
Unilever, Nestlé India, Asian Paints, L&T, UltraTech Cement, Sun Pharma, Bharti Airtel, Tata Steel,
NTPC, Titan, Bajaj Auto, Mahindra & Mahindra, Maruti Suzuki.

### Evaluation (held out)

| Dataset | Purpose |
|---|---|
| Gold set (hand-labelled, cross-checked against XBRL) | ~120 metric values and 50 questions with answer pages |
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
