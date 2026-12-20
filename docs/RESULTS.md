# FinSight results

The released extraction model is **v3** (`finsight-extractor` in Ollama).
v4, trained further on statements from European annual reports, is compared with v3 on
non-Indian reports in [INTERNATIONAL.md](INTERNATIONAL.md).

This report covers every evaluated component: statement extraction with the fine-tuned
Qwen3.5-2B, page classification, the validation rules, and retrieval. Extraction is covered in
the most detail, because it is the component that was fine-tuned and that went through
several iterations. How each split is built is in [DESIGN.md](DESIGN.md); the raw outputs behind
every number are in [results/](../results).

## Summary

| Component | Test set | Result |
|---|---|---|
| Statement extraction, fine-tuned Qwen3.5-2B (v3) | Tata Motors annual-report pages, never used in training or design | **97.8% of figures exact** (95% CI 93.8–99.3%), against 72.5% for the base model |
| | Held-out companies' NSE tables, original and annual-report layout | 100% exact on both |
| | Figures not printed on the page (hallucinations) | 0 on every test set |
| Statement extraction, v4 | 231 statements from European companies outside training, 216 of them from countries not in training | **74.7% of figures exact**, 92.2% of returned figures right, against 58.9% and 66.6% for v3; no loss on the Indian test sets |
| Page classification, DistilBERT | Four FY2026 reports, 2,113 pages | Macro-F1 0.995 ± 0.003; not significantly better than a 1M-parameter MLP |
| Validation rules | 394 statements with one injected error each | No false alarms; 56% of injected errors caught |
| Retrieval, BM25 | 82 questions over eight reports | MRR 0.384; hybrid retrieval with a general-purpose embedder does not beat it |
| End-to-end pipeline | All ten annual reports | All six primary statements found in every report; 910 figures stored, 48 held back by validation |

---

## 1. Statement extraction

### 1.1 Task and metrics

The model receives the text of one financial statement (balance sheet, statement of profit and
loss, or cash flow statement), as read from the PDF page, and returns JSON:

```json
{"unit": "INR million",
 "columns": [{"period_end": "2026-03-31", "months": 12}, {"period_end": "2025-03-31", "months": 12}],
 "values": {"revenue_from_operations": [1832661.0, ...], "other_income": [43919.0, ...],
            "profit_before_tax": [188629.0, ...], ...}}
```

There are 23 target metrics (11 profit and loss, 10 balance sheet, 2 cash flow), with one value
per period column. Labels come from the company's XBRL filing with the stock exchange and are kept
only where the figure is printed on the page, with the sign it is printed with.

| Metric | Definition |
|---|---|
| Exact match | Share of labelled figures the model returns exactly (to two decimals), in the right column. Missing figures count as wrong. |
| Column accuracy | Share of statements whose whole list of period columns is exactly right |
| Valid output | Share of statements whose output parses as JSON with the expected structure |
| Hallucination rate | Share of returned figures that are not printed anywhere in the input text |

Exact match is the headline metric. A figure that is off by one digit is as unusable in a
financial report as a missing one, so no partial credit is given; the share within ±0.5% is also
recorded in the result files and differs from exact match by at most one percentage point.

### 1.2 Test sets

| Set | Source | Statements | Figures | Role |
|---|---|---|---|---|
| **Report test** | Tata Motors FY2025 report and the FY2026 reports of its two demerged successors (TMPV, TMCV) | 18 | 138 | Final test. Built after the training data was fixed; run once per model. |
| Report development | Mahindra & Mahindra and Maruti Suzuki, FY2025 and FY2026 reports | 24 | 207 | Error analysis for the training-data design. Not an unbiased estimate (see 1.5). |
| NSE test | ITC, NTPC, Titan quarterly filings, as published | 60 | 884 | Held-out companies, training-like layout |
| NSE test, report layout | The same ITC, NTPC, Titan tables re-rendered in annual-report layout | 60 | 908 | Held-out companies, report-like layout |

The NSE sets hold 240 and 342 tables in total; the first 60 of each are scored for every model,
to keep the comparison runs within the local compute budget.

**Leakage controls.** No company appears in more than one split. Mahindra, Maruti and Tata Motors
(and its successors TMPV and TMCV) are excluded from training and validation entirely, because
their year-end NSE filings carry the same full-year figures as their annual reports. A check over
all splits finds no shared company, no shared filing and no identical input text. Of the figures checked, two development-set
values also occur somewhere in a training table; both are coincidental, and no training table
shares more than two figures with any test statement.

### 1.3 Models

All three models run through the same local Ollama runtime, from the same Q8_0 GGUF base. The
fine-tuned adapters are merged and written into the base model's GGUF file
(`training/patch_gguf.py`), so the base and fine-tuned models differ only by the fine-tune and
not by quantisation. Decoding is identical for all three: temperature 0, no repetition or
presence penalty, up to 2,048 output tokens, 6,144-token context.

| Model | Training data |
|---|---|
| Base Qwen3.5-2B | None. Decoding is constrained to the output JSON schema; without the constraint the base model returns its own key names, and 0% of its figures can be scored. |
| v1 | 1,323 NSE tables: each filing in its original layout and unit, plus two re-renderings in other units. This set included Mahindra and Maruti filings, so v1's development-set score is not leak-free; it is reported as a first attempt. |
| v3 | 1,620 tables from 13 companies in three layouts (Section 1.5), validated on 120 Wipro tables. LoRA rank 16 on all attention and MLP projections, 2 epochs. |

A second fine-tune (v2) was stopped before it finished, after its training data was found to be
incomplete. It was not evaluated.

### 1.4 Results

![Exact match by model and test set](../results/extraction/comparison.png)

| Test set | Model | Exact match (95% CI) | Column accuracy | Valid output | Hallucination rate |
|---|---|---|---|---|---|
| **Report test (Tata Motors)** | Base, schema-constrained | 0.725 (0.645–0.792) | 0.667 | 1.000 | 0.094 |
| | v1 | 0.761 (0.683–0.824) | 0.333 | 1.000 | 0.009 |
| | **v3** | **0.978 (0.938–0.993)** | **1.000** | **1.000** | **0.000** |
| Report development (M&M, Maruti) | Base, schema-constrained | 0.855 (0.801–0.897) | 0.708 | 1.000 | 0.011 |
| | v1 | 0.642 (0.575–0.705) | 0.000 | 1.000 | 0.000 |
| | v3 | 0.986 (0.958–0.995) | 1.000 | 1.000 | 0.000 |
| NSE test (ITC, NTPC, Titan) | Base, schema-constrained | 0.931 (0.912–0.946) | 0.000 | 1.000 | 0.000 |
| | v1 | 1.000 (0.996–1.000) | 1.000 | 1.000 | 0.000 |
| | v3 | 1.000 (0.996–1.000) | 1.000 | 1.000 | 0.000 |
| NSE test, report layout | Base, schema-constrained | 0.668 (0.637–0.698) | 0.333 | 0.750 | 0.016 |
| | v1 | 0.797 (0.770–0.822) | 0.700 | 1.000 | 0.008 |
| | v3 | 1.000 (0.996–1.000) | 1.000 | 1.000 | 0.000 |

Intervals are Wilson 95% intervals over figures. Figures within a statement are not independent,
so the true uncertainty is somewhat wider than shown.

**Paired tests.** Exact McNemar tests on the same figures, giving the number of figures only the
first model gets right and the number only the second gets right:

| Test set | Base vs v3 | v1 vs v3 | Base vs v1 |
|---|---|---|---|
| Report test (Tata Motors) | 0 vs 35, p = 6e-11 | 0 vs 30, p = 2e-9 | 13 vs 18, p = 0.47 |
| Report development | 0 vs 27, p = 1e-8 | 0 vs 71, p = 8e-22 | 56 vs 12, p = 6e-8 |
| NSE test | 0 vs 61, p = 9e-19 | 0 vs 0, p = 1.0 | 0 vs 61, p = 9e-19 |
| NSE test, report layout | 0 vs 301, p = 5e-91 | 0 vs 184, p = 8e-56 | 109 vs 226, p = 2e-10 |

On every set, there is no figure that v3 gets wrong and another model gets right. On the report
test, v1 is not significantly better than the base model: fine-tuning on NSE tables alone did not
transfer to annual-report pages.

### 1.5 From v1 to v3: what the errors showed

v1 reached 100% on held-out companies' NSE tables, but scored below the untuned base model on
annual-report pages (0.642 against 0.855 on the development set). Every development-set error was
sorted by cause:

| Error, development set (207 figures) | Base, schema-constrained | v1 | v3 |
|---|---|---|---|
| Figure not returned | 0 | 51 | 0 |
| Another figure from the page (wrong row or column, or a note number) | 20 | 23 | 3 |
| Sign flipped | 9 | 0 | 0 |
| Figure not printed on the page | 1 | 0 | 0 |
| **Total errors** | **30** | **74** | **3** |

Reading the 74 v1 errors against the pages gave two causes:

1. **Prior-year column not returned (51 figures).** Annual-report statements print the previous
   year beside the current one; NSE quarterly tables print several quarters under date headings.
   v1 had learnt the NSE header format and returned only the current-year column on report pages.
2. **Note and page-reference numbers read as figures.** Report statements place a note column
   ("24", "23.1") and sometimes page references ("350", "431-432") between the line item and the
   figures. NSE tables have neither, so v1 had never seen a number in that position that was not
   the answer.

The base model's errors were different: it read the sign of bracketed figures inconsistently and
picked neighbouring rows, but it had the column structure right because it had not been trained
on NSE headers.

The v3 training data addresses both v1 causes while keeping every label printed in its input:

| Layout | How it is built | Share of training tables |
|---|---|---|
| NSE table, as published | Each filing | 24% |
| Annual-report layout | Each filing re-rendered: date rows and serial numbers removed, period headings ("Year ended 31st March, 2026", or only "2026"), a note-reference column, page references, leader dots, report unit line, statement title | 48% |
| Two years side by side | Two filings of the same company for the same period one year apart, rows matched on their line-item label, units reconciled, "-" for a prior-year line not reported | 29% |

Validation uses Wipro tables, rendered the same way; the checkpoint with the lowest validation
loss is kept. The test sets were not used to choose anything.

**Why the development set is not the headline.** The training layouts were designed by reading
v1's errors on the development pages, so the development score is optimistic by construction.
The Tata Motors report test was built after the v3 training data was fixed and was run exactly
once for each model. It is the number to quote.

### 1.6 Remaining errors

v3 makes three errors on each report set, and all six are a neighbouring number on the same page.
On the Tata Motors test they share one pattern: a total printed below its components.

| Statement | Line | Expected | v3 returned | What v3 read |
|---|---|---|---|---|
| Tata Motors FY2025, standalone P&L | Revenue from operations | 69,419 | 68,869 | "(a) Revenue", the first component of the total |
| TMCV FY2026, standalone P&L | Revenue from operations | 77,399 | 76,946 | "(a) Revenue", the first component of the total |
| TMPV FY2026, consolidated P&L | Tax expense | (246) | 3,621 | "(a) Current tax", the first component of the total |

In all three the statement prints the components first and the total after them ("(a) Revenue,
(b) Other operating revenue, Total revenue from operations").

On the development set the three errors are two Maruti revenue rows, where two reference numbers
stand between the label and the figures:

```
I  Revenue from operations  21  475  1,833,160  1,529,130
```

v3 reads the second reference ("475"; "350" in the FY2025 report) as the current-year figure and,
in one of the two, shifts the true current-year figure into the prior-year column. The training
layouts include one note column and page references, but not two reference numbers in a row.

v3 is the released model. Both patterns are known limitations of it; training tables with
components listed above their total, and with more than one reference number before the figures,
are the obvious additions for any later version. The validation rules (Section 3)
catch errors of the second kind on these pages, since a revenue of 475 against a profit of
191,185 fails the profit-within-revenue check (Section 5).

The base model's errors on the same pages are more varied, and more dangerous: 13 of its 138
figures (9.4%) are not printed anywhere on the page, so its errors cannot all be caught by
checking returned figures against the source text.

### 1.7 Training

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen3.5-2B`, 16-bit weights (4-bit QLoRA is not recommended for this model family) |
| Adapter | LoRA rank 16, alpha 32, dropout 0, on q, k, v, o, gate, up and down projections |
| Optimiser | AdamW 8-bit, learning rate 2e-4, cosine schedule, 5% warm-up, weight decay 0.01 |
| Batch | 1 table × 8 gradient-accumulation steps; 406 optimizer steps over 2 epochs |
| Sequence length | 3,840 tokens; loss on the model's reply only |
| Checkpoint selection | Lowest validation loss, evaluated every 50 steps |
| Hardware and time | One Tesla T4 (Colab), float32 compute; 94 minutes |

![Training and validation loss](../results/extraction/training_v3.png)

Validation loss fell from 1.1e-3 (step 50) to 1.7e-5 (step 400), with one rise to 3.0e-3 at
step 150 while the learning rate was near its peak. It was flat over the second epoch: 2.2e-5 at
step 250 and 1.7e-5 at step 400. The selected checkpoint is from step 400.

### 1.8 Limitations

* **Small report test.** 138 figures from 18 statements of one corporate group. The interval
  (93.8–99.3%) rules out the base model's level but not a true accuracy of, say, 95%.
* **One prior-year label.** XBRL filings carry prior-year figures for only some statements, so
  most prior-year cells on report pages are unlabelled. Column accuracy shows the model returns
  the prior-year column, but most prior-year figures themselves are not scored.
* **Text input only.** The model reads text extracted from the PDF. Scanned reports, or pages
  whose layout the text extraction breaks, are outside what was tested.
* **Single training run.** v3 was trained once with one seed; run-to-run variance of the
  fine-tune is not measured.
* **Lines that are not printed.** The test sets score only figures printed on the page. When a
  line is missing from a statement (most Indian balance sheets have no "Total liabilities"), the
  model returns a neighbouring subtotal instead of null. Validation catches this in every case seen
  so far (Section 3), but the rate is not measured.

---

## 2. Page classification

Each page of a report is labelled balance sheet, profit and loss, cash flow, notes or other, so
that only statement pages are sent to the extractor. Models are trained on the FY2024 and FY2025
reports and tested on the four FY2026 reports (2,113 pages). Results are the mean ± standard
deviation over three seeds.

| Model | Parameters | Macro-F1 | Macro-F1, first six lines of each page removed |
|---|---|---|---|
| Logistic regression, TF-IDF | — | 0.918 | 0.891 |
| MLP, TF-IDF, trained from scratch | 1.0M | 0.967 ± 0.007 | 0.912 |
| MLP, no class weights | 1.0M | 0.982 ± 0.015 | 0.981 |
| MLP, wider (512, 128) | 4.2M | 0.985 ± 0.009 | 0.966 |
| **DistilBERT, fine-tuned** | 67M | **0.995 ± 0.003** | 0.644 |
| DistilBERT, without rare-class oversampling | 67M | 0.684 ± 0.181 | 0.390 |

* DistilBERT is the most accurate but not significantly better than the 1M-parameter MLP: on the
  same test pages they disagree on 23 of 2,113 pages, 11 to the MLP and 12 to DistilBERT (exact
  McNemar p = 1.0).
* DistilBERT relies on page headings. With the first six lines of each page removed, its macro-F1
  falls to 0.64 while the MLP without class weights keeps 0.98.
* Statement pages are rare: 10 to 20 training pages per statement type among about 2,000 pages.
  Without oversampling those classes during fine-tuning, DistilBERT labels every statement page
  as a cash flow statement in some seeds (F1 0 on balance sheet and profit and loss).

The pipeline uses DistilBERT with temperature-scaled probabilities. On the full Maruti FY2026
report it agrees with the hand-checked labels on all 512 pages (102 seconds on CPU, 8 seconds on
the local GPU).

Details, per-class scores and calibration: [results/page_classification/summary.md](../results/page_classification/summary.md).

## 3. Validation rules

Extracted statements are checked by rules from accounting identities and plausibility: total
assets equal equity plus liabilities, total income equals revenue plus other income (allowing up
to 3% more for a further income line, see below), components do not exceed their totals,
balance-sheet items are not negative, profit before tax does not exceed revenue, year-to-date
figures are not below the quarter's, and no figure changes implausibly between the periods of one
statement. Figures named in a failed check are stored as flagged and left out of analysis.

The rules were tested on 394 statements from the training, validation and NSE test filings, with
correct XBRL figures. One error of each kind was injected into each statement in turn.

| Measure | Result |
|---|---|
| False alarms on the correct statements | 0 of 394 |
| Unit slip (figure scaled by 10x or more) | 79% detected |
| Extra digit | 71% |
| Sign flip | 67% |
| Figure from the wrong row | 50% |
| Dropped digit | 47% |
| Two adjacent digits transposed | 20% |
| **All injected errors** | **56%** |

Detection is higher on balance sheets (96% of unit slips and every sign flip), where the balance
identity ties most figures together, than on profit and loss statements (69% and 48%). Errors in
figures that no identity constrains cannot be detected by rules, so the rules complement the
model's accuracy rather than replace it.

**Two changes after running the full reports.** Running the ten annual reports through the
pipeline showed two cases where the first version of the rules held back correct figures:

* Mahindra & Mahindra prints a further income line ("Income from investments related to
  subsidiaries, associates and joint ventures") between revenue and other income, so its total
  income exceeds revenue plus other income by up to 2.4%. The rule flagged correct revenue, other
  income and total income on every M&M profit and loss statement. Total income may now exceed the
  sum by up to 3%, but never fall short of it.
* Most Indian balance sheets print no "Total liabilities" line. The model then returns a
  neighbouring total in its place: the "Total equity and liabilities" figure, or the non-current
  liabilities subtotal. The balance identity caught both but flagged total assets and equity with
  them. Now, when total liabilities equals total assets, or when total liabilities plus current
  liabilities make up assets less equity, only total liabilities is flagged, and the component
  checks against total liabilities are skipped.

On the same 394 statements, the first version of the rules detected 57.3% of injected errors and
the current version 55.7%; the loss is in dropped digits and sign flips in other income that now
fall inside the 3% allowance. Neither version raises a false alarm on the test filings.

## 4. Retrieval

Retrieval finds the pages that answer a question about a report, for the chat interface. It was
tested on 82 questions over eight reports, with answer pages checked by hand.

| Method | Recall@5 | Recall@10 | MRR | nDCG@10 | MRR, narrative questions | Recall@10, statement questions |
|---|---|---|---|---|---|---|
| **BM25** | 0.488 | 0.585 | **0.384** | 0.405 | 0.699 | 0.333 |
| Dense, bge-small-en-v1.5 | 0.280 | 0.366 | 0.203 | 0.170 | 0.274 | 0.292 |
| Hybrid, reciprocal rank fusion | 0.439 | 0.512 | 0.328 | 0.283 | 0.567 | 0.354 |

* The general-purpose embedding model is weak on these reports, and fusing it with BM25 does not
  help (paired permutation test on MRR, hybrid vs BM25: p = 0.10).
* Questions whose answer is a statement figure are retrieved poorly by every method (Recall@10 at
  most 0.35): the same figures appear on highlights pages, ten-year summaries and notes. Such
  questions are answered from the extracted, validated figures instead of from retrieved text.
* Fine-tuning the embedder on report text is the next step; these are the base-model numbers.

## 5. End-to-end pipeline

`scripts/process_report.py` runs a report through every stage: parse, classify pages, group
consecutive statement pages, extract with the fine-tuned model, validate, store in SQLite. The
same pipeline runs behind the API (`uvicorn finsight.api.app:app`) as a background job with
per-stage progress, and the web page served by the API lists every stored figure with a link to
the page it was read from.

A run on the full Maruti FY2026 annual report (512 pages), on a laptop with a 4 GB GPU:

| Stage | Result | Time |
|---|---|---|
| Parse | 512 pages | 5 s |
| Classify | Six statement blocks found: standalone and consolidated balance sheet (PDF pages 360, 442), profit and loss (361, 443), cash flow (363–364, 445–446) | 8 s |
| Extract | 6 statements, 42 current-year figures | 35 s |
| Validate | 4 issues on the consolidated profit and loss; 4 figures flagged | <1 s |
| **Total** | | **55 s** |

The four flagged figures are the revenue error described in Section 1.6: revenue read as 475,
which fails the total-income and profit-within-revenue checks and a year-on-year change check.
The flagged figures are stored but left out of analysis, so the wrong revenue does not reach the
ratios or the report. All other 38 current-year figures passed every check.

**All ten reports.** Every report was run the same way (`python scripts/process_report.py --all`).
Each took 63–111 s, and in each the classifier found all six primary statements (standalone and
consolidated balance sheet, profit and loss, cash flow).

| | Figures stored | Held back by validation |
|---|---|---|
| Mahindra & Mahindra, FY2024–FY2026 | 276 | 16 |
| Maruti Suzuki, FY2024–FY2026 | 266 | 16 |
| Tata Motors, FY2024–FY2025 | 184 | 8 |
| Tata Motors Passenger Vehicles and Commercial Vehicles, FY2026 | 184 | 8 |
| **Total** | **910** | **48** |

28 of the 48 are total liabilities read from another total (Section 3). 16 come from the two
Maruti revenue errors in Section 1.6. The last 4 are M&M's FY2024 standalone balance sheet, where
total assets and equity fail the balance identity together with total liabilities.

## 6. Company report

`scripts/make_report.py` (and the "Download PDF report" button in the web page, through
`GET /api/report`) turns the stored figures for one company into a PDF of about 13 pages, with
17 charts and 17 tables:

| Section | Contents |
|---|---|
| Front page | Summary paragraph, six headline figures, a scorecard of 15 measures against the previous year and the other companies |
| 1. Growth | Revenue and net profit by year; year-on-year growth and compound growth of nine lines; every figure's change on the previous year |
| 2. Profitability and cost structure | Bridge from revenue to net profit; costs as a share of expenses and of revenue; EBITDA, EBIT, PBT and net margins; effective tax rate, dependence on other income, operating leverage |
| 3. Returns and DuPont | ROE, ROCE, ROA; three- and five-step DuPont; how much of each year's change in ROE came from margin, asset turnover and leverage |
| 4. Balance sheet and working capital | Composition of assets and of funding; common-size balance sheet; receivable and inventory days, net working capital, turnover |
| 5. Liquidity and solvency | Current, quick and cash ratios; borrowings, cash and net debt; debt to equity, net debt to EBITDA, interest coverage |
| 6. Cash flow and earnings quality | Profit against operating cash, capital expenditure and free cash flow; cash conversion, capex against depreciation, accruals ratio |
| 7. Scores | Piotroski F-score test by test |
| 8. Parent and group | Standalone against consolidated figures: the parent's share of group revenue, profit and assets |
| 9. Peers | Rank among the five companies on 17 measures, each company in its latest year with revenue |
| 10. Red flags and watch list | Rule-based conditions, by year |
| Appendices | Every figure with the printed page it was read from; figures held back by validation; definitions; method |

Every measure, chart and commentary sentence is computed in Python from the validated figures.
Where the latest year's revenue was held back by validation (Maruti FY2026), the scorecard and the
peer comparison use the latest year with revenue and say so. Tax printed in brackets under profit
before tax (M&M) is read as an expense unless it is a real credit, which is told apart by whether
profit before tax less the tax or plus it comes closer to net profit. Altman Z'' is not computed,
as it needs retained earnings, which is not among the 23 extracted line items.

The summary on the front page is the only text written by a model: the base Qwen3.5-2B, from a
list of the figures. It is checked sentence by sentence, and a sentence is removed if it:

* contains a number that is not in the list;
* describes a change in the wrong direction ("expanded from 20.2% to 19.5%"), or as good when it
  is bad ("debt to equity improved" for a rise), in the clause that mentions the figure;
* calls its figures better (or worse) when every figure it mentions moved the other way;
* calls a figure that moved by more than 5% stable, or one that moved by more than 15% slight;
* presents the previous year's value as a threshold.

If fewer than three sentences remain, a summary built from the figures alone is used instead.

On the five companies, the first version of the check (numbers, and the direction of revenue
and profit growth only) passed every sentence. Reading the summaries found three that described a
ratio's change in the wrong direction, one that called the previous year's interest coverage a
threshold, one that called two worsening ratios "slight improvements or stability", and one that
called a halving of debt to equity "improved slightly". The current check removes 0–3 sentences per
summary, and none of the remaining sentences states a change in the wrong direction. Some wording
is still loose ("the Piotroski F-score remained solid at 5", up from 4). A report takes about 4 s
to build, or about 12 s with the model summary.

## 7. Reproducing these numbers

```bash
# extraction data and evaluation sets
python scripts/build_extraction_data.py
python scripts/build_extraction_gold.py --set dev
python scripts/build_extraction_gold.py --set test

# fine-tune on a GPU (notebooks/finetune_extractor_colab.ipynb), then locally:
python training/merge_lora.py --adapter <lora dir> --out checkpoints/extractor_merged
python training/patch_gguf.py --base-gguf <Ollama qwen3.5:2b blob> --merged checkpoints/extractor_merged \
    --adapter <lora dir> --out checkpoints/extractor_gguf/finsight-extractor-q8_0.gguf
ollama create finsight-extractor -f checkpoints/extractor_gguf/Modelfile

# evaluation
python scripts/evaluate_extraction.py --model finsight-extractor --set report_test
python scripts/evaluate_extraction.py --model qwen3.5:2b --schema --set report_test
python scripts/compare_extraction.py      # paired tests and error breakdown
python scripts/plot_extraction.py         # figures

python scripts/train_page_classifiers.py
python scripts/evaluate_validation.py
python scripts/evaluate_retrieval.py

# all ten reports, then one PDF report per company
python scripts/process_report.py --all
python scripts/make_report.py --all
```
