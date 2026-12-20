# Extraction beyond Indian reports: v3 and v4 compared

v3 was trained only on Indian statements. On a Tesla 10-K it reported every figure in rupees,
put research and development under both employee cost and depreciation, and filled lines Tesla
does not print with the figures of other lines. v4 is v3 trained further on statements from
European annual reports, with a prompt that works in any currency. This document compares the
two on reports neither was trained on.

## Summary

| Test set | v3 exact match | v4 exact match | v3 precision | v4 precision |
|---|---|---|---|---|
| 216 statements from countries not in training (AT, BE, NO, PL, PT) and 15 from held-out European companies | 0.589 | **0.747** | 0.666 | **0.922** |
| Same 231 statements, free-form output (v4 only) | | **0.843** | | **0.926** |
| The 15 held-out European statements alone | 0.494 | **0.911** | 0.524 | **0.965** |
| Tesla 10-K 2025, full pipeline (21 printed lines) | 15 of 21 | 15 of 21 | 0.75 | **1.00** |
| Tata Motors report pages, locked Indian test | 0.978 | 0.978 | 0.978 | 0.978 |
| M&M and Maruti report pages, Indian development set | 0.986 | **1.000** | 0.986 | **1.000** |
| ITC, NTPC, Titan NSE tables, original and report layout | 1.000 | 1.000 | 1.000 | 1.000 |

Exact match is the share of labelled figures returned exactly; precision is the share of returned
figures that are right. On the first row both models are schema-constrained, the setting both
were first run with; every other row uses free-form JSON, which is what the pipeline uses. v3 was
not rerun free-form on the 231 statements; on the 15 European statements its free-form and
schema-constrained results are the same (0.494 exact).

![v3 and v4 on international and Indian test sets](../results/extraction/international.png)

* **Units.** v4 names the currency and scale correctly on 94.4% of the unseen-country statements,
  on all 15 held-out European statements and on Tesla. v3 gets none right on the unseen-country
  set and 3 of 15 on the European statements; it was only ever shown rupees.
* **Periods.** v4 returns the right period columns on 86.1% of unseen-country statements,
  against 65.4% for v3.
* **Wrong figures.** When v4 reports a figure it is right 92% of the time on unseen countries,
  against 67% for v3. On Tesla v4 reports no figure under a line the statement does not print; v3
  reports five (total income, cost of materials, employee cost, depreciation, total expenses).
* **Indian reports.** No loss: v4 matches or beats v3 on all four Indian test sets.

By country (231 statements; the 15 from DK, ES, GB and IT are the held-out European companies):

| Country | Statements | v3 exact (schema) | v4 exact (schema) | v4 exact (free-form) | v4 precision (free-form) |
|---|---|---|---|---|---|
| Austria | 38 | 0.682 | 0.739 | **0.888** | 0.946 |
| Belgium | 52 | 0.433 | 0.746 | **0.817** | 0.922 |
| Norway | 29 | 0.705 | 0.786 | **0.891** | 0.929 |
| Poland | 51 | 0.677 | 0.734 | **0.803** | 0.888 |
| Portugal | 46 | 0.535 | 0.726 | **0.818** | 0.933 |
| DK, ES, GB, IT | 15 | 0.494 | 0.800 | **0.911** | 0.965 |

## Training data from inline XBRL

European listed companies file their annual reports as ESEF documents: the report itself in
XHTML, with every figure of the financial statements tagged by concept, period, currency and
scale (US 10-K filings use the same format). The statement tables become model inputs as printed
and the tags become labels (`finsight/extraction/ixbrl.py`).

* A metric is labelled only when the statement holds a tag for it, so a line the statement does
  not print stays unlabelled and the model learns to leave it out.
* Labels are figures as printed: in the table's scale, bracketed figures negative.
* About 40% of the reports are PDFs converted to XHTML, with no tables: every printed line is an
  absolutely positioned element. Their rows are rebuilt from the positions, which gives page text
  close to what the PDF parser produces for a real annual report, two-column layouts included.
* Figures in European formats (`1 234 567`, `1.234.567`, `1.234,5`) are read from the tag's
  format, so labels follow the printed number.

`scripts/download_esef_filings.py` fetched one recent report per company from filings.xbrl.org,
15 companies per country, with banks, insurers, funds and property trusts left out (their
statements have a different shape).

| Split | Statements | Companies | Countries |
|---|---|---|---|
| Train (international) | 322 | 103 | DK, ES, FI, FR, GB, IT, NL, SE |
| Train (Indian, 35% of the v3 training tables) | 576 | | IN |
| Validation (international) | 33 | 10 | |
| Held-out European companies | 15 | 5 | DK, ES, GB, IT |
| Unseen countries | 216 | 67 | AT, BE, NO, PL, PT |

Companies are assigned to a split by a hash of their LEI, so no company appears in two splits.
The training set was frozen before the reports from Austria, Belgium, Norway, Poland and Portugal
were downloaded; none of those countries is in training or validation.

US 10-K filings are not in the training data: EDGAR requires a contact address on every request,
and the downloader (`scripts/download_sec_filings.py`) is ready but was not run.

## Training

| Setting | Value |
|---|---|
| Start | v3 adapter (LoRA rank 16, alpha 32) |
| Data | 898 statements: all 322 international, 576 Indian kept so the Indian layouts are not forgotten |
| Optimiser | AdamW 8-bit, learning rate 1e-4, cosine schedule, 5% warm-up |
| Steps | 339 (3 epochs, batch 1 × 8 accumulation) |
| Checkpoint selection | Lowest validation loss on 120 validation statements, every 50 steps |
| Hardware and time | One Tesla T4 on Kaggle, 84 minutes |

Validation loss: 0.0080 (step 50), 0.0062 (100), 0.0054 (150), 0.0056 (200), 0.0054 (250),
**0.0051 (300)**, 0.0051 (339). The step-300 checkpoint is v4. The run is reproduced by
`notebooks/finetune_extractor_kaggle.ipynb`.

## Prompt versions

v4 uses a second prompt version (`finsight/extraction/prompt.py`): the unit is asked for as a
currency code and scale (`USD million`, `EUR thousand`, `INR crore`), cost of revenue, gross
profit and operating income are added to the income statement metrics, and the model is told to
report a metric only if the statement prints a line for it. v1 and v3 keep the prompt they were
trained with, so their results are unchanged.

## Pipeline changes found on the Tesla report

* **Statement titles.** The page classifier took a lease note for a cash flow statement and missed
  the statement of operations. A printed statement title now overrides the classifier, and a
  notes heading keeps a page out (`finsight/extraction/blocks.py`). On the 1,130 hand-labelled
  pages of the Indian reports every label the rule sets is correct.
* **Checks for US and IFRS balance sheets.** Total assets may exceed equity plus liabilities by up
  to 3% (mezzanine equity such as Tesla's redeemable noncontrolling interests); liabilities
  printed in brackets are made positive; and a figure reported under two different lines is
  flagged. On the stored Indian results the last rule flags Maruti's FY2024 borrowings, where the
  model copied the short-term figure into long-term borrowings (both figures are held back, as the
  rule cannot tell which one is right).
* **Currency.** Stored figures carry an amount and a currency code; existing databases are
  migrated in place.

## Scoring note

The hallucination check (a returned figure that is not printed anywhere in the input) read only
comma-grouped numbers, so a figure printed as `2 249 971` and returned correctly as 2249971 was
counted as a hallucination. It now reads European grouping too, and all saved outputs were
rescored with the same rule. Under the corrected check neither model makes up numbers on the
held-out European statements; on the unseen-country set 8.2% of v3's figures and 6.6% of v4's
are not printed in the input.

## Limitations

* **Missing lines on Tesla.** v4 leaves out six of Tesla's 21 lines: cost of revenue, gross
  profit, operating income, interest expense and both debt lines. Given the same page with single
  spaces between columns it returns the first three correctly; with the pipeline's column
  separator it does not. The Indian training tables never contain these three lines, and no US
  statements were in training.
* **Schema-constrained output.** With a JSON schema the order of metrics is fixed, and v4, which
  learned a different order, drops metrics it would otherwise return (0.747 against 0.843 exact on
  the 231 statements, 0.800 against 0.911 on the held-out European ones). The pipeline uses
  free-form JSON.
* **Small held-out European set.** 15 statements from five companies; the unseen-country set
  (216 statements, 67 companies) carries the main result.
* **Labels come from the filers' tags.** A line tagged with a company-specific concept instead of
  the IFRS one is not labelled, so a correct figure for it is scored as an extra figure.

## Reproducing

```bash
python scripts/download_esef_filings.py --per-country 15 --max-mb 40
python scripts/build_extraction_data.py --international    # data/processed/extraction_v4
python scripts/build_extraction_data.py --unseen           # test_unseen.jsonl for later downloads

# notebooks/finetune_extractor_kaggle.ipynb on a T4, then locally:
python training/merge_lora.py --adapter checkpoints/extractor_lora_r16_v4/lora --out checkpoints/extractor_merged_r16_v4
python training/patch_gguf.py --base-gguf <Ollama qwen3.5:2b blob> --merged checkpoints/extractor_merged_r16_v4 \
    --out checkpoints/extractor_gguf_v4/finsight-extractor-q8_0.gguf
ollama create finsight-extractor-v4 -f checkpoints/extractor_gguf_v4/Modelfile

python scripts/evaluate_extraction.py --model finsight-extractor-v4 --set intl_test
python scripts/evaluate_extraction.py --model finsight-extractor-v4 --set intl_unseen   # and with --schema
python scripts/process_report.py --pdf <Tesla 10-K PDF> --doc-id TSLA_FY2025 --company Tesla \
    --fiscal-year 2025 --model finsight-extractor-v4
python scripts/plot_extraction.py
```

Raw outputs: `results/extraction/finsight-extractor-v{3,4}_*intl*.json`,
`results/extraction/tesla_fy2025.json` and `results/extraction/training_v4.json`.
