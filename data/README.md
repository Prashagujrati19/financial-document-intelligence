# Data

Datasets are not stored in this repository. This page lists every source, where it is placed
locally, and its licence. Check each licence before reuse; some datasets are restricted to
non-commercial or evaluation-only use.

```
data/
├── raw/
│   ├── annual_reports/   company annual reports (PDF)
│   └── nse/              NSE quarterly results: XBRL + HTML statement per filing, one folder per company
│       └── manifest.csv  one row per filing (period, statement type, files, status)
├── external/             public datasets
├── labels/               versioned in this repository
│   ├── page_labels.csv              page type of every printed page of the ten reports
│   ├── extraction_gold.jsonl        audited figures for 24 statements, with their pages
│   └── retrieval_questions.jsonl    82 questions with the pages that answer them
├── gold/                 hand-labelled evaluation set
└── processed/            parsed pages, tables and training files (generated)
```

## Labels

`labels/page_labels.csv` gives one of `balance_sheet`, `profit_loss`, `cash_flow`, `notes` or
`other` for each of the 5,184 printed pages of the ten reports. It is produced by
[`scripts/label_pages.py`](../scripts/label_pages.py) from the parsed pages and was checked by
hand: every statement page, and random samples of notes and other pages.

| Label | Pages |
|---|---|
| balance_sheet | 20 |
| profit_loss | 22 |
| cash_flow | 40 |
| notes | 1,523 |
| other | 3,578 |

The statement of changes in equity, auditor's reports, Form AOC-1 and AGM notices are `other`.

`labels/extraction_gold.jsonl` holds the extraction test set built by
[`scripts/build_extraction_gold.py`](../scripts/build_extraction_gold.py): the statement pages of the
Mahindra & Mahindra and Maruti Suzuki FY2025 and FY2026 reports, labelled with the audited figures
those companies filed in XBRL. A figure is included only if it appears verbatim on the page at the
report's printed unit (216 values). Only page references and figures are stored.

`labels/retrieval_questions.jsonl`, from
[`scripts/build_retrieval_questions.py`](../scripts/build_retrieval_questions.py), has 82 questions
over eight reports: 34 on narrative disclosures (dividend, employees, CSR obligation, contingent
liabilities, credit rating), whose answer pages were found by text search and checked by hand, and 48
on the financial statements, answered by the labelled statement pages.

## Training data

| Dataset | Content | Local path | Source | Licence |
|---|---|---|---|---|
| NSE Integrated Filing (Financials) | Quarterly results of 19 listed companies, Mar 2025 – Sep 2026, standalone and consolidated: 276 filings, each an HTML statement paired with its XBRL (about 940k facts, 365 MB) | `raw/nse/` | [NSE – Integrated Filing (Financials)](https://www.nseindia.com/companies-listing/corporate-integrated-filing?integratedType=integratedfilingfinancials) | Public regulatory filings |
| FiNER-139 | 1.1M sentences annotated with 139 XBRL entity types | `external/finer139/` | [huggingface.co/datasets/nlpaueb/finer-139](https://huggingface.co/datasets/nlpaueb/finer-139) | CC BY-SA 4.0 |
| TAT-QA | 16.5k questions over hybrid table and text contexts from financial reports | `external/tatqa/` | [github.com/NExTplusplus/TAT-QA](https://github.com/NExTplusplus/TAT-QA) | CC BY 4.0 |
| FinQA | 8.3k numerical reasoning questions over earnings reports | `external/finqa/` | [github.com/czyssrs/FinQA](https://github.com/czyssrs/FinQA) | MIT |

### NSE filings

Each NSE filing provides two files, which together form one training example:

| File | Role |
|---|---|
| `<period>_<statement>_<id>.html` | Human-readable results statement — model input |
| `<period>_<statement>_<id>.xml` | XBRL facts for the same statement — exact labels |

They are fetched from NSE's public filing API with
[`scripts/download_nse_filings.py`](../scripts/download_nse_filings.py), which also writes
[`raw/nse/manifest.csv`](raw/nse/manifest.csv). Re-running the script skips files already present.

NSE lists 278 filings for this set. Two revised L&T filings for March 2025 return
404 from the NSE archive and are marked as errors in the manifest; the original
L&T filings for that quarter are present.

```bash
python scripts/download_nse_filings.py                    # default 19 companies
python scripts/download_nse_filings.py --symbols TCS INFY # a subset
```

## Evaluation data

These datasets are used for evaluation only and are never part of training.

| Dataset | Content | Local path | Source | Licence |
|---|---|---|---|---|
| IndFin-Bench | 100 curated questions on Indian company filings, FY23–FY26 | `external/indfin_bench/` | [huggingface.co/datasets/cofacto/IndFin-Bench](https://huggingface.co/datasets/cofacto/IndFin-Bench) | CC BY-NC 4.0 (evaluation only) |
| FinanceBench (open subset) | 150 questions over US filings with evidence pages | `external/financebench/` | [github.com/patronus-ai/financebench](https://github.com/patronus-ai/financebench) | CC BY-NC 4.0 |
| Fin-RATE | Cross-company and cross-year questions over SEC filings | `external/fin_rate/` | [huggingface.co/datasets/GGLabYale/Fin-RATE](https://huggingface.co/datasets/GGLabYale/Fin-RATE) | MIT |
| Gold set | Hand-labelled statement figures and questions with answer pages, cross-checked against XBRL | `gold/` | Created for this project | — |

## Annual reports

| Company | Year | File | Source |
|---|---|---|---|
| Mahindra & Mahindra | FY2024 | `MM_FY2024.pdf` | [mahindra.com](https://www.mahindra.com/sites/default/files/2024-06/MM-Annual-Report-2023-24.pdf) |
| Mahindra & Mahindra | FY2025 | `MM_FY2025.pdf` | [mahindra.com](https://www.mahindra.com/sites/default/files/2025-06/MMAnnualReportFY2025.pdf) |
| Mahindra & Mahindra | FY2026 | `MM_FY2026.pdf` | [mahindra.com](https://www.mahindra.com/sites/default/files/annual-report-FY26/MM-Annual-Report-2025-26.pdf) |
| Maruti Suzuki | FY2024 | `MSIL_FY2024.pdf` | [marutisuzuki.com](https://www.marutisuzuki.com/content/dam/arena-eds/corporate/pdf/company-reports/2023-2024/MSIL_IR_2023-24_HR.pdf) |
| Maruti Suzuki | FY2025 | `MSIL_FY2025.pdf` | [marutisuzuki.com](https://www.marutisuzuki.com/content/dam/arena-eds/corporate/pdf/company-reports/2024-2025/MSIL_IR_2024_25_HR.pdf) |
| Maruti Suzuki | FY2026 | `MSIL_FY2026.pdf` | [marutisuzuki.com](https://www.marutisuzuki.com/content/dam/arena-eds/corporate/pdf/company-reports/2025-2026/MSIL_IR_2025-26_HR_updated.pdf) |
| Tata Motors | FY2024 | `TML_FY2024.pdf` | [tatamotors.com](https://www.tatamotors.com/wp-content/uploads/2024/05/tata-motor-IAR-2023-24.pdf) |
| Tata Motors | FY2025 | `TML_FY2025.pdf` | [tatamotors.com](https://www.tatamotors.com/wp-content/uploads/2024/05/tata-motor-IAR-2024-25.pdf) |
| Tata Motors Passenger Vehicles | FY2026 | `TMPV_FY2026_demerger_ref.pdf` | [NSE archives](https://nsearchives.nseindia.com/annual_reports/AR_29395_TMPV_2025_2026_A_21445169_15062026215933.pdf) |
| Tata Motors (commercial vehicles) | FY2026 | `TMCV_FY2026_demerger_ref.pdf` | [cv.tatamotors.com](https://cv.tatamotors.com/assets/cv/files/AnnualReportFY26.pdf) |

Annual reports are files under `raw/annual_reports/<company>/`. Tata Motors demerged in 2025; the two
FY2026 reports are used only to describe the demerger.

## Market data

Share prices for valuation are fetched at runtime with [yfinance](https://github.com/ranaroussi/yfinance)
using NSE tickers (for example `M&M.NS`, `MARUTI.NS`).
