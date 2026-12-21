---
title: FinSight
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Annual reports to verified, source-linked figures
---

# FinSight

FinSight reads annual-report PDFs, finds the financial statements, extracts their figures with a
fine-tuned Qwen3.5-2B, checks them against accounting identities, and shows the analysis, peer
valuation, a PDF report and answers to questions with page citations. Every figure opens the page
it was read from, and every number in an answer is checked against its sources.

The demo holds ten processed reports: Mahindra & Mahindra, Maruti Suzuki and Tata Motors, FY2024
to FY2026.

**This Space runs on free CPU hardware.**

| Action | Speed here |
|---|---|
| Browsing figures, charts, comparisons, documents | Immediate |
| PDF report, template summary | A few seconds |
| PDF report, model-written summary | A couple of minutes |
| A question | The first takes one to two minutes; later ones about a minute |
| Processing a new annual report | Slow: the extractor reads each statement page on the CPU |

Uploaded reports are lost when the Space restarts. With an NVIDIA GPU, the same app processes a
500-page report in about a minute: see the setup guide to run it with Docker or Python.

- Code, results and setup guide: https://github.com/Prashagujrati19/financial-document-intelligence
- Models: https://huggingface.co/PrashaGujrati/finsight-models
