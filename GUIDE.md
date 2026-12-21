# FinSight setup guide

FinSight reads annual-report PDFs, finds the financial statements, extracts their figures with a
fine-tuned Qwen3.5-2B, checks them against accounting identities, and serves a web page with the
analysis, peer valuation, a PDF report and questions answered with page citations. Everything runs
on one machine; no paid API is used.

There are three ways to run it, from least to most setup:

| | What is needed | Starts with data | Speed |
|---|---|---|---|
| [1. Hosted demo](#1-hosted-demo) | A browser | Yes, ten reports | Slow (free CPU) |
| [2. Docker](#2-docker) | Docker Desktop, 15 GB of disk | Yes, ten reports | Fast with an NVIDIA GPU, usable on CPU |
| [3. Python](#3-python-install) | Python 3.12, Ollama, 10 GB of disk | Optional | Fast with an NVIDIA GPU |

## 1. Hosted demo

https://huggingface.co/spaces/PrashaGujrati/finsight

The demo opens with ten processed reports: Mahindra & Mahindra, Maruti Suzuki and Tata Motors,
FY2024 to FY2026. It runs on Hugging Face's free CPU hardware, so:

- browsing figures, charts, comparisons and the documents is immediate;
- the first question takes one to two minutes while the search index and the model load, later
  ones about a minute;
- a PDF report with the template summary takes a few seconds; with the model-written summary,
  a couple of minutes;
- a newly uploaded report is processed, but a full annual report takes a long time without a GPU,
  and uploads are lost when the Space restarts.

For uploads, use Docker or the Python install on a machine with an NVIDIA GPU.

## 2. Docker

Requirements: [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows, macOS
or Linux) and about 15 GB of free disk. An NVIDIA GPU is optional.

```bash
git clone https://github.com/Prashagujrati19/financial-document-intelligence.git
cd financial-document-intelligence
docker compose up --build
```

Open http://localhost:8000 once the log shows `Uvicorn running on http://0.0.0.0:8000`.

The first start downloads about 5.5 GB and takes 10 to 20 minutes, depending on the connection:

| Download | Size | From |
|---|---|---|
| Page classifier, search embedder, extractor GGUF | 2.4 GB | GitHub releases |
| `qwen3.5:2b` (summaries and chat) | 2.7 GB | Ollama library |
| The ten processed reports (database, PDFs, search vectors) | 0.3 GB | The demo Space |

Later starts reuse the Docker volumes and take seconds. To start with an empty database instead
of the ten reports, delete the `FINSIGHT_DEMO` line in `docker-compose.yml`.

**With an NVIDIA GPU.** Uncomment the `deploy:` block of the `ollama` service in
`docker-compose.yml`. On Windows this needs Docker Desktop with the WSL 2 backend and a recent
NVIDIA driver. The extractor and the chat model then run on the GPU.

**Stopping and resetting.**

```bash
docker compose down          # stop; the volumes and their data are kept
docker compose down -v       # stop and delete the volumes (models and data download again)
```

## 3. Python install

Requirements: Python 3.12, [Ollama](https://ollama.com/download), git, and about 10 GB of disk.
An NVIDIA GPU with 4 GB or more is recommended; everything also runs on the CPU, more slowly.
The commands below use `uv`; plain `python -m venv` and `pip` work as well.

```bash
git clone https://github.com/Prashagujrati19/financial-document-intelligence.git
cd financial-document-intelligence

# environment
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --torch-backend=auto   # picks CUDA if present
uv pip install --python .venv/Scripts/python.exe -r requirements-app.txt      # running the app
# uv pip install --python .venv/Scripts/python.exe -r requirements.txt        # training and evaluation too

# models: the page classifier, search embedder and extractor; the extractor is registered in
# Ollama as finsight-extractor-v4. --demo also loads the ten processed reports.
ollama pull qwen3.5:2b
.venv/Scripts/python.exe scripts/fetch_models.py --demo

# the web page
.venv/Scripts/python.exe -m uvicorn finsight.api.app:app
```

Open http://127.0.0.1:8000. On Linux and macOS, use `.venv/bin/python` in place of
`.venv/Scripts/python.exe`.

`fetch_models.py` downloads from the GitHub releases by default; `--source hf` downloads the same
models from https://huggingface.co/PrashaGujrati/finsight-models. Models already present are skipped.

The sidebar of the web page lists what is ready: page classifier, extractor, chat model and
search. A red mark means that piece is missing; see [Troubleshooting](#troubleshooting).

## Using the web page

| Page | What it does |
|---|---|
| **Overview** | Drop PDFs anywhere on the page or use **Process a report**. Check the company, fiscal year and document ID guessed from the file name, then **Process**. The card shows each stage, the statement being read and a map of the report's pages. When it is done, links lead to the figures, questions and the PDF report. |
| **Companies** | Headline figures, charts, every figure by year, ratios, valuation against peers and red flags. Click any figure to open the page it was read from. |
| **Compare** | All companies at their latest year, side by side. |
| **Ask the reports** | Choose all reports, one company or one report, then ask. The answer appears as it is written, each claim followed by a numbered citation; hover a number to see the source, click it to open the page. A red number appears in no source and should be checked. |
| **PDF reports** | Choose a company and the statements (consolidated or standalone), then **Build the report**. It opens in the page, with a download button. |
| **Documents** | Every processed report: where its statements are, the extracted statements and the validation checks that failed. |

Keys 1 to 6 move between the pages; Esc closes the source panel.

**Processing time.** On a laptop GPU (4 GB) a full annual report of about 500 pages takes about a
minute. On a CPU it takes much longer: the extractor reads each statement page with a 2-billion
parameter model. The first report after a start also loads the models.

## Command line

The same steps run without the web page:

```bash
# process one report: pages, classification, extraction, checks, into data/finsight.db
.venv/Scripts/python.exe scripts/process_report.py --pdf report.pdf --doc-id MSIL_FY2026 --company "Maruti Suzuki" --fiscal-year 2026

# PDF analysis report (written to reports/); --no-model for the template summary
.venv/Scripts/python.exe scripts/make_report.py --company "Maruti Suzuki"

# refresh share prices and peer multiples (Yahoo Finance)
.venv/Scripts/python.exe scripts/value_companies.py --refresh

# evaluate the chat: answers, citations and the number check (writes results/chat/)
.venv/Scripts/python.exe scripts/eval_chat.py

# tests
.venv/Scripts/python.exe -m pytest tests
```

Training, data preparation and the other evaluations are listed in the README's Setup section.

## Settings

Environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Where Ollama runs |
| `FINSIGHT_EXTRACTOR` | `finsight-extractor-v4` | Ollama model that extracts statements |
| `FINSIGHT_CHAT_MODEL` | `qwen3.5:2b` | Ollama model for chat |
| `FINSIGHT_CHECKPOINTS` | `checkpoints/` | Where `fetch_models.py` puts the models |
| `FINSIGHT_HF_REPO` | `PrashaGujrati/finsight-models` | Model repo for `--source hf` |
| `FINSIGHT_HF_SPACE` | `PrashaGujrati/finsight` | Space the demo reports come from |
| `FINSIGHT_DEMO` | unset | Docker only: `1` loads the ten processed reports on start |

## Troubleshooting

**"Ollama is not running" in the sidebar, or "the chat model is not available".** Start Ollama
(the desktop app, or `ollama serve`), then check `ollama list` shows `qwen3.5:2b` and
`finsight-extractor-v4`. If the extractor is missing, run `scripts/fetch_models.py` again; it
registers it.

**A report fails with a model error.** The extractor is not registered in Ollama or Ollama is
not reachable at `OLLAMA_HOST`. The job's message on the Overview page gives the cause.

**Port 8000 is in use.** Run `uvicorn finsight.api.app:app --port 8010` and open that port, or
change `"8000:8000"` in `docker-compose.yml` to `"8010:8000"`.

**The source page shows a different page.** The browser's PDF viewer may reopen a file at the
last page read; use **Open in a new tab** in the source panel. Two-page spreads are resolved by
the server, so the page number itself is right.

**Windows and Qwen3.5 training.** Training and transformers inference of Qwen3.5 on Windows need
`triton-windows` for its linear-attention kernels. Running the app does not: it uses Ollama.

**Slow on CPU.** Expected. Processing a report and model-written answers need a GPU to be quick;
browsing, comparisons and template reports are fast either way.

**Start again with no data.** Stop the server and delete `data/finsight.db` (Docker:
`docker compose down -v`).
