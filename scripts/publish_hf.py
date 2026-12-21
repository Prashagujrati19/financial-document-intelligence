"""Publish the models and the demo Space on Hugging Face.

    python scripts/publish_hf.py models              # <user>/finsight-models
    python scripts/publish_hf.py space               # <user>/finsight, a Docker Space
    python scripts/publish_hf.py space --stage-only  # build the Space folder without uploading

Uses the account logged in with `hf auth login`. The model repo holds the three models under
the folder names scripts/fetch_models.py expects, plus the extractor's LoRA adapter. The Space is
the code at HEAD, the Dockerfile and start script from deploy/hf_space, and a seed of the reports
already processed: the database (with page text), their PDFs and their search vectors, so the
demo opens with data in it.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsight.config import PAGES_DIR  # noqa: E402
from finsight.parsing.pages import pdf_page_map  # noqa: E402
from finsight.retrieval.index import load_pages  # noqa: E402
from finsight.storage.db import Store  # noqa: E402

CHECKPOINTS = ROOT / "checkpoints"
GITHUB = "https://github.com/Prashagujrati19/financial-document-intelligence"

MODEL_CARD = """---
license: apache-2.0
language: en
base_model: Qwen/Qwen3.5-2B
tags: [finance, annual-reports, information-extraction, gguf]
---

# FinSight models

The three models used by [FinSight]({github}), which reads annual-report PDFs, finds the
financial statements, extracts their figures and checks them against accounting identities.

| Folder | Model | Used for |
|---|---|---|
| `extractor_gguf_v4/` | Qwen3.5-2B fine-tuned with LoRA (r=16), merged, Q8_0 GGUF (2.0 GB) | Reads a statement page into line items and columns (JSON). Served by Ollama. |
| `extractor_lora_v4/` | The LoRA adapter of the same model | For use with transformers and PEFT. |
| `page_classifier_distilbert/` | DistilBERT, 5 classes | Labels every page: balance sheet, profit and loss, cash flow, notes, other. |
| `bge-small-finsight/` | bge-small-en-v1.5, contrastively fine-tuned | Search embedder for the chat over report pages. |

## Download

```bash
git clone {github}
cd financial-document-intelligence
python scripts/fetch_models.py --source hf      # puts each folder under checkpoints/
```

`fetch_models.py` also registers the extractor in Ollama as `finsight-extractor-v4` (Modelfile in
the code repository, `models/finsight-extractor-v4/Modelfile`).

## Results

Every test set is held out from training; method, splits and significance tests are in the code
repository (README and docs/RESULTS.md).

| Model | Test set | Base model | This model |
|---|---|---|---|
| Extractor | Tata Motors annual-report pages, never used in training (138 figures), exact match | 0.725 | 0.978 |
| Extractor | 231 European statements, 216 from countries not in training, exact match | 0.589 (v3) | 0.843 |
| Extractor | Same, unit (currency and scale) right | 0.000 (v3) | 0.944 |
| Page classifier | Four FY2026 reports (2,113 pages), train on FY2024-25, macro-F1 | 0.918 (TF-IDF + LR) | 0.995 |
| Embedder | Held-out Fin-RATE companies (480 questions), MRR | 0.215 | 0.442 |
| Embedder | 82 questions over eight annual reports, hybrid search MRR | 0.328 | 0.399 |

## Limits

Trained on Indian listed companies' statements in INR crore and lakh, with an international set
for testing. Figures a model extracts are checked by accounting identities before use, and a
figure that fails is held back; extracted figures are not investment advice.
"""


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def api():
    from huggingface_hub import HfApi

    hf = HfApi()
    who = hf.whoami()["name"]
    return hf, who


# ------------------------------------------------------------------ models
def publish_models(repo: str | None) -> None:
    hf, who = api()
    repo = repo or f"{who}/finsight-models"
    print(f"model repo: {repo}")
    hf.create_repo(repo, repo_type="model", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        card = Path(tmp) / "README.md"
        card.write_text(MODEL_CARD.format(github=GITHUB), encoding="utf-8")
        hf.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo,
                       commit_message="Describe the models")
    for folder in ("page_classifier_distilbert", "bge-small-finsight"):
        print(f"uploading {folder}")
        hf.upload_folder(repo_id=repo, folder_path=str(CHECKPOINTS / folder), path_in_repo=folder,
                         commit_message=f"Add {folder}")
    print("uploading extractor_gguf_v4 (2 GB)")
    hf.upload_folder(repo_id=repo, folder_path=str(CHECKPOINTS / "extractor_gguf_v4"),
                     path_in_repo="extractor_gguf_v4", allow_patterns=["*.gguf", "Modelfile"],
                     commit_message="Add the extractor GGUF")
    hf.upload_folder(repo_id=repo, folder_path=str(ROOT / "models" / "finsight-extractor-v4"),
                     path_in_repo="extractor_lora_v4", commit_message="Add the extractor LoRA adapter")
    print(f"done: https://huggingface.co/{repo}")


# ------------------------------------------------------------------ space
def stage_space(out: Path, models_repo: str) -> Path:
    """The Space's files: tracked code, the Space's Dockerfile, start script and card, and the seed."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for rel in run(["git", "ls-files"]).splitlines():
        src = ROOT / rel
        if src.is_file() and not rel.startswith(("deploy/hf_space/", "tests/")):
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    shutil.copy2(ROOT / "README.md", out / "PROJECT_README.md")
    # the local Docker build leaves out a downloaded seed folder; the Space's image needs it
    ignore = (out / ".dockerignore").read_text(encoding="utf-8").splitlines()
    (out / ".dockerignore").write_text("\n".join(l for l in ignore if l.strip() != "seed") + "\n", encoding="utf-8")
    for name in ("README.md", "start.sh"):
        shutil.copy2(ROOT / "deploy" / "hf_space" / name, out / name)
    dockerfile = (ROOT / "deploy" / "hf_space" / "Dockerfile").read_text(encoding="utf-8")
    (out / "Dockerfile").write_text(dockerfile.replace("PrashaGujrati/finsight-models", models_repo), encoding="utf-8")

    seed = out / "seed"
    (seed / "reports").mkdir(parents=True)
    (seed / "vectors").mkdir()
    src = sqlite3.connect(ROOT / "data" / "finsight.db")
    db = sqlite3.connect(seed / "finsight.db")
    src.backup(db)
    src.close()
    db.close()
    Store(seed / "finsight.db").close()      # brings the copy's tables up to date
    db = sqlite3.connect(seed / "finsight.db")
    for doc_id, path in db.execute("SELECT doc_id, source_path FROM documents").fetchall():
        pdf = Path(path) if path else None
        if pdf and pdf.is_file():
            shutil.copy2(pdf, seed / "reports" / f"{doc_id}.pdf")
            db.execute("UPDATE documents SET source_path = ? WHERE doc_id = ?",
                       (f"seed/reports/{doc_id}.pdf", doc_id))
        else:
            print(f"warning: no PDF for {doc_id}; its pages will not open in the Space")
        # page text for chat (reports processed before pages kept their text read it from
        # data/processed/pages) and the PDF page of each page, so the Space needs neither
        texts = {p["page_no"]: p["text"] for p in load_pages(PAGES_DIR, [doc_id])}
        db.executemany("UPDATE pages SET text = ? WHERE doc_id = ? AND page_no = ? AND (text IS NULL OR text = '')",
                       [(t, doc_id, n) for n, t in texts.items()])
        if pdf and pdf.is_file():
            db.executemany("UPDATE pages SET pdf_page = ? WHERE doc_id = ? AND page_no = ?",
                           [(p, doc_id, n) for n, p in enumerate(pdf_page_map(pdf), start=1)])
        vec = ROOT / "data" / "processed" / "vectors" / f"{doc_id}.bge-small-finsight.npy"
        if vec.exists():
            shutil.copy2(vec, seed / "vectors" / vec.name)
    db.execute("DELETE FROM jobs")
    db.commit()
    db.execute("VACUUM")
    db.close()
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20
    print(f"staged {out} ({size:,.0f} MB)")
    return out


def publish_space(repo: str | None, models_repo: str | None, stage_only: bool) -> None:
    out = ROOT / "build" / "hf_space"
    if stage_only:
        stage_space(out, models_repo or "PrashaGujrati/finsight-models")
        return
    hf, who = api()
    repo = repo or f"{who}/finsight"
    stage_space(out, models_repo or f"{who}/finsight-models")
    print(f"space: {repo}")
    hf.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
    hf.upload_folder(repo_id=repo, repo_type="space", folder_path=str(out),
                     commit_message="Deploy FinSight", delete_patterns=["*"])
    print(f"done: https://huggingface.co/spaces/{repo} (the image builds on Hugging Face next)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["models", "space"])
    ap.add_argument("--repo", help="repo id; defaults to <user>/finsight-models or <user>/finsight")
    ap.add_argument("--models-repo", help="model repo the Space downloads from")
    ap.add_argument("--stage-only", action="store_true", help="space: build the folder, do not upload")
    args = ap.parse_args()
    if args.what == "models":
        publish_models(args.repo)
    else:
        publish_space(args.repo, args.models_repo, args.stage_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
