"""Download the trained models from the GitHub releases or the Hugging Face model repo.

    python scripts/fetch_models.py               # all three models, then `ollama create`
    python scripts/fetch_models.py --no-create   # download only (the Docker setup creates the model)
    python scripts/fetch_models.py --source hf   # from Hugging Face instead of GitHub
    python scripts/fetch_models.py --demo        # also the ten processed reports, ready to browse

checkpoints/page_classifier_distilbert       page classifier (release page-classifier-v1)
checkpoints/extractor_gguf_v4/               extractor GGUF and its Modelfile (release extractor-v4)
checkpoints/bge-small-finsight               search embedder used by chat (release embedder-v1)

Files already present are kept. The extractor is registered in Ollama as
finsight-extractor-v4 when the ollama command is available. The Hugging Face repo holds the same
three folders under the same names (FINSIGHT_HF_REPO overrides its name). The demo reports come
from a Hugging Face dataset repo (FINSIGHT_HF_DEMO).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Prashagujrati19/financial-document-intelligence"
BASE = f"https://github.com/{REPO}/releases/download"
CHECKPOINTS = Path(os.environ.get("FINSIGHT_CHECKPOINTS", ROOT / "checkpoints"))

CLASSIFIER = CHECKPOINTS / "page_classifier_distilbert"
EMBEDDER = CHECKPOINTS / "bge-small-finsight"
EXTRACTOR_DIR = CHECKPOINTS / "extractor_gguf_v4"
GGUF = "finsight-extractor-q8_0.gguf"
HF_REPO = os.environ.get("FINSIGHT_HF_REPO", "PrashaGujrati/finsight-models")
HF_DEMO = os.environ.get("FINSIGHT_HF_DEMO", "PrashaGujrati/finsight-demo")
DATA = ROOT / "data"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as resp, part.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, step = 0, 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total and done * 10 // total > step:
                step = done * 10 // total
                print(f"  {done / 1e6:,.0f} of {total / 1e6:,.0f} MB")
    part.replace(dest)


def fetch_classifier() -> None:
    if (CLASSIFIER / "model.safetensors").exists():
        print(f"classifier present: {CLASSIFIER}")
        return
    archive = CHECKPOINTS / "page_classifier_distilbert.zip"
    download(f"{BASE}/page-classifier-v1/page_classifier_distilbert.zip", archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(CHECKPOINTS)
    archive.unlink()


def fetch_embedder() -> None:
    if (EMBEDDER / "model.safetensors").exists():
        print(f"embedder present: {EMBEDDER}")
        return
    archive = CHECKPOINTS / "bge-small-finsight.zip"
    download(f"{BASE}/embedder-v1/bge-small-finsight.zip", archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(CHECKPOINTS)
    archive.unlink()


def fetch_extractor() -> Path:
    gguf = EXTRACTOR_DIR / GGUF
    if not gguf.exists():
        download(f"{BASE}/extractor-v4/{GGUF}", gguf)
    else:
        print(f"extractor present: {gguf}")
    # the Modelfile points at the GGUF beside it
    shutil.copy(ROOT / "models" / "finsight-extractor-v4" / "Modelfile", EXTRACTOR_DIR / "Modelfile")
    return EXTRACTOR_DIR / "Modelfile"


def fetch_from_hf(repo: str) -> Path:
    from huggingface_hub import snapshot_download

    wanted = [d.name for d, f in ((CLASSIFIER, "model.safetensors"), (EMBEDDER, "model.safetensors"),
                                   (EXTRACTOR_DIR, GGUF)) if not (d / f).exists()]
    if wanted:
        print(f"downloading {', '.join(wanted)} from huggingface.co/{repo}")
        snapshot_download(repo, local_dir=CHECKPOINTS, allow_patterns=[f"{w}/*" for w in wanted])
    else:
        print("all models present")
    shutil.copy(ROOT / "models" / "finsight-extractor-v4" / "Modelfile", EXTRACTOR_DIR / "Modelfile")
    return EXTRACTOR_DIR / "Modelfile"


def fetch_demo(repo: str) -> None:
    """The processed reports in the demo dataset repo: their database (figures, checks, page text),
    PDFs (to seed/reports) and search vectors. An existing database with reports is kept."""
    import sqlite3

    from huggingface_hub import snapshot_download

    print(f"downloading the demo reports from huggingface.co/datasets/{repo}")
    snapshot_download(repo, repo_type="dataset", local_dir=ROOT, allow_patterns=["seed/*"])
    seed, db = ROOT / "seed", DATA / "finsight.db"
    have = 0
    if db.exists():
        con = sqlite3.connect(db)
        if con.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'documents'").fetchone()[0]:
            have = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        con.close()
    if have:
        print(f"{db} already holds {have} reports; the demo database was not copied")
    else:
        DATA.mkdir(parents=True, exist_ok=True)
        for suffix in ("-wal", "-shm"):
            Path(f"{db}{suffix}").unlink(missing_ok=True)
        shutil.copy(seed / "finsight.db", db)
        print(f"demo database copied to {db}")
    vectors = DATA / "processed" / "vectors"
    vectors.mkdir(parents=True, exist_ok=True)
    for f in (seed / "vectors").glob("*.npy"):
        if not (vectors / f.name).exists():
            shutil.copy(f, vectors / f.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-create", action="store_true", help="do not register the extractor in Ollama")
    ap.add_argument("--source", choices=["github", "hf"], default="github", help="where to download from")
    ap.add_argument("--hf-repo", default=HF_REPO, help="Hugging Face model repo for --source hf")
    ap.add_argument("--demo", action="store_true", help="also download the processed demo reports")
    ap.add_argument("--hf-demo", default=HF_DEMO, help="Hugging Face dataset repo that holds the demo reports")
    args = ap.parse_args()
    if args.demo:
        fetch_demo(args.hf_demo)
    if args.source == "hf":
        modelfile = fetch_from_hf(args.hf_repo)
    else:
        fetch_classifier()
        fetch_embedder()
        modelfile = fetch_extractor()
    if args.no_create:
        return 0
    if shutil.which("ollama") is None:
        print(f"ollama not found; register the extractor later with\n"
              f"  ollama create finsight-extractor-v4 -f {modelfile}")
        return 0
    return subprocess.call(["ollama", "create", "finsight-extractor-v4", "-f", str(modelfile)])


if __name__ == "__main__":
    sys.exit(main())
