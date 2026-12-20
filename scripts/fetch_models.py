"""Download the trained models from the GitHub releases.

    python scripts/fetch_models.py               # all three models, then `ollama create`
    python scripts/fetch_models.py --no-create   # download only (the Docker setup creates the model)

checkpoints/page_classifier_distilbert       page classifier (release page-classifier-v1)
checkpoints/extractor_gguf_v4/               extractor GGUF and its Modelfile (release extractor-v4)
checkpoints/bge-small-finsight               search embedder used by chat (release embedder-v1)

Files already present are kept. The extractor is registered in Ollama as
finsight-extractor-v4 when the ollama command is available.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-create", action="store_true", help="do not register the extractor in Ollama")
    args = ap.parse_args()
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
