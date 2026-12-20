"""FinSight on Modal: the web page on a CPU container, a GPU only while a report is processed.

    modal run deploy/modal_app.py::setup         # once: models into the volumes
    modal deploy deploy/modal_app.py             # the web page, at the URL Modal prints

Two volumes:
    finsight-web     mounted at /app/data in the web container: the database, the chat
                     index, the Hugging Face cache and the Ollama models used for the
                     summary and chat (qwen3.5:2b, run on the CPU)
    finsight-shared  mounted at /shared in both: uploaded PDFs, the page classifier, the
                     extractor GGUF and its Ollama copy, and each job's results

An upload is saved to the shared volume and handed to `process`, which runs on a T4 GPU:
page classification and statement extraction write to a database of the job's own,
copied to the shared volume when done. The web container imports that document into the
main database the next time the job is polled, so only the web container writes to the
main database. Job progress travels through a Modal Dict. The GPU container stops two
minutes after its last job; the web container scales to zero after ten idle minutes.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP = "/app"
SHARED = Path("/shared")
CHECKPOINTS = SHARED / "checkpoints"
CLASSIFIER = CHECKPOINTS / "page_classifier_distilbert"
EXTRACTOR_DIR = CHECKPOINTS / "extractor_gguf_v4"
SUMMARY_MODEL = "qwen3.5:2b"
EXTRACTOR = "finsight-extractor-v4"

app = modal.App("finsight")
web_volume = modal.Volume.from_name("finsight-web", create_if_missing=True)
shared_volume = modal.Volume.from_name("finsight-shared", create_if_missing=True)
jobs = modal.Dict.from_name("finsight-jobs", create_if_missing=True)

IGNORE = ["**/__pycache__", "**/*.pyc"]


def _image(torch_index: str | None) -> modal.Image:
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("curl", "zstd", "ca-certificates")
             .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
             .pip_install("torch", index_url=torch_index)
             .pip_install_from_requirements(str(ROOT / "requirements-app.txt"))
             .env({"PYTHONPATH": APP, "HF_HOME": f"{APP}/data/huggingface"}))
    for folder in ("finsight", "scripts", "models", "results/analysis"):
        image = image.add_local_dir(ROOT / folder, f"{APP}/{folder}",
                                    ignore=IGNORE + ["**/adapter_model.safetensors"])
    return image


web_image = _image("https://download.pytorch.org/whl/cpu")
gpu_image = _image(None)


def _ollama(models_dir: str, gpu: bool = False) -> subprocess.Popen:
    """Start `ollama serve` on its default port and wait until it answers."""
    env = dict(os.environ, OLLAMA_MODELS=models_dir, OLLAMA_KEEP_ALIVE="30m")
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        if subprocess.run(["ollama", "list"], capture_output=True, env=env).returncode == 0:
            return proc
        time.sleep(0.5)
    raise RuntimeError("ollama did not start")


def _has_model(name: str) -> bool:
    out = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
    return any(line.split()[0].split(":")[0] == name.split(":")[0] for line in out.splitlines()[1:] if line.strip())


# ---------------------------------------------------------------------------- setup
@app.function(image=web_image, volumes={f"{APP}/data": web_volume, str(SHARED): shared_volume}, timeout=3600)
def setup() -> None:
    """Download the classifier and the extractor, register the extractor for the GPU's Ollama
    and pull the summary/chat model for the web container's Ollama."""
    os.environ["FINSIGHT_CHECKPOINTS"] = str(CHECKPOINTS)
    import sys
    sys.path.insert(0, f"{APP}/scripts")
    import fetch_models

    fetch_models.CHECKPOINTS = CHECKPOINTS
    fetch_models.CLASSIFIER, fetch_models.EXTRACTOR_DIR = CLASSIFIER, EXTRACTOR_DIR
    fetch_models.EMBEDDER = CHECKPOINTS / "bge-small-finsight"
    fetch_models.fetch_classifier()
    fetch_models.fetch_embedder()
    modelfile = fetch_models.fetch_extractor()

    proc = _ollama(str(SHARED / "ollama"))
    if not _has_model(EXTRACTOR):
        subprocess.run(["ollama", "create", EXTRACTOR, "-f", str(modelfile)], check=True)
    proc.terminate()
    proc.wait()
    shared_volume.commit()

    proc = _ollama(f"{APP}/data/ollama")
    if not _has_model(SUMMARY_MODEL):
        subprocess.run(["ollama", "pull", SUMMARY_MODEL], check=True)
    proc.terminate()
    proc.wait()
    web_volume.commit()
    print("models ready")


# ---------------------------------------------------------------------------- GPU job
@app.function(image=gpu_image, gpu="T4", volumes={str(SHARED): shared_volume}, timeout=4 * 3600,
              max_containers=1, scaledown_window=120)
def process(job_id: str, pdf_name: str, doc_id: str, company: str, fiscal_year: int) -> None:
    """Classify and extract one uploaded report; results go to /shared/results/<job_id>.db."""
    def status(**fields):
        jobs[job_id] = {**jobs.get(job_id, {}), **fields}

    try:
        status(status="running", stage="load", progress=0.0, message="loading models on the GPU")
        shared_volume.reload()
        _ollama(str(SHARED / "ollama"), gpu=True)
        from finsight.classify.inference import PageClassifier
        from finsight.pipeline import OllamaExtractor, run
        from finsight.storage.db import Store

        local = Path(f"/tmp/{job_id}.db")
        store = Store(local)
        result = run(SHARED / "uploads" / pdf_name, doc_id, company, fiscal_year, store,
                     PageClassifier(CLASSIFIER, device="cuda"), OllamaExtractor(EXTRACTOR),
                     progress=lambda stage, f, msg: status(stage=stage, progress=round(f, 3), message=msg))
        store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        store.close()
        (SHARED / "results").mkdir(exist_ok=True)
        shutil.copy(local, SHARED / "results" / f"{job_id}.db")
        shared_volume.commit()
        status(status="done", stage="store", progress=1.0,
               message=f"{result.pages} pages, {len(result.statements)} statements")
    except Exception as exc:
        status(status="failed", message=f"{type(exc).__name__}: {exc}")
        raise


# ---------------------------------------------------------------------------- web
@app.function(image=web_image, volumes={f"{APP}/data": web_volume, str(SHARED): shared_volume},
              cpu=4, memory=8192, max_containers=1, scaledown_window=600, timeout=900)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def web():
    import threading

    # the code looks for trained models under /app/checkpoints (chat's embedder)
    if not Path(f"{APP}/checkpoints").exists():
        os.symlink(CHECKPOINTS, f"{APP}/checkpoints")
    from finsight.api.app import create_app
    from finsight.storage.db import Store

    _ollama(f"{APP}/data/ollama")
    lock = threading.Lock()

    def submit(job_id: str, pdf: Path, doc_id: str, company: str, fiscal_year: int) -> None:
        shared_volume.commit()          # the GPU container must see the uploaded PDF
        jobs[job_id] = {"status": "queued", "stage": None, "progress": 0.0, "message": "starting a GPU",
                        "doc_id": doc_id}
        process.spawn(job_id, pdf.name, doc_id, company, fiscal_year)
        web_volume.commit()

    def refresh(store: Store, job_id: str) -> None:
        row = store.job(job_id)
        state = jobs.get(job_id)
        if row is None or state is None or row["status"] in ("done", "failed"):
            return
        with lock:
            if state["status"] == "done":
                shared_volume.reload()
                store.import_document(SHARED / "results" / f"{job_id}.db", state["doc_id"])
            fields = {k: state[k] for k in ("status", "stage", "progress", "message") if state.get(k) is not None}
            store.update_job(job_id, **fields)
            web_volume.commit()

    return create_app(db_path=f"{APP}/data/finsight.db", upload_dir=SHARED / "uploads",
                      summary_model=SUMMARY_MODEL, submit=submit, refresh_job=refresh)
