"""HTTP API over the processing pipeline and the report database.

    uvicorn finsight.api.app:app            # serves data/finsight.db

Uploaded reports are processed as background jobs, one at a time, because the
page classifier and the extractor each hold a model in memory. A job's status,
current stage and progress are kept in the jobs table, so a client polls
GET /api/jobs/{job_id} while the report is processed.

Models are loaded on the first job, not at start-up, so the read endpoints are
available immediately and the API starts without a GPU or Ollama.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import urllib.request
from urllib.parse import quote
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from finsight.analysis.reports import analyse
from finsight.analysis.valuation import compare, latest_years, load_quotes, value_all
from finsight.config import DATA, EXTRACTOR_MODEL, ROOT
from finsight.extraction.nse import METRICS
from finsight.pipeline import Classifier, Extractor, run
from finsight.report.data import gather
from finsight.report.pdf import render as render_pdf
from finsight.report.summary import MODEL as SUMMARY_MODEL
from finsight.report.summary import write as write_summary
from finsight.storage.db import Store

DOC_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
STATIC = Path(__file__).parent / "static"
ORDER = {m: i for i, m in enumerate(METRICS)}


def _default_classifier() -> Classifier:
    from finsight.classify.inference import PageClassifier
    return PageClassifier()


def _default_extractor() -> Extractor:
    from finsight.pipeline import OllamaExtractor
    return OllamaExtractor()


class Worker:
    """Runs processing jobs one after another on a single background thread."""

    def __init__(self, db_path: Path, classifier: Callable[[], Classifier],
                 extractor: Callable[[], Extractor]):
        self.db_path = db_path
        self._make_classifier, self._make_extractor = classifier, extractor
        self._models: tuple[Classifier, Extractor] | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="finsight-job")
        self._lock = threading.Lock()

    def models(self) -> tuple[Classifier, Extractor]:
        with self._lock:
            if self._models is None:
                self._models = (self._make_classifier(), self._make_extractor())
            return self._models

    def submit(self, job_id: str, pdf: Path, doc_id: str, company: str, fiscal_year: int):
        return self._pool.submit(self._process, job_id, pdf, doc_id, company, fiscal_year)

    def _process(self, job_id: str, pdf: Path, doc_id: str, company: str, fiscal_year: int) -> None:
        # a connection of its own: sqlite connections should not be shared across threads
        store = Store(self.db_path)
        try:
            store.update_job(job_id, status="running", stage="load", message="loading models")
            classifier, extractor = self.models()

            def progress(stage: str, fraction: float, message: str) -> None:
                store.update_job(job_id, stage=stage, progress=round(fraction, 3), message=message)

            result = run(pdf, doc_id, company, fiscal_year, store, classifier, extractor, progress=progress)
            store.update_job(job_id, status="done", stage="store", progress=1.0,
                             message=f"{result.pages} pages, {len(result.statements)} statements")
        except Exception as exc:  # reported through the job, not raised into the pool
            store.update_job(job_id, status="failed", message=f"{type(exc).__name__}: {exc}")
        finally:
            store.close()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _ollama_models() -> list[str] | None:
    """The models the Ollama server has, or None when it does not answer."""
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    if not host.startswith("http"):
        host = f"http://{host}"
    try:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=2) as resp:
            return [m["name"] for m in json.load(resp)["models"]]
    except (OSError, ValueError, KeyError):
        return None


class Question(BaseModel):
    question: str
    company: str | None = None
    doc_id: str | None = None


def create_app(db_path: Path | str = DATA / "finsight.db", upload_dir: Path | str = DATA / "uploads",
               classifier: Callable[[], Classifier] = _default_classifier,
               extractor: Callable[[], Extractor] = _default_extractor,
               summary_model: str | None = SUMMARY_MODEL,
               submit: Callable[[str, Path, str, str, int], None] | None = None,
               refresh_job: Callable[[Store, str], None] | None = None) -> FastAPI:
    """submit and refresh_job replace the in-process worker when reports are processed
    elsewhere (deploy/modal_app.py): submit starts a job, refresh_job brings a job's row up
    to date (and imports the finished document) before it is read."""
    db_path, upload_dir = Path(db_path), Path(upload_dir)
    # Request handlers are all `async def`, so they run one at a time on the event
    # loop and can share this connection; the job thread opens its own.
    store = Store(db_path)
    if submit is None:
        store.interrupt_jobs()     # jobs of an earlier run of this server will not finish
    worker = Worker(db_path, classifier, extractor)
    chat_state: dict = {}            # the chat index, built on the first question
    chat_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        worker.shutdown()
        store.close()

    app = FastAPI(title="FinSight", version="0.1.0", lifespan=lifespan,
                  description="Figures extracted from annual reports, with the pages they were read from.")
    app.state.store, app.state.worker = store, worker

    def _document(doc_id: str) -> dict:
        doc = store.document(doc_id)
        if doc is None:
            raise HTTPException(404, f"no document {doc_id!r}")
        return doc

    @app.get("/api/health")
    async def health() -> dict:
        return {"status": "ok", "documents": len(store.documents())}

    @app.get("/api/status")
    async def status() -> dict:
        """What is ready to use: the Ollama models, the page classifier and the search embedder."""
        from finsight.chat import EMBEDDER, MODEL as CHAT_MODEL

        have = await asyncio.to_thread(_ollama_models)

        def ready(name: str) -> bool:
            return have is not None and (name in have or f"{name}:latest" in have)
        docs = store.documents()
        return {"documents": len(docs), "companies": len({d["company"] for d in docs}),
                "ollama": have is not None,
                "extractor": {"name": EXTRACTOR_MODEL, "ready": ready(EXTRACTOR_MODEL)},
                "chat": {"name": CHAT_MODEL, "ready": ready(CHAT_MODEL)},
                "summary": {"name": summary_model, "ready": summary_model is not None and ready(summary_model)},
                "classifier": {"name": "page_classifier_distilbert",
                               "ready": (ROOT / "checkpoints" / "page_classifier_distilbert").exists()},
                "embedder": {"name": Path(EMBEDDER).name, "tuned": Path(EMBEDDER).exists()}}

    @app.get("/api/documents")
    async def documents() -> list[dict]:
        return store.documents()

    @app.get("/api/documents/{doc_id}")
    async def document(doc_id: str) -> dict:
        doc = _document(doc_id)
        pages = store.pages(doc_id)
        counts: dict[str, int] = {}
        for p in pages:
            counts[p["label"]] = counts.get(p["label"], 0) + 1
        return doc | {"page_labels": counts, "statements": store.statements(doc_id)}

    @app.get("/api/documents/{doc_id}/pages")
    async def pages(doc_id: str) -> list[dict]:
        _document(doc_id)
        return store.pages(doc_id)

    @app.get("/api/documents/{doc_id}/facts")
    async def facts(doc_id: str, include_flagged: bool = False, metric: str | None = None) -> list[dict]:
        _document(doc_id)
        rows = [r for r in store.facts(doc_id, include_flagged=include_flagged)
                if metric is None or r["metric"] == metric]
        # line items in the order they appear in a statement, not alphabetically
        rows.sort(key=lambda r: (r["statement_id"], ORDER.get(r["metric"], len(ORDER)), r["metric"], r["column_index"]))
        return rows

    @app.get("/api/documents/{doc_id}/issues")
    async def issues(doc_id: str) -> list[dict]:
        _document(doc_id)
        return store.issues(doc_id)

    def _source(doc_id: str) -> Path:
        """The document's PDF; a relative path is read from the project folder, so a database
        can be moved with its reports (the demo data, scripts/fetch_models.py --demo)."""
        path = _document(doc_id).get("source_path")
        pdf = Path(path) if path else None
        if pdf is not None and not pdf.is_absolute():
            pdf = ROOT / pdf
        if pdf is None or not pdf.is_file():
            raise HTTPException(404, "source PDF not available")
        return pdf

    @app.get("/api/documents/{doc_id}/pdf")
    async def source_pdf(doc_id: str) -> FileResponse:
        return FileResponse(_source(doc_id), media_type="application/pdf")

    @app.get("/api/documents/{doc_id}/page/{page_no}")
    async def source_page(doc_id: str, page_no: int) -> RedirectResponse:
        """The source PDF opened at one of the document's pages. Page numbers count printed
        pages, and a two-page spread is one PDF page, so the PDF page is looked up."""
        from finsight.parsing.pages import pdf_page_map

        path = _source(doc_id)
        rows = store.pages(doc_id)
        if any(r["pdf_page"] is None for r in rows):   # stored before pages kept their PDF page
            store.set_pdf_pages(doc_id, await asyncio.to_thread(pdf_page_map, path))
            rows = store.pages(doc_id)
        found = next((r["pdf_page"] for r in rows if r["page_no"] == page_no), None)
        if found is None:
            raise HTTPException(404, f"no page {page_no} in {doc_id!r}")
        return RedirectResponse(f"/api/documents/{quote(doc_id)}/pdf#page={found}", status_code=307)

    @app.post("/api/reports", status_code=202)
    async def upload_report(file: UploadFile = File(...), doc_id: str = Form(...), company: str = Form(...),
                            fiscal_year: int = Form(...)) -> dict:
        if not DOC_ID.match(doc_id):
            raise HTTPException(422, "doc_id may contain letters, digits, '_', '.' and '-' (at most 64)")
        if not 1990 <= fiscal_year <= 2100:
            raise HTTPException(422, "fiscal_year out of range")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // 2**20} MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(415, "not a PDF file")

        job_id = uuid.uuid4().hex
        upload_dir.mkdir(parents=True, exist_ok=True)
        pdf = upload_dir / f"{job_id}.pdf"
        pdf.write_bytes(data)
        store.create_job(job_id, doc_id)
        (submit or worker.submit)(job_id, pdf, doc_id, company.strip(), fiscal_year)
        return {"job_id": job_id, "doc_id": doc_id, "status": "queued"}

    @app.get("/api/analysis")
    async def analysis(scope: str = "consolidated", company: str | None = None) -> list[dict]:
        """Figures (INR crore, or millions of the report currency), ratios and red flags per company and fiscal year."""
        if scope not in ("consolidated", "standalone"):
            raise HTTPException(422, "scope is consolidated or standalone")
        return [y.as_dict() for y in analyse(store, scope=scope) if company is None or y.company == company]

    @app.get("/api/valuation")
    async def valuation(company: str) -> dict:
        """Price multiples of a company against the median of its sector peers, from the saved
        share prices (scripts/value_companies.py --refresh). 404 when there is no price."""
        years = latest_years(store)
        vals = value_all(years, load_quotes())
        if company not in vals:
            raise HTTPException(404, f"no share price saved for {company!r}")
        rel = compare(company, years, vals)
        return {"valuation": vals[company].as_dict(),
                "peers": [vals[p].as_dict() for p in rel.peers] if rel else [],
                "median": rel.median if rel else {}, "premium": rel.premium if rel else {},
                "implied_price": rel.implied_price if rel else {}}

    @app.post("/api/chat")
    def chat(q: Question) -> dict:
        """Answer a question from the reports with page citations. Runs in a worker thread with its
        own connection; the first question builds the search index (embeddings are cached on disk)."""
        from finsight.chat import Chat

        if not q.question.strip():
            raise HTTPException(422, "question is empty")
        with chat_lock:
            if "chat" not in chat_state:
                chat_state["chat"] = Chat(Store(db_path))
            try:
                return chat_state["chat"].ask(q.question.strip(), q.company or None, doc_id=q.doc_id or None).as_dict()
            except LookupError as exc:
                raise HTTPException(404, str(exc)) from exc
            except Exception as exc:  # no Ollama, or the model is not pulled
                raise HTTPException(503, f"the chat model is not available: {exc}") from exc

    @app.post("/api/chat/stream")
    def chat_stream(q: Question) -> StreamingResponse:
        """The same answer as /api/chat as server-sent events: the sources, the text as the model
        writes it, then the checked answer. An error arrives as an event with a status."""
        from finsight.chat import Chat

        if not q.question.strip():
            raise HTTPException(422, "question is empty")

        def events():
            with chat_lock:
                if "chat" not in chat_state:
                    chat_state["chat"] = Chat(Store(db_path))
                try:
                    for ev in chat_state["chat"].stream(q.question.strip(), q.company or None,
                                                        doc_id=q.doc_id or None):
                        yield f"data: {json.dumps(ev)}\n\n"
                except LookupError as exc:
                    yield f"data: {json.dumps({'event': 'error', 'status': 404, 'detail': str(exc)})}\n\n"
                except Exception as exc:  # no Ollama, or the model is not pulled
                    detail = f"the chat model is not available: {exc}"
                    yield f"data: {json.dumps({'event': 'error', 'status': 503, 'detail': detail})}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/report")
    def report_pdf(company: str, scope: str = "consolidated", summary: str = "model",
                   inline: bool = False) -> Response:
        """The PDF analysis report for one company. Runs in a worker thread with its own
        connection, because writing the summary takes the language model several seconds."""
        if scope not in ("consolidated", "standalone") or summary not in ("model", "template"):
            raise HTTPException(422, "scope is consolidated or standalone; summary is model or template")
        own = Store(db_path)
        try:
            rep = gather(own, company, scope)
            text = write_summary(rep, model=summary_model if summary == "model" else None)
            pdf = render_pdf(rep, text)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        finally:
            own.close()
        name = re.sub(r"[^A-Za-z0-9]+", "_", company).strip("_")
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition":
                                 f'{"inline" if inline else "attachment"}; filename="{name}_{scope}.pdf"'})

    @app.get("/api/jobs")
    async def jobs(limit: int = 20) -> list[dict]:
        return store.jobs(max(1, min(limit, 100)))

    @app.get("/api/jobs/{job_id}")
    async def job(job_id: str) -> dict:
        if refresh_job is not None:
            refresh_job(store, job_id)
        row = store.job(job_id)
        if row is None:
            raise HTTPException(404, f"no job {job_id!r}")
        return row

    # the web page, mounted last so it cannot shadow an API route
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def __getattr__(name: str):
    # `uvicorn finsight.api.app:app` builds the app on first access, so importing
    # this module (as the tests do) opens no database
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
