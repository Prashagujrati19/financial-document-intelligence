import time

from fastapi.testclient import TestClient

from finsight.api.app import create_app
from test_pipeline import FakeExtractor, _pdf, fake_classifier


def _client(tmp_path, extractor=FakeExtractor):
    app = create_app(tmp_path / "test.db", tmp_path / "uploads",
                     classifier=lambda: fake_classifier, extractor=extractor, summary_model=None)
    return TestClient(app)


def _wait(client, job_id, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job still {job['status']} after {timeout}s")


def _upload(client, pdf_bytes, doc_id="TEST_FY2026"):
    return client.post("/api/reports", files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
                       data={"doc_id": doc_id, "company": "Test Ltd", "fiscal_year": "2026"})


def test_upload_is_processed_as_a_job_and_figures_are_served_with_pages(tmp_path):
    pdf = tmp_path / "report.pdf"
    _pdf(pdf)
    with _client(tmp_path) as client:
        assert client.get("/api/health").json() == {"status": "ok", "documents": 0}

        resp = _upload(client, pdf.read_bytes())
        assert resp.status_code == 202
        job = _wait(client, resp.json()["job_id"])
        assert job["status"] == "done" and job["progress"] == 1.0, job

        assert [d["doc_id"] for d in client.get("/api/documents").json()] == ["TEST_FY2026"]
        doc = client.get("/api/documents/TEST_FY2026").json()
        assert doc["n_pages"] == 5
        assert doc["page_labels"] == {"other": 1, "balance_sheet": 2, "profit_loss": 2}
        assert [s["parsed"] for s in doc["statements"]] == [True, True, False]

        revenue = client.get("/api/documents/TEST_FY2026/facts", params={"metric": "revenue_from_operations"}).json()
        assert len(revenue) == 1
        assert revenue[0]["value"] == 900.0 and revenue[0]["page_nos"] == [3, 4]

        # figures named in a validation issue are left out unless asked for
        clean = {f["metric"] for f in client.get("/api/documents/TEST_FY2026/facts").json()}
        every = {f["metric"] for f in client.get("/api/documents/TEST_FY2026/facts",
                                                 params={"include_flagged": True}).json()}
        assert "total_assets" in every - clean
        assert client.get("/api/documents/TEST_FY2026/issues").json()

        assert [p["label"] for p in client.get("/api/documents/TEST_FY2026/pages").json()][:2] == [
            "other", "balance_sheet"]
        source = client.get("/api/documents/TEST_FY2026/pdf")
        assert source.status_code == 200 and source.content.startswith(b"%PDF")
        assert "FinSight" in client.get("/").text

        rows = client.get("/api/analysis", params={"scope": "standalone"}).json()
        fy26 = [r for r in rows if r["fiscal_year"] == 2026][0]
        assert fy26["company"] == "Test Ltd" and fy26["figures"]["revenue"] == 900.0
        assert fy26["sources"]["revenue"]["page_nos"] == [3, 4]
        assert client.get("/api/analysis", params={"scope": "x"}).status_code == 422

        pdf = client.get("/api/report", params={"company": "Test Ltd", "scope": "standalone"})
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
        assert "attachment" in pdf.headers["content-disposition"]
        assert client.get("/api/report", params={"company": "Nobody"}).status_code == 404


def test_failed_job_reports_the_error(tmp_path):
    class Broken:
        name = "broken"

        def __call__(self, statement, text):
            raise RuntimeError("model not available")

    pdf = tmp_path / "report.pdf"
    _pdf(pdf)
    with _client(tmp_path, extractor=Broken) as client:
        job = _wait(client, _upload(client, pdf.read_bytes()).json()["job_id"])
        assert job["status"] == "failed" and "model not available" in job["message"]


def test_bad_requests_are_rejected(tmp_path):
    with _client(tmp_path) as client:
        assert _upload(client, b"hello").status_code == 415
        assert _upload(client, b"%PDF-1.7", doc_id="../etc").status_code == 422
        assert client.get("/api/documents/NOPE").status_code == 404
        assert client.get("/api/jobs/nope").status_code == 404


def test_jobs_are_listed_and_an_unfinished_one_is_failed_on_restart(tmp_path):
    from finsight.storage.db import Store

    store = Store(tmp_path / "test.db")
    store.create_job("old", "OLD_FY2025")
    store.close()
    pdf = tmp_path / "report.pdf"
    _pdf(pdf)
    with _client(tmp_path) as client:
        old = client.get("/api/jobs/old").json()
        assert old["status"] == "failed" and "interrupted" in old["message"]
        new = _upload(client, pdf.read_bytes()).json()["job_id"]
        _wait(client, new)
        assert [j["job_id"] for j in client.get("/api/jobs").json()] == [new, "old"]

        status = client.get("/api/status").json()
        assert status["documents"] == 1 and status["companies"] == 1
        assert set(status) >= {"ollama", "extractor", "chat", "classifier", "embedder"}

        pdf = client.get("/api/report", params={"company": "Test Ltd", "scope": "standalone", "inline": True})
        assert pdf.headers["content-disposition"].startswith("inline")


def test_chat_stream_reports_a_missing_company_as_an_event(tmp_path):
    with _client(tmp_path) as client:
        assert client.post("/api/chat/stream", json={"question": " "}).status_code == 422
        body = client.post("/api/chat/stream", json={"question": "Revenue?", "company": "Nobody"}).text
        assert body.startswith("data: ") and '"status": 404' in body


def test_a_page_link_opens_the_pdf_at_its_pdf_page(tmp_path):
    from finsight.storage.db import Store

    pdf = tmp_path / "report.pdf"
    _pdf(pdf)
    with _client(tmp_path) as client:
        _wait(client, _upload(client, pdf.read_bytes()).json()["job_id"])
        resp = client.get("/api/documents/TEST_FY2026/page/3", follow_redirects=False)
        assert resp.status_code == 307 and resp.headers["location"] == "/api/documents/TEST_FY2026/pdf#page=3"
        assert client.get("/api/documents/TEST_FY2026/page/99", follow_redirects=False).status_code == 404

    # a report stored before pages kept their PDF page: the map is read from the PDF once
    store = Store(tmp_path / "test.db")
    store.conn.execute("UPDATE pages SET pdf_page = NULL")
    store.conn.commit()
    store.close()
    with _client(tmp_path) as client:
        resp = client.get("/api/documents/TEST_FY2026/page/5", follow_redirects=False)
        assert resp.headers["location"].endswith("#page=5")
        assert all(p["pdf_page"] for p in client.get("/api/documents/TEST_FY2026/pages").json())
