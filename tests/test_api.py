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
