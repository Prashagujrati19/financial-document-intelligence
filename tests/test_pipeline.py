import json

import pymupdf

from finsight.extraction.blocks import statement_blocks
from finsight.pipeline import normalise_prediction, revalidate, run
from finsight.storage.db import Store

PAGES = [
    "Annual Report 2025-26\nChairman's message\nA year of growth for the company.",
    "Standalone Balance Sheet as at 31st March, 2026\nTotal assets 1,000.00\nTotal equity 600.00",
    "Standalone Statement of Profit and Loss\nRevenue from operations 900.00\nProfit before tax 120.00",
    "Standalone Statement of Profit and Loss (continued)\nEarnings per share 12.00",
    "Consolidated Balance Sheet as at 31st March, 2026\nTotal assets 1,500.00",
]


def _pdf(path):
    doc = pymupdf.open()
    for i, text in enumerate(PAGES, start=1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((60, 80), text, fontsize=10)
        page.insert_text((290, 820), str(i), fontsize=9)
    doc.save(path)
    doc.close()


def fake_classifier(texts):
    out = []
    for t in texts:
        head = t.split("\n")[0].lower()
        label = ("balance_sheet" if "balance sheet" in head else "profit_loss" if "profit and loss" in head
                 else "other")
        out.append((label, 0.99))
    return out


class FakeExtractor:
    name = "fake"

    def __call__(self, statement, text):
        if statement == "balance_sheet" and "Consolidated" in text:
            return "not json"
        if statement == "balance_sheet":
            # total assets != equity + liabilities: the balance-sheet identity must flag it
            return json.dumps({"unit": "INR crore", "columns": [{"period_end": "2026-03-31", "months": None}],
                               "values": {"total_assets": [1000.0], "total_equity": [600.0],
                                          "total_liabilities": [300.0], "inventories": [50.0]}})
        return json.dumps({"unit": "INR crore", "columns": [{"period_end": "2026-03-31", "months": 12}],
                           "values": {"revenue_from_operations": 900.0, "profit_before_tax": [120.0]}})


def test_statement_blocks_merge_consecutive_pages_and_read_scope():
    texts = dict(enumerate(PAGES, start=1))
    labels = dict(zip(range(1, 6), ["other", "balance_sheet", "profit_loss", "profit_loss", "balance_sheet"]))
    blocks = statement_blocks(texts, labels)
    assert [(b.statement, b.scope, b.page_nos) for b in blocks] == [
        ("balance_sheet", "standalone", [2]), ("profit_loss", "standalone", [3, 4]),
        ("balance_sheet", "consolidated", [5])]


def test_normalise_prediction_coerces_scalars_and_rejects_non_objects():
    assert normalise_prediction("x") is None
    assert normalise_prediction({"unit": "INR crore", "columns": [{"period_end": "2026-03-31"}, "junk"],
                                 "values": {"a": 1.0}}) == {
        "unit": "INR crore", "columns": [{"period_end": "2026-03-31"}], "values": {"a": [1.0]}}


def test_pipeline_end_to_end(tmp_path):
    pdf = tmp_path / "report.pdf"
    _pdf(pdf)
    store = Store(":memory:")
    stages = []
    result = run(pdf, "TEST_FY2026", "Test Ltd", 2026, store, fake_classifier, FakeExtractor(),
                 progress=lambda stage, fraction, message: stages.append(stage))

    assert result.pages == 5
    assert [s["statement"] for s in result.statements] == ["balance_sheet", "profit_loss", "balance_sheet"]
    assert [s["parsed"] for s in result.statements] == [True, True, False]
    assert stages[0] == "parse" and stages[-1] == "store"

    facts = store.facts("TEST_FY2026", include_flagged=True)
    by_metric = {f["metric"]: f for f in facts}
    assert by_metric["revenue_from_operations"]["value"] == 900.0
    assert by_metric["revenue_from_operations"]["value_inr"] == 900.0 * 1e7
    assert by_metric["revenue_from_operations"]["months"] == 12
    # the balance-sheet identity fails: the figures it names are flagged and left out of analysis
    assert by_metric["total_assets"]["flagged"] == 1 and by_metric["inventories"]["flagged"] == 0
    clean = {f["metric"] for f in store.facts("TEST_FY2026")}
    assert "total_assets" not in clean and "inventories" in clean
    assert any(i["rule"] for i in store.issues("TEST_FY2026"))

    # running the same document again replaces it rather than duplicating it
    run(pdf, "TEST_FY2026", "Test Ltd", 2026, store, fake_classifier, FakeExtractor())
    assert len(store.facts("TEST_FY2026", include_flagged=True)) == len(facts)
    assert len(store.documents()) == 1


def test_job_status_updates():
    store = Store(":memory:")
    store.create_job("j1")
    store.update_job("j1", status="running", stage="extract", progress=0.5, message="balance sheet")
    job = store.job("j1")
    assert (job["status"], job["stage"], job["progress"]) == ("running", "extract", 0.5)
    try:
        store.update_job("j1", bogus=1)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown fields must be rejected")


def test_revalidate_reapplies_rules_to_stored_outputs(tmp_path):
    pdf = tmp_path / "report.pdf"
    _pdf(pdf)
    store = Store(":memory:")
    run(pdf, "TEST_FY2026", "Test Ltd", 2026, store, fake_classifier, FakeExtractor())
    before = store.issues("TEST_FY2026")
    # wipe the stored issues, as if the document had been processed with no rules
    for row in store.raw_statements("TEST_FY2026"):
        store.set_issues(row["id"], [])
    assert store.issues("TEST_FY2026") == [] and all(not f["flagged"] for f in store.facts("TEST_FY2026", True))
    assert revalidate(store, "TEST_FY2026") == len(before)
    assert store.issues("TEST_FY2026") == before
    assert {f["metric"] for f in store.facts("TEST_FY2026", True) if f["flagged"]} >= {"total_assets"}
