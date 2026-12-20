import pytest

from finsight.storage.db import Store
from finsight.validation.rules import Issue

COLS = [{"period_end": "2026-03-31", "months": 12}]


def _processed(path, doc_id, revenue):
    store = Store(path)
    store.replace_document(doc_id, "Acme", 2026, None, [{"page_no": 3, "printed_page": 1, "text": "page"}])
    store.add_statement(doc_id, "profit_loss", "consolidated", [3], {
        "unit": "INR crore", "columns": COLS, "values": {"revenue_from_operations": [revenue],
                                                         "other_income": [5.0]}}, "raw", "m",
        [Issue("total_income_is_sum", ("other_income",), "flagged")])
    store.close()


def test_import_document_copies_statements_facts_and_issues(tmp_path):
    main = Store(tmp_path / "main.db")
    _processed(tmp_path / "main.db", "OLD", 50.0)           # an earlier statement id to offset from
    _processed(tmp_path / "job.db", "ACME", 100.0)
    main.import_document(tmp_path / "job.db", "ACME")
    st = main.statements("ACME")
    assert len(st) == 1 and st[0]["id"] != main.statements("OLD")[0]["id"]
    assert main.page_texts("ACME")[0]["text"] == "page"
    assert [i["rule"] for i in main.issues("ACME")] == ["total_income_is_sum"]
    facts = {f["metric"]: f for f in main.facts("ACME", include_flagged=True)}
    assert facts["revenue_from_operations"]["value"] == pytest.approx(100.0)
    assert facts["other_income"]["flagged"]

    # importing again replaces the document instead of adding a second copy
    main.import_document(tmp_path / "job.db", "ACME")
    assert len(main.statements("ACME")) == 1
