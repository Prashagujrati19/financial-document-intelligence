import sys
import types

from finsight.chat import Chat, unsupported_numbers
from finsight.retrieval.index import Chunk
from finsight.storage.db import Store


def test_numbers_not_in_any_source_are_reported():
    sources = ["Revenue from operations 1,97,793 crore", "net margin 9.4%"]
    text = "Revenue was 197,793 crore [1] and the margin 9.4% [2] in FY2026; debt totals 70,003 crore."
    assert unsupported_numbers(text, sources, {2026}) == ["70,003"]


class FakeIndex:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k, doc_ids=None):
        return [c for c in self.chunks if doc_ids is None or c.doc_id in doc_ids][:k]


def test_answer_keeps_only_citations_of_given_sources(monkeypatch):
    store = Store(":memory:")
    store.replace_document("ACME_FY2026", "Acme", 2026, None,
                           [{"page_no": 7, "printed_page": 5, "text": "Tractor sales rose to 4,24,641 units."}])
    chat = Chat(store)
    chat.index = lambda: FakeIndex([Chunk(0, "ACME_FY2026", 7, 5, "Tractor sales rose to 4,24,641 units.")])
    reply = "Acme sold 4,24,641 tractors [1] [9].\n\n[1]"
    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(
        chat=lambda **kw: {"message": {"content": reply}}))
    ans = chat.ask("How many tractors did Acme sell?", company="Acme")
    assert ans.text == "Acme sold 4,24,641 tractors [1]."
    assert [(c.n, c.doc_id, c.printed_page) for c in ans.citations] == [(1, "ACME_FY2026", 5)]
    assert ans.unsupported == []


def test_page_text_is_stored_with_the_pages():
    store = Store(":memory:")
    store.replace_document("D", "Acme", 2026, None, [{"page_no": 1, "printed_page": None, "text": "hello"}])
    assert store.page_texts("D")[0]["text"] == "hello"


def test_streamed_answer_ends_with_the_checked_answer(monkeypatch):
    store = Store(":memory:")
    store.replace_document("ACME_FY2026", "Acme", 2026, None,
                           [{"page_no": 7, "printed_page": 5, "text": "Tractor sales rose to 4,24,641 units."}])
    store.replace_document("OTHER_FY2026", "Other", 2026, None,
                           [{"page_no": 1, "printed_page": 1, "text": "Other text."}])
    chat = Chat(store)
    chat.index = lambda: FakeIndex([Chunk(0, "OTHER_FY2026", 1, 1, "Other text."),
                                    Chunk(1, "ACME_FY2026", 7, 5, "Tractor sales rose to 4,24,641 units.")])
    pieces = ["Acme sold ", "4,24,641 tractors [1] [4]", "."]
    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(
        chat=lambda **kw: iter({"message": {"content": p}} for p in pieces)))
    events = list(chat.stream("How many tractors?", doc_id="ACME_FY2026"))
    assert [e["event"] for e in events] == ["sources", "token", "token", "token", "answer"]
    assert [s["doc_id"] for s in events[0]["sources"]] == ["ACME_FY2026"]
    assert events[-1]["text"] == "Acme sold 4,24,641 tractors [1]."
    assert events[-1]["citations"][0]["printed_page"] == 5
