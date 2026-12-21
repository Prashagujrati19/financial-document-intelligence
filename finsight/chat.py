"""Questions about processed reports, answered with page citations.

    chat = Chat(store)
    ans = chat.ask("What did Mahindra say about its farm equipment business?", company="Mahindra & Mahindra")
    ans.text        -> "... grew tractor volumes ... [2]."
    ans.citations   -> [Citation(n=2, doc_id="MM_FY2026", page_no=57, printed_page=55, ...)]

Retrieval is the hybrid BM25 + embedding index over the reports' pages
(finsight/retrieval/index.py), limited to the company asked about. The company's
validated figures are added as sources too, each with the page it was read from,
so a question about a number is answered from a checked figure rather than from
a passage. A local model (Ollama) writes the answer and cites the numbered
sources; citations to sources that were not given are removed, and any number in
the answer that appears in none of the sources is reported as unsupported, and an amount stated
in a different unit from the sources that hold it (crore for a figure printed in millions) is
reported as a unit mismatch.

Embeddings are cached per report in data/processed/vectors, so the index is built
once and a new report only adds its own pages.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

from finsight.config import PAGES_DIR, PROCESSED, ROOT
from finsight.retrieval.index import DEFAULT_EMBEDDER, Chunk, HybridIndex, chunk_pages, load_pages
from finsight.storage.db import Store

MODEL = os.environ.get("FINSIGHT_CHAT_MODEL", "qwen3.5:2b")
# the embedder fine-tuned for financial filings (scripts/finetune_embedder.py), when downloaded
TUNED_EMBEDDER = ROOT / "checkpoints" / "bge-small-finsight"
EMBEDDER = str(TUNED_EMBEDDER) if TUNED_EMBEDDER.exists() else DEFAULT_EMBEDDER
VECTORS = PROCESSED / "vectors"
TOP_K = 6
OPTIONS = {"temperature": 0, "num_predict": 400, "num_ctx": 8192}
FIGURE_YEARS = 2       # latest years of figures given for a numeric question that names no year
FIGURE_METRICS = ["revenue", "net_profit", "profit_before_tax", "total_assets", "total_equity",
                  "operating_cash_flow", "capex", "cash", "borrowings_non_current", "borrowings_current"]
RATIO_METRICS = ["revenue_growth", "net_margin", "ebitda_margin", "roe", "roce", "debt_to_equity", "current_ratio"]
NUMBER = re.compile(r"(?<![A-Za-z\d])\d[\d,]*(?:\.\d+)?")
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

PROMPT = """You answer questions about company annual reports using only the numbered sources below.
Cite the source of every fact with its number in square brackets, like [2] or [1, 3].
Quote figures exactly as the sources give them, with their unit, and say whether a figure is
consolidated or standalone. If the sources do not answer the question, say that the reports
processed do not cover it. Do not comment on the dates of the reports. Answer in at most five
sentences of plain prose.

{sources}

Question: {question}"""


@dataclass
class Citation:
    n: int
    kind: str                 # "page" or "figure"
    doc_id: str
    page_no: int
    printed_page: int | None
    text: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)   # the sources the answer cites
    sources: list[Citation] = field(default_factory=list)     # every source the model was given
    unsupported: list[str] = field(default_factory=list)      # numbers found in no source
    model: str = ""
    unit_mismatch: list[str] = field(default_factory=list)   # amounts given in another unit than the source's

    def as_dict(self) -> dict:
        return asdict(self)


def _digits(s: str) -> str:
    """A number reduced to its digits and decimal part: 1,83,266 and 183,266 compare equal."""
    s = s.replace(",", "")
    return s.rstrip("0").rstrip(".") if "." in s else s


def fiscal_years(question: str) -> set[int]:
    """Fiscal years a question names: FY2025, FY25, 2024-25 (FY2025) or a bare 2025."""
    span = re.compile(r"\b(20\d\d)\s*[-/–]\s*(\d\d)\b")
    out = {int(a[:2] + b) for a, b in span.findall(question)}
    question = span.sub(" ", question)
    out |= {int(y) for y in re.findall(r"\b(?:FY\s*)?(20\d\d)\b", question, re.I)}
    out |= {2000 + int(y) for y in re.findall(r"\bFY\s*(\d\d)\b", question, re.I)}
    return out


def unsupported_numbers(answer: str, sources: list[str], years: set[int] = frozenset()) -> list[str]:
    """Numbers in the answer that appear in none of the sources. Source numbers [n] and years
    are not checked; one-digit numbers are too common to mean anything."""
    given = {_digits(n) for s in sources for n in NUMBER.findall(s)} | {str(y) for y in years}
    text = CITE.sub("", answer)
    out = []
    for n in NUMBER.findall(text):
        n = n.rstrip(".,")
        if len(n.replace(",", "").replace(".", "")) < 2:
            continue
        if _digits(n) not in given and n not in out:
            out.append(n)
    return out


UNITS = {"crore": "crore", "crores": "crore", "cr": "crore", "million": "million", "millions": "million",
         "mn": "million", "lakh": "lakh", "lakhs": "lakh", "billion": "billion", "bn": "billion"}
STATED = re.compile(r"(?<![A-Za-z\d])(\d[\d,]*(?:\.\d+)?)\s*(crores?|cr|millions?|mn|lakhs?|billion|bn)\b", re.I)
UNIT_WORD = re.compile(r"\b(crores?|millions?|lakhs?|billion)\b", re.I)


def source_unit(text: str) -> str | None:
    """The one unit of amounts a source uses, or None when it names none or several."""
    found = {UNITS[w.lower()] for w in UNIT_WORD.findall(text)}
    return found.pop() if len(found) == 1 else None


def unit_mismatches(answer: str, sources: list[str], units: list[str | None] | None = None) -> list[str]:
    """Amounts the answer states in one unit that every source holding the number gives in
    another: "1,418,582 crore" read from a page whose amounts are in INR million is ten times
    too large. `units` gives each source's unit when its text alone does not (a passage cut from
    below the page's "amounts in INR million" line); a source of unknown unit is given the
    benefit of the doubt."""
    units_of = units if units is not None else [source_unit(s) for s in sources]
    out = []
    for number, word in STATED.findall(CITE.sub("", answer)):
        said = UNITS[word.lower()]
        held = {u for s, u in zip(sources, units_of) if _digits(number) in {_digits(n) for n in NUMBER.findall(s)}}
        units = held
        if held and None not in units and said not in units:
            note = f"{number} {word} (the source gives it in {' or '.join(sorted(units))})"
            if note not in out:
                out.append(note)
    return out


class Chat:
    def __init__(self, store: Store, embedder: str = EMBEDDER, model: str = MODEL,
                 vectors_dir: Path = VECTORS, pages_dir: Path = PAGES_DIR):
        self.store, self.embedder, self.model = store, embedder, model
        self.vectors_dir, self.pages_dir = vectors_dir, pages_dir
        self._index: HybridIndex | None = None
        self._docs: tuple[str, ...] = ()

    # ------------------------------------------------------------------ index
    def _pages(self, doc_id: str) -> list[dict]:
        pages = self.store.page_texts(doc_id)
        if any(p["text"] for p in pages):
            return pages
        return load_pages(self.pages_dir, [doc_id])   # reports stored before pages kept their text

    def _vectors(self, doc_id: str, chunks: list[Chunk], model) -> np.ndarray:
        path = self.vectors_dir / f"{doc_id}.{Path(self.embedder).name}.npy"
        if path.exists():
            v = np.load(path)
            if len(v) == len(chunks):
                return v
        v = model.encode([c.text for c in chunks], batch_size=64, normalize_embeddings=True,
                         show_progress_bar=False, convert_to_numpy=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, v)
        return v

    def index(self) -> HybridIndex:
        """The index over every stored report, rebuilt when a report is added or replaced."""
        docs = tuple(sorted(f"{d['doc_id']}:{d['created_at']}" for d in self.store.documents()))
        if self._index is not None and docs == self._docs:
            return self._index
        from sentence_transformers import SentenceTransformer

        model = self._index.model if self._index is not None else SentenceTransformer(self.embedder)
        chunks, vectors = [], []
        for key in docs:
            doc_id = key.split(":", 1)[0]
            mine = chunk_pages(self._pages(doc_id))
            if not mine:
                continue
            vectors.append(self._vectors(doc_id, mine, model))
            for c in mine:
                c.chunk_id = len(chunks)
                chunks.append(c)
        if not chunks:
            raise LookupError("no report text to search; process a report first")
        # the embedder is loaded once and reused when a report is added
        self._index = HybridIndex(chunks, self.embedder, vectors=np.concatenate(vectors), model=model)
        self._docs = docs
        return self._index

    # ------------------------------------------------------------------ sources
    def _figures(self, company: str, doc_pages: dict, years: int = FIGURE_YEARS,
                 only: set[str] | None = None, asked: set[int] = frozenset()) -> list[Citation]:
        """The company's validated figures for its latest years, one source per statement page
        (consolidated first), then the ratios computed from them. With `only`, just the figures
        read from those documents."""
        from finsight.analysis.reports import analyse
        from finsight.report.charts import fmt
        from finsight.report.money import for_currency, using

        out = []
        for scope in ("consolidated", "standalone"):
            rows = sorted((y for y in analyse(self.store, scope=scope) if y.company == company and y.figures
                           and (only is None or any(s.doc_id in only for s in y.sources.values()))),
                          key=lambda y: y.fiscal_year)
            named = [y for y in rows if y.fiscal_year in asked]
            rows = named or rows[-years:]       # the years the question names, else the latest
            for y in reversed(rows):
                money = for_currency(y.currency)
                with using(money):
                    pages: dict[tuple[str, int], list[str]] = {}
                    for m in FIGURE_METRICS:
                        if y.figures.get(m) is None:
                            continue
                        src = y.sources[m]
                        if only is not None and src.doc_id not in only:
                            continue
                        pages.setdefault((src.doc_id, src.page_nos[0]), []).append(
                            f"{m.replace('_', ' ')} {money.amount(y.figures[m])}")
                    head = f"{company}, FY{y.fiscal_year}, {scope} statements"
                    for (doc_id, page), items in pages.items():
                        out.append(Citation(0, "figure", doc_id, page, doc_pages.get(doc_id, {}).get(page),
                                            f"{head}: " + "; ".join(items)))
                    ratios = [f"{r.replace('_', ' ')} "
                              f"{fmt(y.ratios[r], 'x' if r in ('debt_to_equity', 'current_ratio') else 'pct')}"
                              for r in RATIO_METRICS if y.ratios.get(r) is not None]
                    if ratios and pages:
                        doc_id, page = next(iter(pages))
                        out.append(Citation(0, "figure", doc_id, page, doc_pages.get(doc_id, {}).get(page),
                                            f"{head}, ratios computed by FinSight: " + "; ".join(ratios)))
        return out

    def sources(self, question: str, company: str | None = None, k: int = TOP_K,
                doc_id: str | None = None) -> list[Citation]:
        docs = [d for d in self.store.documents()
                if (company is None or d["company"] == company) and (doc_id is None or d["doc_id"] == doc_id)]
        if (company is not None or doc_id is not None) and not docs:
            raise LookupError(f"no reports for {doc_id or company!r}")
        if doc_id is not None:
            company = docs[0]["company"]
        index = self.index()
        found = index.search(question, k=k, doc_ids={d["doc_id"] for d in docs})
        out = [Citation(0, "page", c.doc_id, c.page_no, c.printed_page, c.text) for c in found]
        if company is not None and re.search(r"\d|revenue|profit|margin|sales|debt|cash|asset|equity|growth|"
                                             r"return|ratio|borrow|income|earn", question, re.I):
            doc_pages = {d["doc_id"]: {p["page_no"]: p["printed_page"] for p in self.store.pages(d["doc_id"])}
                         for d in docs}
            out = self._figures(company, doc_pages, only={doc_id} if doc_id else None,
                                asked=fiscal_years(question)) + out
        for i, c in enumerate(out, 1):
            c.n = i
        return out

    # ------------------------------------------------------------------ units
    def _unit(self, c: Citation) -> str | None:
        """The unit of a source's amounts: from its own text, else its whole page, else the
        unit the extractor read for the report's statements."""
        unit = source_unit(c.text)
        if unit or c.kind == "figure":
            return unit
        page = next((p["text"] for p in self._pages(c.doc_id) if p["page_no"] == c.page_no), "")
        unit = source_unit(page)
        if unit:
            return unit
        found = {source_unit(s["unit"] or "") for s in self.store.statements(c.doc_id)} - {None}
        return found.pop() if len(found) == 1 else None

    # ------------------------------------------------------------------ answer
    def _messages(self, question: str, given: list[Citation]) -> list[dict]:
        block = "\n\n".join(f"[{c.n}] ({c.doc_id.replace('_', ' ')}, page {c.printed_page or c.page_no}) {c.text}"
                            for c in given)
        return [{"role": "user", "content": PROMPT.format(sources=block, question=question)}]

    def _finish(self, text: str, given: list[Citation]) -> Answer:
        """Drop citations of sources that were not given and check the answer's numbers."""
        text = text.strip()
        by_n = {c.n: c for c in given}

        def keep(m: re.Match) -> str:
            ns = [int(x) for x in m.group(1).split(",") if int(x) in by_n]
            return f"[{', '.join(map(str, ns))}]" if ns else ""
        text = re.sub(r"\s+([.,;])", r"\1", CITE.sub(keep, text))
        text = re.sub(r"\n\s*(\[[\d, ]+\]\s*)+$", "", text).strip()   # a citation left on its own line
        cited = sorted({int(x) for m in CITE.finditer(text) for x in m.group(1).split(",")})
        docs = self.store.documents()
        years = {d["fiscal_year"] for d in docs} | {d["fiscal_year"] - 1 for d in docs}
        return Answer(text, [by_n[n] for n in cited], given,
                      unsupported_numbers(text, [c.text for c in given], years), self.model,
                      unit_mismatches(text, [c.text for c in given], [self._unit(c) for c in given]))

    def ask(self, question: str, company: str | None = None, k: int = TOP_K,
            doc_id: str | None = None) -> Answer:
        import ollama

        given = self.sources(question, company, k, doc_id)
        resp = ollama.chat(model=self.model, think=False, messages=self._messages(question, given), options=OPTIONS)
        return self._finish(resp["message"]["content"], given)

    def stream(self, question: str, company: str | None = None, k: int = TOP_K,
               doc_id: str | None = None) -> Iterator[dict]:
        """The answer as events: the sources first, then the text as the model writes it,
        then the checked answer (the same as ask returns)."""
        import ollama

        given = self.sources(question, company, k, doc_id)
        yield {"event": "sources", "sources": [asdict(c) for c in given]}
        parts = []
        for chunk in ollama.chat(model=self.model, think=False, messages=self._messages(question, given),
                                 options=OPTIONS, stream=True):
            piece = chunk["message"]["content"]
            if piece:
                parts.append(piece)
                yield {"event": "token", "text": piece}
        yield {"event": "answer"} | self._finish("".join(parts), given).as_dict()
