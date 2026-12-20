"""Annual report in, validated statement figures out.

    parse -> classify pages -> group statement pages -> extract -> validate -> store

The page classifier and the extractor are passed in, so the same pipeline runs
with the trained models, with other models for comparison, or with stand-ins in
tests. Progress is reported through a callback, which the API uses to keep the
job status current.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from finsight.extraction.blocks import apply_headings, statement_blocks
from finsight.extraction.prompt import messages, output_schema, parse_output, version_for
from finsight.parsing.pages import extract_pages
from finsight.storage.db import Store
from finsight.validation.rules import check_statement, normalise_signs

STAGES = ("parse", "classify", "extract", "store")


class Classifier(Protocol):
    def __call__(self, texts: list[str]) -> list[tuple[str, float]]: ...


class Extractor(Protocol):
    name: str

    def __call__(self, statement: str, text: str) -> str: ...


class OllamaExtractor:
    """Statement extraction with a model served by Ollama."""

    def __init__(self, model: str | None = None, schema: bool = False, num_ctx: int = 6144):
        from finsight.config import EXTRACTOR_MODEL
        model = model or EXTRACTOR_MODEL
        self.name, self.schema, self.num_ctx = model, schema, num_ctx

    def __call__(self, statement: str, text: str) -> str:
        import ollama
        version = version_for(self.name)
        resp = ollama.chat(model=self.name, messages=messages(statement, text, version=version),
                           format=output_schema(statement, version) if self.schema else "json", think=False,
                           options={"temperature": 0, "presence_penalty": 0, "repeat_penalty": 1.0,
                                    "num_ctx": self.num_ctx, "num_predict": 2048})
        return resp["message"]["content"]


def normalise_prediction(pred) -> dict | None:
    """The model output in the stored shape, or None if it has no figures at all.

    A small model sometimes writes a single figure where a list belongs, or a column
    that is not an object; those are coerced or dropped rather than failing the run.
    """
    if not isinstance(pred, dict) or not isinstance(pred.get("values"), dict):
        return None
    columns = [c for c in pred.get("columns") or [] if isinstance(c, dict)] if isinstance(pred.get("columns"), list) else []
    values = {str(m): (v if isinstance(v, list) else [v]) for m, v in pred["values"].items()}
    return {"unit": pred.get("unit") if isinstance(pred.get("unit"), str) else None,
            "columns": columns, "values": values}


@dataclass
class Result:
    doc_id: str
    pages: int
    statements: list[dict] = field(default_factory=list)
    seconds: dict = field(default_factory=dict)


def run(pdf_path: Path | str, doc_id: str, company: str, fiscal_year: int, store: Store,
        classifier: Classifier, extractor: Extractor,
        progress: Callable[[str, float, str], None] | None = None) -> Result:
    """Process one report and store the results; returns a summary."""
    report = progress or (lambda stage, fraction, message: None)
    timings = {}

    t = time.time()
    report("parse", 0.0, "reading PDF")
    pages = extract_pages(pdf_path, doc_id)
    timings["parse"] = time.time() - t

    t = time.time()
    report("classify", 0.0, f"classifying {len(pages)} pages")
    predictions = classifier([p.text for p in pages])
    texts = {p.page_no: p.text for p in pages}
    labels = apply_headings(texts, {p.page_no: label for p, (label, _) in zip(pages, predictions)})
    page_rows = [{"page_no": p.page_no, "printed_page": p.printed_page, "label": labels[p.page_no],
                  "confidence": conf, "text": p.text, "pdf_page": p.pdf_page} for p, (_, conf) in zip(pages, predictions)]
    store.replace_document(doc_id, company, fiscal_year, str(pdf_path), page_rows)
    timings["classify"] = time.time() - t

    blocks = statement_blocks(texts, labels)
    result = Result(doc_id=doc_id, pages=len(pages))

    t = time.time()
    for i, block in enumerate(blocks):
        report("extract", i / max(len(blocks), 1),
               f"{block.scope} {block.statement.replace('_', ' ')} (pages {block.page_nos[0]}-{block.page_nos[-1]})")
        text = "\n".join(texts[n] for n in block.page_nos)
        raw = extractor(block.statement, text)
        pred = normalise_prediction(parse_output(raw))
        valid = pred is not None
        if valid:
            pred["values"] = normalise_signs(block.statement, pred["values"])
        issues = check_statement(block.statement, pred["columns"], pred["values"]) if valid else []
        store.add_statement(doc_id, block.statement, block.scope, block.page_nos,
                            pred, raw, extractor.name, issues)
        result.statements.append({"statement": block.statement, "scope": block.scope, "pages": block.page_nos,
                                  "parsed": valid, "issues": [i.rule for i in issues]})
    timings["extract"] = time.time() - t

    report("store", 1.0, f"{len(blocks)} statements stored")
    result.seconds = timings
    return result


def revalidate(store: Store, doc_id: str) -> int:
    """Run the current validation rules again on a stored document's model outputs,
    without extracting again. Returns the number of issues found."""
    found = 0
    for row in store.raw_statements(doc_id):
        pred = normalise_prediction(parse_output(row["raw_output"] or ""))
        values = normalise_signs(row["statement"], pred["values"]) if pred else {}
        issues = check_statement(row["statement"], pred["columns"], values) if pred else []
        store.set_issues(row["id"], issues)
        found += len(issues)
    return found
