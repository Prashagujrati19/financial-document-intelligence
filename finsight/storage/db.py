"""SQLite store for processed reports.

One database file holds every processed report: its pages and their predicted
types, the extracted statements with the raw model output, one row per figure,
the validation issues, and the status of each processing job. Figures named in a
validation issue are stored with flagged = 1 and are left out of analysis.

Each figure is kept as printed (value), in whole units of its currency (amount,
with currency), and, for rupee statements, in rupees (value_inr).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from finsight.extraction.units import parse_unit

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    company      TEXT NOT NULL,
    fiscal_year  INTEGER NOT NULL,
    source_path  TEXT,
    n_pages      INTEGER,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pages (
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    page_no       INTEGER NOT NULL,
    printed_page  INTEGER,
    label         TEXT,
    confidence    REAL,
    text          TEXT,
    pdf_page      INTEGER,                -- page of the PDF file (a spread holds two printed pages)
    PRIMARY KEY (doc_id, page_no)
);
CREATE TABLE IF NOT EXISTS statements (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    statement   TEXT NOT NULL,
    scope       TEXT NOT NULL,
    page_nos    TEXT NOT NULL,
    unit        TEXT,
    columns     TEXT,
    model       TEXT,
    raw_output  TEXT,
    parsed      INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS facts (
    statement_id  INTEGER NOT NULL REFERENCES statements(id) ON DELETE CASCADE,
    metric        TEXT NOT NULL,
    column_index  INTEGER NOT NULL,
    period_end    TEXT,
    months        INTEGER,
    value         REAL NOT NULL,
    value_inr     REAL,
    flagged       INTEGER NOT NULL DEFAULT 0,
    amount        REAL,
    currency      TEXT
);
CREATE TABLE IF NOT EXISTS issues (
    statement_id  INTEGER NOT NULL REFERENCES statements(id) ON DELETE CASCADE,
    rule          TEXT NOT NULL,
    metrics       TEXT NOT NULL,
    message       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id      TEXT PRIMARY KEY,
    doc_id      TEXT,
    status      TEXT NOT NULL,          -- queued / running / done / failed
    stage       TEXT,
    progress    REAL NOT NULL DEFAULT 0,
    message     TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS facts_by_metric ON facts(metric, period_end);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            # readers (the API) are not blocked while a job writes
            self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Databases written before figures carried their currency or pages their text and PDF page."""
        page_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(pages)")}
        if "text" not in page_cols:
            with self.conn:
                self.conn.execute("ALTER TABLE pages ADD COLUMN text TEXT")
        if "pdf_page" not in page_cols:
            with self.conn:
                self.conn.execute("ALTER TABLE pages ADD COLUMN pdf_page INTEGER")
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(facts)")}
        if "amount" not in cols:
            with self.conn:
                self.conn.execute("ALTER TABLE facts ADD COLUMN amount REAL")
                self.conn.execute("ALTER TABLE facts ADD COLUMN currency TEXT")
                self.conn.execute("UPDATE facts SET amount = value_inr, currency = 'INR' WHERE value_inr IS NOT NULL")

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ documents
    def replace_document(self, doc_id: str, company: str, fiscal_year: int,
                         source_path: str | None, pages: list[dict]) -> None:
        """Insert a document and its pages, removing any earlier run of the same document."""
        with self.conn:
            self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self.conn.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                              (doc_id, company, fiscal_year, source_path, len(pages), _now()))
            self.conn.executemany(
                "INSERT INTO pages (doc_id, page_no, printed_page, label, confidence, text, pdf_page) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(doc_id, p["page_no"], p.get("printed_page"), p.get("label"), p.get("confidence"), p.get("text"),
                  p.get("pdf_page")) for p in pages])

    def add_statement(self, doc_id: str, statement: str, scope: str, page_nos: list[int],
                      prediction: dict | None, raw_output: str, model: str, issues: list) -> int:
        unit = prediction.get("unit") if prediction else None
        columns = prediction.get("columns") if prediction else None
        flagged = {m for issue in issues for m in issue.metrics}
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO statements (doc_id, statement, scope, page_nos, unit, columns, model, raw_output, parsed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (doc_id, statement, scope, json.dumps(page_nos), unit, json.dumps(columns), model, raw_output,
                 int(prediction is not None)))
            sid = cur.lastrowid
            currency, scale = parse_unit(unit) if isinstance(unit, str) and parse_unit(unit) else (None, None)
            rows = []
            values = prediction.get("values") if prediction else None
            for metric, vals in (values or {}).items():
                for i, v in enumerate(vals if isinstance(vals, list) else [vals]):
                    if not isinstance(v, (int, float)) or isinstance(v, bool):
                        continue
                    col = columns[i] if isinstance(columns, list) and i < len(columns) and isinstance(columns[i], dict) else {}
                    amount = float(v) * scale if scale else None
                    rows.append((sid, metric, i, col.get("period_end"), col.get("months"), float(v),
                                 amount if currency == "INR" else None, int(metric in flagged), amount, currency))
            self.conn.executemany(
                "INSERT INTO facts (statement_id, metric, column_index, period_end, months, value, value_inr, flagged, "
                "amount, currency) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            self.conn.executemany("INSERT INTO issues VALUES (?, ?, ?, ?)",
                                  [(sid, i.rule, json.dumps(list(i.metrics)), i.message) for i in issues])
        return sid

    def raw_statements(self, doc_id: str) -> list[dict]:
        sql = "SELECT id, statement, raw_output FROM statements WHERE doc_id = ? ORDER BY id"
        return [dict(r) for r in self.conn.execute(sql, (doc_id,))]

    def set_issues(self, statement_id: int, issues: list) -> None:
        """Replace a statement's validation issues and the flags on its figures."""
        flagged = sorted({m for issue in issues for m in issue.metrics})
        with self.conn:
            self.conn.execute("DELETE FROM issues WHERE statement_id = ?", (statement_id,))
            self.conn.executemany("INSERT INTO issues VALUES (?, ?, ?, ?)",
                                  [(statement_id, i.rule, json.dumps(list(i.metrics)), i.message) for i in issues])
            self.conn.execute("UPDATE facts SET flagged = 0 WHERE statement_id = ?", (statement_id,))
            self.conn.executemany("UPDATE facts SET flagged = 1 WHERE statement_id = ? AND metric = ?",
                                  [(statement_id, m) for m in flagged])

    def facts(self, doc_id: str, include_flagged: bool = False) -> list[dict]:
        """Every stored figure of a document, with the pages of the statement it was read from."""
        sql = ("SELECT s.id AS statement_id, s.statement, s.scope, s.unit, s.page_nos, f.metric, f.column_index, f.period_end, "
               "f.months, f.value, f.value_inr, f.amount, f.currency, f.flagged FROM facts f JOIN statements s ON s.id = f.statement_id "
               "WHERE s.doc_id = ?" + ("" if include_flagged else " AND f.flagged = 0") +
               " ORDER BY s.id, f.metric, f.column_index")
        return [dict(r) | {"page_nos": json.loads(r["page_nos"])} for r in self.conn.execute(sql, (doc_id,))]

    def issues(self, doc_id: str) -> list[dict]:
        sql = ("SELECT s.statement, s.scope, i.rule, i.metrics, i.message FROM issues i "
               "JOIN statements s ON s.id = i.statement_id WHERE s.doc_id = ?")
        return [dict(r) | {"metrics": json.loads(r["metrics"])} for r in self.conn.execute(sql, (doc_id,))]

    def documents(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM documents ORDER BY created_at DESC")]

    def document(self, doc_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def pages(self, doc_id: str) -> list[dict]:
        sql = "SELECT page_no, printed_page, label, confidence, pdf_page FROM pages WHERE doc_id = ? ORDER BY page_no"
        return [dict(r) for r in self.conn.execute(sql, (doc_id,))]

    def set_pdf_pages(self, doc_id: str, pdf_pages: list[int]) -> None:
        """The PDF page of each of a document's pages, in page order (for reports stored before
        pages kept it)."""
        with self.conn:
            self.conn.executemany("UPDATE pages SET pdf_page = ? WHERE doc_id = ? AND page_no = ?",
                                  [(p, doc_id, n) for n, p in enumerate(pdf_pages, start=1)])

    def page_texts(self, doc_id: str) -> list[dict]:
        """Page text for retrieval; empty text for reports stored before pages kept it."""
        sql = "SELECT doc_id, page_no, printed_page, COALESCE(text, '') AS text FROM pages WHERE doc_id = ? ORDER BY page_no"
        return [dict(r) for r in self.conn.execute(sql, (doc_id,))]

    def statements(self, doc_id: str) -> list[dict]:
        sql = ("SELECT id, statement, scope, page_nos, unit, columns, model, parsed FROM statements "
               "WHERE doc_id = ? ORDER BY id")
        return [dict(r) | {"page_nos": json.loads(r["page_nos"]), "columns": json.loads(r["columns"]),
                           "parsed": bool(r["parsed"])} for r in self.conn.execute(sql, (doc_id,))]

    # ------------------------------------------------------------------ jobs
    def import_document(self, other: Path | str, doc_id: str) -> None:
        """Copy one processed document from another database file into this one, replacing any
        earlier copy. Used when a report is processed in another container (deploy/modal_app.py)
        so that only one process writes to the main database."""
        tables = {t: [r["name"] for r in self.conn.execute(f"PRAGMA table_info({t})")]
                  for t in ("documents", "pages", "statements", "facts", "issues")}
        self.conn.execute("ATTACH DATABASE ? AS other", (str(other),))
        try:
            with self.conn:
                self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                for t in ("documents", "pages"):
                    cols = ", ".join(c for c in tables[t] if c in self._columns("other", t))
                    self.conn.execute(f"INSERT INTO {t} ({cols}) SELECT {cols} FROM other.{t} WHERE doc_id = ?",
                                      (doc_id,))
                offset = self.conn.execute("SELECT COALESCE(MAX(id), 0) FROM statements").fetchone()[0]
                cols = [c for c in tables["statements"] if c != "id"]
                self.conn.execute(
                    f"INSERT INTO statements (id, {', '.join(cols)}) SELECT id + ?, {', '.join(cols)} "
                    "FROM other.statements WHERE doc_id = ?", (offset, doc_id))
                for t in ("facts", "issues"):
                    cols = [c for c in tables[t] if c != "statement_id"]
                    self.conn.execute(
                        f"INSERT INTO {t} (statement_id, {', '.join(cols)}) SELECT statement_id + ?, "
                        f"{', '.join(cols)} FROM other.{t} WHERE statement_id IN "
                        "(SELECT id FROM other.statements WHERE doc_id = ?)", (offset, doc_id))
        finally:
            self.conn.execute("DETACH DATABASE other")

    def _columns(self, schema: str, table: str) -> set[str]:
        return {r["name"] for r in self.conn.execute(f"PRAGMA {schema}.table_info({table})")}

    def create_job(self, job_id: str, doc_id: str | None = None) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO jobs VALUES (?, ?, 'queued', NULL, 0, NULL, ?, ?)",
                              (job_id, doc_id, _now(), _now()))

    def update_job(self, job_id: str, **fields) -> None:
        allowed = {"doc_id", "status", "stage", "progress", "message"}
        if not fields or not set(fields) <= allowed:
            raise ValueError(f"unknown job fields: {set(fields) - allowed}")
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.conn:
            self.conn.execute(f"UPDATE jobs SET {sets}, updated_at = ? WHERE job_id = ?",
                              (*fields.values(), _now(), job_id))

    def job(self, job_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def jobs(self, limit: int = 20) -> list[dict]:
        """The most recent jobs, newest first."""
        rows = self.conn.execute("SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def interrupt_jobs(self) -> int:
        """Mark jobs left queued or running by a stopped server as failed. Returns how many."""
        with self.conn:
            cur = self.conn.execute("UPDATE jobs SET status = 'failed', message = 'interrupted: the server stopped', "
                                    "updated_at = ? WHERE status IN ('queued', 'running')", (_now(),))
        return cur.rowcount
