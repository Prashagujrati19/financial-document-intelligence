"""Prompt and output format shared by training, inference and evaluation."""

from __future__ import annotations

import json

from finsight.extraction.nse import METRICS

SYSTEM = "You extract figures from Indian company financial statements. Reply with JSON only."

STATEMENT_NAMES = {
    "profit_loss": "statement of profit and loss",
    "balance_sheet": "balance sheet",
    "cash_flow": "cash flow statement",
}


def metrics_for(statement: str) -> list[str]:
    return [m for m, (_, s) in METRICS.items() if s == statement]


def user_prompt(statement: str, table_text: str) -> str:
    metrics = ", ".join(metrics_for(statement))
    return (
        f"Below is a {STATEMENT_NAMES[statement]}.\n\n{table_text}\n\n"
        f"Extract these metrics for every period column: {metrics}.\n"
        "Return JSON with keys: unit (one of INR, INR thousand, INR lakh, INR million, INR crore), "
        "columns (list of {period_end: YYYY-MM-DD, months: number of months, or null for a balance-sheet date}), "
        "values (metric -> list with one number per column, null if not shown). "
        "Copy each figure as printed: remove digit-group commas and write figures in brackets as negative numbers. "
        "Leave out metrics the statement does not show."
    )


def output_schema(statement: str) -> dict:
    """JSON schema of the reply, for decoders that can constrain output to a schema."""
    number = {"type": ["number", "null"]}
    return {
        "type": "object",
        "properties": {
            "unit": {"type": "string", "enum": ["INR", "INR thousand", "INR lakh", "INR million", "INR crore"]},
            "columns": {"type": "array", "items": {
                "type": "object",
                "properties": {"period_end": {"type": "string"}, "months": {"type": ["integer", "null"]}},
                "required": ["period_end", "months"]}},
            "values": {"type": "object",
                       "properties": {m: {"type": "array", "items": number} for m in metrics_for(statement)}},
        },
        "required": ["unit", "columns", "values"],
    }


def target_json(target: dict) -> str:
    out = {"unit": target["unit"], "columns": target["columns"], "values": target["values"]}
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def messages(statement: str, table_text: str, target: dict | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt(statement, table_text)}]
    if target is not None:
        msgs.append({"role": "assistant", "content": target_json(target)})
    return msgs


def parse_output(text: str) -> dict | None:
    """Parse model output; tolerate a fenced code block. None if not valid JSON."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        out = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None
