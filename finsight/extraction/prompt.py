"""Prompt and output format shared by training, inference and evaluation.

Two versions:

1  the prompt v1 and v3 were trained with: Indian statements, 23 metrics, INR units.
2  for statements from any country: US GAAP and IFRS line items (cost of revenue,
   gross profit, operating income), any currency and scale, and an explicit rule
   to leave out a metric the statement has no line for rather than fill it with
   the figure of another line.

A model is used with the version it was trained with (PROMPT_VERSIONS).
"""

from __future__ import annotations

import json

from finsight.extraction.nse import METRICS
from finsight.extraction.units import all_units

SYSTEMS = {1: "You extract figures from Indian company financial statements. Reply with JSON only.",
           2: "You extract figures from company financial statements. Reply with JSON only."}

STATEMENT_NAMES = {
    1: {"profit_loss": "statement of profit and loss", "balance_sheet": "balance sheet",
        "cash_flow": "cash flow statement"},
    2: {"profit_loss": "income statement (statement of profit and loss, or of operations)",
        "balance_sheet": "balance sheet (statement of financial position)", "cash_flow": "cash flow statement"},
}
V2_ONLY = {"cost_of_revenue", "gross_profit", "operating_income"}
V1_UNITS = ["INR", "INR thousand", "INR lakh", "INR million", "INR crore"]

# Ollama model -> prompt version it was trained with; anything not listed uses version 1.
PROMPT_VERSIONS = {"finsight-extractor-v4": 2}
LATEST = 2


def version_for(model: str) -> int:
    return PROMPT_VERSIONS.get(model, 1)


def metrics_for(statement: str, version: int = LATEST) -> list[str]:
    return [m for m, (_, s) in METRICS.items() if s == statement and (version >= 2 or m not in V2_ONLY)]


def user_prompt(statement: str, table_text: str, version: int = LATEST) -> str:
    metrics = ", ".join(metrics_for(statement, version))
    if version == 1:
        return (
            f"Below is a {STATEMENT_NAMES[1][statement]}.\n\n{table_text}\n\n"
            f"Extract these metrics for every period column: {metrics}.\n"
            "Return JSON with keys: unit (one of INR, INR thousand, INR lakh, INR million, INR crore), "
            "columns (list of {period_end: YYYY-MM-DD, months: number of months, or null for a balance-sheet date}), "
            "values (metric -> list with one number per column, null if not shown). "
            "Copy each figure as printed: remove digit-group commas and write figures in brackets as negative numbers. "
            "Leave out metrics the statement does not show."
        )
    article = "an" if statement == "profit_loss" else "a"
    return (
        f"Below is {article} {STATEMENT_NAMES[2][statement]}.\n\n{table_text}\n\n"
        f"Extract these metrics for every period column: {metrics}.\n"
        "Return JSON with keys: unit (currency code and scale of the figures, for example INR crore, INR lakh, "
        "USD million, EUR thousand, GBP million, or the code alone for whole units), "
        "columns (list of {period_end: YYYY-MM-DD, months: number of months, or null for a balance-sheet date}), "
        "values (metric -> list with one number per column, null if not shown). "
        "Copy each figure as printed: remove digit-group commas and write figures in brackets as negative numbers. "
        "Report a metric only if the statement prints a line for it; leave out every other metric, "
        "and never report the figure of a different line under a metric's name."
    )


def output_schema(statement: str, version: int = LATEST) -> dict:
    """JSON schema of the reply, for decoders that can constrain output to a schema."""
    number = {"type": ["number", "null"]}
    return {
        "type": "object",
        "properties": {
            "unit": {"type": "string", "enum": V1_UNITS if version == 1 else all_units()},
            "columns": {"type": "array", "items": {
                "type": "object",
                "properties": {"period_end": {"type": "string"}, "months": {"type": ["integer", "null"]}},
                "required": ["period_end", "months"]}},
            "values": {"type": "object",
                       "properties": {m: {"type": "array", "items": number} for m in metrics_for(statement, version)}},
        },
        "required": ["unit", "columns", "values"],
    }


def target_json(target: dict) -> str:
    out = {"unit": target["unit"], "columns": target["columns"], "values": target["values"]}
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def messages(statement: str, table_text: str, target: dict | None = None, version: int = LATEST) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEMS[version]},
            {"role": "user", "content": user_prompt(statement, table_text, version)}]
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
