"""Currencies and scales of printed statement figures.

A unit is written as a currency code and a scale, as the model returns it:
"INR crore", "USD million", "EUR thousand", "GBP" (no scale: whole currency units).
"""

from __future__ import annotations

SCALES = {"": 1.0, "thousand": 1e3, "lakh": 1e5, "million": 1e6, "crore": 1e7, "billion": 1e9}
CURRENCIES = ["INR", "USD", "EUR", "GBP", "RUB", "CHF", "SEK", "NOK", "DKK", "PLN", "CZK", "HUF", "RON",
              "BGN", "UAH", "JPY", "CNY", "HKD", "CAD", "AUD", "ZAR", "BRL", "ISK", "TRY", "KZT"]
# Scales used with each currency; lakh and crore are Indian only.
INDIAN_SCALES = ["", "thousand", "lakh", "million", "crore"]
OTHER_SCALES = ["", "thousand", "million", "billion"]


def unit_name(currency: str, scale: str) -> str:
    return f"{currency} {scale}".strip()


def all_units() -> list[str]:
    return [unit_name(c, s) for c in CURRENCIES for s in (INDIAN_SCALES if c == "INR" else OTHER_SCALES)]


def parse_unit(unit: str | None) -> tuple[str, float] | None:
    """'USD million' -> ('USD', 1e6); None if not a known unit."""
    if not unit:
        return None
    parts = unit.split()
    currency, scale = parts[0].upper(), " ".join(parts[1:]).lower()
    scale = {"thousands": "thousand", "millions": "million", "billions": "billion", "crores": "crore",
             "lakhs": "lakh"}.get(scale, scale)
    if currency not in CURRENCIES or scale not in SCALES:
        return None
    return currency, SCALES[scale]


def display_scale(currency: str) -> tuple[str, float]:
    """How reports show amounts: INR in crore, every other currency in millions."""
    return ("crore", 1e7) if currency == "INR" else ("million", 1e6)
