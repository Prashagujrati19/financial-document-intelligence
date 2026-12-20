"""The money unit a company report is written in.

Indian reports are shown in INR crore with Indian digit grouping (1,83,266), as
the annual reports print them; every other currency in millions with Western
grouping (183,266). A report sets its unit once (`using`) and the formatting
helpers of the report modules read it, so charts, tables and sentences agree.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from finsight.extraction.units import display_scale


@dataclass(frozen=True)
class Money:
    currency: str
    word: str       # "crore" or "million"
    scale: float    # one display unit in currency units

    @property
    def label(self) -> str:
        return f"{self.currency} {self.word}"

    def fmt(self, v: float) -> str:
        """A whole number of display units, grouped as the currency's reports print it."""
        neg, n = v < 0, abs(round(v))
        if self.currency == "INR":
            s = str(int(n))
            if len(s) > 3:
                head, tail = s[:-3], s[-3:]
                head = ",".join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1])
                s = f"{head},{tail}"
        else:
            s = f"{int(n):,}"
        return f"-{s}" if neg else s

    def amount(self, v: float) -> str:
        """'INR 1,83,266 crore', 'USD 94,827 million'."""
        return f"{self.currency} {self.fmt(v)} {self.word}"


INR = Money("INR", "crore", 1e7)


def for_currency(code: str | None) -> Money:
    """The display unit for a currency; the analysis scales figures with the same rule."""
    code = code or "INR"
    return Money(code, *display_scale(code))


_CURRENT: ContextVar[Money] = ContextVar("money", default=INR)


def current() -> Money:
    return _CURRENT.get()


@contextmanager
def using(money: Money):
    token = _CURRENT.set(money)
    try:
        yield money
    finally:
        _CURRENT.reset(token)
