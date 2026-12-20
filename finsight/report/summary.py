"""The written summary at the top of a company report.

The language model is given the figures and ratios already computed in Python,
each written out as it appears in the report, and asked to describe them. It
does no arithmetic. Its text is then checked sentence by sentence:

* every number in a sentence must be one of the numbers it was given (or a year),
* a sentence that pairs a growth figure with the wrong direction ("rose" for a
  fall) is dropped.

A sentence that fails either check is removed. If too little survives, or no
model is available, the summary is written from a fixed template instead, so a
report never contains a number that is not in its tables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from finsight.report.data import CompanyReport
from finsight.report.money import current, using

MODEL = "qwen3.5:2b"
NUMBER = re.compile(r"(?<![A-Za-z\d])-?\d[\d,]*(?:\.\d+)?")
UP = re.compile(r"\b(grew|grow\w*|rose|rise|rising|increas\w*|higher|up|expand\w*|climb\w*|jump\w*|surg\w*|gain\w*)\b",
                re.I)
DOWN = re.compile(r"\b(fell|fall\w*|declin\w*|decreas\w*|lower|down|drop\w*|dip\w*|contract\w*|shr[ai]nk\w*|reduc\w*)\b",
                  re.I)
GOOD = re.compile(r"\b(improv\w*|strengthen\w*|better|healthier)\b", re.I)
BAD = re.compile(r"\b(worsen\w*|deteriorat\w*|weaken\w*|poorer)\b", re.I)
STEADY = re.compile(r"\b(stable|stability|steady|unchanged|flat|little changed|broadly similar|held steady)\b",
                    re.I)
SLIGHT = re.compile(r"\b(slight\w*|marginal\w*)\b", re.I)
THRESHOLD = re.compile(r"\b(threshold|benchmark|target|limit)\b", re.I)
STEADY_LIMIT = 0.05   # a change of more than 5% is not "stable"
SLIGHT_LIMIT = 0.15   # nor is one of more than 15% "slight"
# a clause: the stretch of a sentence that one verb most likely describes
CLAUSE = re.compile(r",|;|\b(?:while|whereas|but|although|though|alongside|and)\b", re.I)


def amount(v: float) -> str:
    """A figure in the report's unit, grouped as the reports print it: 1,83,266 (INR crore), 94,827."""
    return current().fmt(v)


def money(v: float) -> str:
    """'INR 1,83,266 crore', 'USD 94,827 million'."""
    return current().amount(v)


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def times(v: float) -> str:
    return f"{v:.2f}x"


@dataclass
class Fact:
    text: str                       # as given to the model and printed in the report
    growth: float | None = None     # signed growth rate, for the direction check
    current: float | None = None    # displayed current and prior values of a comparison
    prior: float | None = None
    higher_is_better: bool = True


@dataclass
class Summary:
    text: str
    written_by: str            # "model" or "template"
    dropped: list[str] = field(default_factory=list)


def facts(rep: CompanyReport) -> list[Fact]:
    y, p = rep.latest, rep.previous
    fy, pfy = f"FY{y.fiscal_year}", (f"FY{p.fiscal_year}" if p else None)
    f, r = y.figures, y.ratios
    out = []

    def compare(name, cur, prev, fmt, as_money=False, higher_is_better=True):
        shown = (lambda v: current().amount(v)) if as_money else fmt
        fact = Fact(f"{name}, {fy}: {shown(cur)}", higher_is_better=higher_is_better)
        if prev is not None:
            fact.text += f" ({pfy}: {shown(prev)})"
            fact.current, fact.prior = _numbers(fmt(cur))[0], _numbers(fmt(prev))[0]
        out.append(fact)

    for key, name in (("revenue", "Revenue from operations"), ("net_profit", "Net profit")):
        if f.get(key) is not None:
            compare(name, f[key], p.figures.get(key) if p else None, amount, as_money=True)
    for key, name in (("revenue_growth", "Change in revenue"), ("net_profit_growth", "Change in net profit")):
        if r.get(key) is not None:
            word = "increase" if r[key] >= 0 else "decrease"
            out.append(Fact(f"{name} from {pfy} to {fy}: {pct(abs(r[key]))} {word}", growth=r[key]))
    for key, name, fmt, better in (
            ("ebitda_margin", "EBITDA margin", pct, True), ("net_margin", "Net margin", pct, True),
            ("roe", "Return on equity", pct, True), ("roce", "Return on capital employed", pct, True),
            ("debt_to_equity", "Debt to equity", times, False), ("current_ratio", "Current ratio", times, True),
            ("interest_coverage", "Interest coverage", times, True),
            ("cfo_to_net_profit", "Cash from operations to net profit", times, True)):
        if r.get(key) is not None:
            compare(name, r[key], p.ratios.get(key) if p else None, fmt, higher_is_better=better)
    if r.get("free_cash_flow") is not None:
        out.append(Fact(f"Free cash flow, {fy}: {money(r['free_cash_flow'])}"))
    if r.get("piotroski_f") is not None:
        out.append(Fact(f"Piotroski F-score, {fy}: {r['piotroski_f']} out of 9"))
    for flag in y.red_flags:
        out.append(Fact(f"Red flag, {fy}: {flag}"))
    return out


def _numbers(text: str) -> list[float]:
    return [float(t.replace(",", "")) for t in NUMBER.findall(text)]


def _has(nums: list[float], value: float) -> bool:
    return any(abs(n - abs(value)) < 1e-6 for n in nums)


def _contradicts(clause: str, goes_up: bool, gets_better: bool | None) -> bool:
    """Whether the wording of a clause runs against a change's direction or its effect."""
    up, down = bool(UP.search(clause)), bool(DOWN.search(clause))
    good, bad = bool(GOOD.search(clause)), bool(BAD.search(clause))
    if (up and not down and not goes_up) or (down and not up and goes_up):
        return True
    return gets_better is not None and ((good and not bad and not gets_better) or (bad and not good and gets_better))


def _overall_contradicts(sentence: str, given: list[Fact]) -> bool:
    """A sentence that calls its figures better (or worse) when every one of them moved the other way.

    Catches wording spread over a sentence: "debt to equity of 0.59x and a current ratio
    of 0.84x, both showing slight improvements", when both got worse.
    """
    nums = [abs(n) for n in _numbers(sentence)]
    moved = [f for f in given if f.current is not None and f.prior is not None and f.current != f.prior
             and _has(nums, f.current)]
    effects = {(f.current > f.prior) == f.higher_is_better for f in moved}
    if len(effects) != 1:
        return False
    better = effects.pop()
    good, bad = bool(GOOD.search(sentence)), bool(BAD.search(sentence))
    return (good and not bad and not better) or (bad and not good and better)


def check(text: str, given: list[Fact], years: set[int]) -> tuple[list[str], list[str]]:
    """Split text into sentences; return (kept, dropped).

    A sentence is dropped if it contains a number that was not given, or if, in the
    clause that mentions a change, the wording runs against it: "rose" for a fall,
    or "improved" for a change for the worse (a higher debt to equity, say).
    """
    allowed = [abs(n) for fact in given for n in _numbers(fact.text)] + [float(y) for y in years]
    text = re.sub(r"[*#_`]", "", text).strip()
    kept, dropped = [], []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
        s = sentence.strip()
        if not s:
            continue
        ok = all(_has(allowed, n) for n in _numbers(s))
        for clause in CLAUSE.split(s):
            nums = [abs(n) for n in _numbers(clause)]
            for fact in given:
                if fact.growth is not None:
                    if _has(nums, round(fact.growth * 100, 1)):
                        ok = ok and not _contradicts(clause, fact.growth >= 0, None)
                elif fact.current is not None and fact.prior is not None and fact.current != fact.prior:
                    if _has(nums, fact.current):
                        goes_up = fact.current > fact.prior
                        ok = ok and not _contradicts(clause, goes_up, goes_up == fact.higher_is_better)
                        moved = abs(fact.current - fact.prior) / max(abs(fact.prior), 1e-9)
                        ok = ok and not (moved > STEADY_LIMIT and STEADY.search(clause))
                        ok = ok and not (moved > SLIGHT_LIMIT and SLIGHT.search(clause))
                    if _has(nums, fact.prior) and THRESHOLD.search(clause):
                        ok = False   # last year's value is not a threshold
        ok = ok and not _overall_contradicts(s, given)
        (kept if ok else dropped).append(s)
    return kept, dropped


def template(rep: CompanyReport) -> str:
    """A summary built from the figures alone, used when the model's text cannot be used."""
    y, p = rep.latest, rep.previous
    f, r = y.figures, y.ratios
    parts = []
    if f.get("revenue") is not None:
        s = f"In FY{y.fiscal_year}, {rep.company} reported revenue from operations of {money(f['revenue'])}"
        if r.get("revenue_growth") is not None:
            s += f", {'up' if r['revenue_growth'] >= 0 else 'down'} {pct(abs(r['revenue_growth']))} on FY{p.fiscal_year}"
        parts.append(s + ".")
    elif any("revenue_from_operations" in h.metrics for h in rep.held_back
             if h.doc_id in rep.documents and rep.documents[h.doc_id]["fiscal_year"] == y.fiscal_year):
        parts.append(f"Revenue from operations for FY{y.fiscal_year} failed a validation check and is left out, "
                     f"so measures based on it are not shown for that year.")
    if f.get("net_profit") is not None:
        s = f"Net profit was {money(f['net_profit'])}"
        if r.get("net_margin") is not None:
            s += f", a net margin of {pct(r['net_margin'])}"
        parts.append(s + ".")
    if r.get("roe") is not None and r.get("roce") is not None:
        parts.append(f"Return on equity was {pct(r['roe'])} and return on capital employed {pct(r['roce'])}.")
    if r.get("debt_to_equity") is not None:
        parts.append(f"Debt to equity stood at {times(r['debt_to_equity'])}.")
    if y.red_flags:
        parts.append(f"The figures raise {len(y.red_flags)} red flag{'s' if len(y.red_flags) > 1 else ''}, listed below.")
    else:
        parts.append("The figures raise no red flags.")
    return " ".join(parts)


def full_name(text: str, company: str) -> str:
    """Write out a shortened company name in full.

    "Tata Motors" in a summary of Tata Motors Commercial Vehicles names a different
    listed company, so a leading part of the name is replaced by the whole of it.
    """
    words = company.split()
    for k in range(len(words) - 1, 1, -1):
        head, rest = " ".join(words[:k]), " ".join(words[k:])
        text = re.sub(rf"\b{re.escape(head)}\b(?!\s+{re.escape(rest)})", company, text)
    return text


def _prompt(rep: CompanyReport, given: list[Fact]) -> list[dict]:
    lines = "\n".join(f"- {g.text}" for g in given)
    return [
        {"role": "system", "content":
            "You write the summary paragraph of a financial analysis of a listed company. "
            "Use only the figures listed, written exactly as they are given. Do not calculate, round "
            "or convert any figure, and do not add figures that are not listed. Write one paragraph "
            "of five to seven sentences in plain prose: no headings, no lists, no investment advice. "
            f"Call the company {rep.company} or the company, and no other name."},
        {"role": "user", "content":
            f"Company: {rep.company} ({rep.scope} statements)\nFigures:\n{lines}\n\nWrite the summary paragraph."},
    ]


def write(rep: CompanyReport, model: str | None = MODEL, min_sentences: int = 3) -> Summary:
    with using(rep.money):
        return _write(rep, model, min_sentences)


def _write(rep: CompanyReport, model: str | None, min_sentences: int) -> Summary:
    given = facts(rep)
    if model:
        try:
            import ollama
            resp = ollama.chat(model=model, messages=_prompt(rep, given), think=False,
                               options={"temperature": 0, "num_predict": 500, "num_ctx": 4096})
            years = {y.fiscal_year for y in rep.years}
            kept, dropped = check(full_name(resp["message"]["content"], rep.company), given, years)
            if len(kept) >= min_sentences:
                return Summary(" ".join(kept), "model", dropped)
        except Exception:  # no Ollama, or no such model: fall back to the template
            pass
    return Summary(template(rep), "template")
