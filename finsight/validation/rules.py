"""Accounting checks applied to extracted statement figures.

Each rule returns a list of Issue objects naming the figures involved. A figure
named in an issue is held back from analysis until it is resolved. Tolerances
allow for rounding in printed statements (figures are rounded to the printed
unit, so sums can differ by a few units in the last place).
"""

from __future__ import annotations

from dataclasses import dataclass

REL_TOL = 0.002   # 0.2% of the larger side
ABS_TOL = 2.0     # two units of the printed figure
EXTRA_INCOME = 0.03  # total income may exceed revenue + other income by this share
MEZZANINE = 0.03     # total assets may exceed equity + liabilities by this share
# Balance-sheet amounts that are never negative; some IFRS balance sheets print
# liabilities in brackets, which only says they are deducted in the net-assets layout.
BRACKETED_LIABILITIES = ("current_liabilities", "total_liabilities", "borrowings_current", "borrowings_non_current")
# Pairs of lines that can legitimately carry the same figure.
SAME_FIGURE_OK = {frozenset(p) for p in [
    ("revenue_from_operations", "total_income"), ("profit_before_tax", "net_profit"),
    ("current_liabilities", "total_liabilities"), ("current_assets", "total_assets"),
    ("cash_and_cash_equivalents", "current_assets"), ("borrowings_current", "current_liabilities"),
    ("borrowings_non_current", "total_liabilities"), ("revenue_from_operations", "gross_profit"),
    ("operating_income", "profit_before_tax"), ("total_expenses", "cost_of_revenue"),
    # liabilities read from the total equity and liabilities line: the balance-sheet rule
    # holds back the liabilities figure alone
    ("total_assets", "total_liabilities"),
]}
MIN_DUPLICATE = 100.0  # small figures (a nil line, a rounding) coincide by chance


@dataclass
class Issue:
    rule: str
    metrics: tuple[str, ...]
    message: str


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(ABS_TOL, REL_TOL * max(abs(a), abs(b)))


def _get(values: dict, metric: str):
    v = values.get(metric)
    return v if isinstance(v, (int, float)) else None


def check_balance_sheet(v: dict) -> list[Issue]:
    issues = []
    ta, eq, tl = _get(v, "total_assets"), _get(v, "total_equity"), _get(v, "total_liabilities")
    cl = _get(v, "current_liabilities")
    liabilities_misread = False
    # US balance sheets print redeemable non-controlling interests and other mezzanine
    # equity between liabilities and equity, so assets may exceed the two by a little.
    if None not in (ta, eq, tl) and not _close(ta, eq + tl) and not (eq + tl < ta <= (eq + tl) * (1 + MEZZANINE)):
        # Most Indian balance sheets print no "Total liabilities" line. The model then
        # returns a neighbouring total in its place; when it is recognisably one of
        # these, only total liabilities is held back.
        if _close(tl, ta):
            liabilities_misread = True
            issues.append(Issue("assets_equal_equity_plus_liabilities", ("total_liabilities",),
                                f"total liabilities {tl:,.2f} equal total assets: read from the "
                                f"total equity and liabilities line"))
        elif cl is not None and _close(ta, eq + tl + cl):
            liabilities_misread = True
            issues.append(Issue("assets_equal_equity_plus_liabilities", ("total_liabilities",),
                                f"total liabilities {tl:,.2f} plus current liabilities {cl:,.2f} make up "
                                f"assets less equity: read from the non-current liabilities subtotal"))
        else:
            issues.append(Issue("assets_equal_equity_plus_liabilities", ("total_assets", "total_equity", "total_liabilities"),
                                f"total assets {ta:,.2f} differ from equity + liabilities {eq + tl:,.2f}"))
    parts = [("current_assets", "total_assets"), ("inventories", "current_assets"),
             ("trade_receivables", "current_assets"), ("cash_and_cash_equivalents", "current_assets"),
             ("current_liabilities", "total_liabilities"), ("borrowings_current", "current_liabilities"),
             ("borrowings_non_current", "total_liabilities")]
    for part, total in parts:
        if liabilities_misread and total == "total_liabilities":
            continue  # already held back; comparing parts with it would blame correct figures
        p, t = _get(v, part), _get(v, total)
        if None not in (p, t) and p > t + ABS_TOL:
            issues.append(Issue("component_not_above_total", (part, total), f"{part} {p:,.2f} exceeds {total} {t:,.2f}"))
    for m in ("total_assets", "current_assets", "inventories", "trade_receivables", "cash_and_cash_equivalents",
              "current_liabilities", "total_liabilities", "borrowings_current", "borrowings_non_current"):
        x = _get(v, m)
        if x is not None and x < 0:
            issues.append(Issue("non_negative", (m,), f"{m} is negative ({x:,.2f})"))
    return issues


def check_profit_loss(v: dict) -> list[Issue]:
    issues = []
    rev, oi, ti = _get(v, "revenue_from_operations"), _get(v, "other_income"), _get(v, "total_income")
    # Total income is revenue plus other income, but some statements print a further
    # income line between them (M&M: income from investments in subsidiaries), so
    # total income may exceed the sum by up to EXTRA_INCOME; it may never fall short.
    if None not in (rev, oi, ti) and not _close(ti, rev + oi) and not (rev + oi < ti <= (rev + oi) * (1 + EXTRA_INCOME)):
        issues.append(Issue("total_income_is_sum", ("total_income", "revenue_from_operations", "other_income"),
                            f"total income {ti:,.2f} differs from revenue + other income {rev + oi:,.2f}"))
    # Net profit is not checked against PBT - tax: the NSE format adds the share of
    # associates' profit and discontinued operations after tax.
    pbt = _get(v, "profit_before_tax")
    te = _get(v, "total_expenses")
    # Materials consumed is not a safe component: a large fall in inventories
    # (negative "changes in inventories") can make it exceed total expenses.
    for part in ("employee_benefit_expense", "finance_costs", "depreciation_and_amortisation"):
        p = _get(v, part)
        if None not in (p, te) and p > te + ABS_TOL:
            issues.append(Issue("component_not_above_total", (part, "total_expenses"), f"{part} {p:,.2f} exceeds total expenses {te:,.2f}"))
    if None not in (pbt, rev) and rev > 0 and abs(pbt) > rev:
        issues.append(Issue("profit_within_revenue", ("profit_before_tax", "revenue_from_operations"),
                            f"profit before tax {pbt:,.2f} exceeds revenue {rev:,.2f}"))
    return issues


def check_duplicates(v: dict) -> list[Issue]:
    """One figure under two metrics: a line read twice, in place of a line the statement lacks."""
    issues, seen = [], {}
    for m, x in v.items():
        if not isinstance(x, (int, float)) or isinstance(x, bool) or abs(x) < MIN_DUPLICATE:
            continue
        for other in seen.get(x, []):
            if frozenset((m, other)) not in SAME_FIGURE_OK:
                issues.append(Issue("same_figure_twice", (other, m), f"{other} and {m} are both {x:,.2f}"))
        seen.setdefault(x, []).append(m)
    return issues


def check(statement: str, values: dict) -> list[Issue]:
    """Issues for one column of one statement. The two cash-flow metrics extracted
    (operating cash flow, capex) share no identity, so cash flow has no checks."""
    rules = {"balance_sheet": check_balance_sheet, "profit_loss": check_profit_loss}
    return (rules[statement](values) if statement in rules else []) + check_duplicates(values)


def normalise_signs(statement: str, values: dict) -> dict:
    """Bracketed liabilities on a balance sheet made positive; everything else as printed."""
    if statement != "balance_sheet":
        return values
    out = dict(values)
    for m in BRACKETED_LIABILITIES:
        if isinstance(out.get(m), list):
            out[m] = [abs(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x for x in out[m]]
    return out


# Flows that are positive in any period and accumulate over the year.
ACCUMULATING = ("revenue_from_operations", "total_income", "total_expenses", "employee_benefit_expense",
                "depreciation_and_amortisation", "cost_of_materials_consumed")
# Large stable balances and flows: a tenfold change between adjacent years is
# almost always a reading error.
STABLE = ("revenue_from_operations", "total_income", "total_expenses", "employee_benefit_expense",
          "depreciation_and_amortisation", "total_assets", "total_equity", "current_assets", "current_liabilities",
          "total_liabilities")
MAX_YEARLY_FACTOR = 5.0


def check_columns(statement: str, columns: list[dict], values: dict) -> list[Issue]:
    """Checks across the period columns of one statement.

    * a year-to-date figure is at least the quarter it contains, and at most
      (months ratio x 2) times it;
    * between columns of equal length (current vs prior year), a large stable
      figure changes by less than a factor of five.
    """
    issues = []
    for metric, vals in values.items():
        nums = [v if isinstance(v, (int, float)) else None for v in vals]
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                a, b = nums[i] if i < len(nums) else None, nums[j] if j < len(nums) else None
                if a is None or b is None:
                    continue
                mi, mj = columns[i].get("months"), columns[j].get("months")
                if metric in ACCUMULATING and mi and mj and mi != mj and columns[i].get("period_end") == columns[j].get("period_end"):
                    (short, ms), (long_, ml) = sorted([(a, mi), (b, mj)], key=lambda t: t[1])
                    if short > 0 and (long_ < short - ABS_TOL or long_ > short * (ml / ms) * 2):
                        issues.append(Issue("year_to_date_vs_quarter", (metric,),
                                            f"{metric}: {ml}-month figure {long_:,.2f} inconsistent with "
                                            f"{ms}-month figure {short:,.2f}"))
                elif metric in STABLE and mi == mj and a > 0 and b > 0:
                    factor = max(a, b) / min(a, b)
                    if factor > MAX_YEARLY_FACTOR:
                        issues.append(Issue("implausible_change", (metric,),
                                            f"{metric} changes {factor:.1f}x between periods"))
    return issues


def check_statement(statement: str, columns: list[dict], values: dict) -> list[Issue]:
    """All checks for an extracted statement: per column and across columns."""
    issues = []
    for i in range(len(columns)):
        col = {m: v[i] for m, v in values.items() if i < len(v)}
        issues += check(statement, col)
    return issues + check_columns(statement, columns, values)


def check_restatement(metric: str, as_reported: float, as_restated: float) -> Issue | None:
    """Compare a prior-year figure with the same figure as first reported."""
    if as_reported is None or as_restated is None or _close(as_reported, as_restated):
        return None
    return Issue("restated", (metric,), f"{metric} first reported as {as_reported:,.2f}, restated to {as_restated:,.2f}")
