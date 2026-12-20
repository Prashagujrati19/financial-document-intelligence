"""Training examples from inline XBRL annual reports: SEC 10-K filings and ESEF reports.

An inline XBRL report is the annual report itself, in XHTML, with every figure of
the financial statements tagged: the tag names the concept (us-gaap:Revenues,
ifrs-full:ProfitLoss), the period, the currency and the scale. The statement
tables become model inputs as printed, and the tags inside them become the labels.

A metric is labelled only when the table holds a tag of one of its concepts, so a
line the statement does not print stays unlabelled: the model learns to leave it
out instead of filling it with the figure of another line. Labels are the figures
as printed (in the table's scale, bracketed figures negative), like the NSE labels.
Only dimensionless facts count: segment breakdowns are not statement lines.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from lxml import etree

from finsight.extraction.nse import METRICS, NUMBER, Column, Example, parse_number
from finsight.extraction.units import CURRENCIES, unit_name

XBRLI = "http://www.xbrl.org/2003/instance"
XBRLDI = "http://xbrl.org/2006/xbrldi"

# metric -> concept local names (us-gaap and ifrs-full), most specific first
CONCEPTS: dict[str, list[str]] = {
    "revenue_from_operations": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                                "Revenue", "RevenueFromContractsWithCustomers"],
    "other_income": ["OtherNonoperatingIncomeExpense", "NonoperatingIncomeExpense", "OtherIncome"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfSales"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"],
    "cost_of_materials_consumed": ["RawMaterialsAndConsumablesUsed"],
    "employee_benefit_expense": ["EmployeeBenefitsExpense", "LaborAndRelatedExpense"],
    "finance_costs": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "FinanceCosts"],
    "depreciation_and_amortisation": ["DepreciationAndAmortisationExpense",
                                      "DepreciationAmortisationAndImpairmentLossReversalOfImpairmentLossRecognisedInProfitOrLoss",
                                      "DepreciationDepletionAndAmortization", "DepreciationAndAmortization"],
    "total_expenses": ["CostsAndExpenses"],
    "profit_before_tax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                          "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
                          "ProfitLossBeforeTax"],
    "tax_expense": ["IncomeTaxExpenseBenefit", "IncomeTaxExpenseContinuingOperations"],
    "net_profit": ["ProfitLoss", "NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent"],
    "total_assets": ["Assets"],
    "current_assets": ["AssetsCurrent", "CurrentAssets"],
    "inventories": ["InventoryNet", "Inventories"],
    "trade_receivables": ["AccountsReceivableNetCurrent", "TradeAndOtherCurrentReceivables", "CurrentTradeReceivables"],
    "cash_and_cash_equivalents": ["CashAndCashEquivalentsAtCarryingValue", "CashAndCashEquivalents"],
    "total_equity": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "StockholdersEquity",
                     "Equity"],
    "borrowings_non_current": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
                               "NoncurrentPortionOfNoncurrentBorrowings", "NoncurrentBorrowings", "LongtermBorrowings"],
    "borrowings_current": ["LongTermDebtCurrent", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent",
                           "ShortTermBorrowings", "CurrentBorrowingsAndCurrentPortionOfNoncurrentBorrowings",
                           "ShorttermBorrowings", "CurrentPortionOfLongtermBorrowings"],
    "current_liabilities": ["LiabilitiesCurrent", "CurrentLiabilities"],
    "total_liabilities": ["Liabilities"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities",
                            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
                            "CashFlowsFromUsedInOperatingActivities"],
    "capital_expenditure": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
                            "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
                            "PurchaseOfPropertyPlantAndEquipment"],
}
SCALE_NAMES = {0: "", 3: "thousand", 6: "million", 9: "billion"}
# fewest labelled metrics for a table to count; cash flow statements have only two of ours
MIN_LABELLED = {"profit_loss": 3, "balance_sheet": 3, "cash_flow": 1}
PER_STATEMENT = 2          # a statement printed over two pages gives two tables
CASH_FLOW_CONCEPT = re.compile(r"Activities|AdjustmentsFor|^Payments|^Proceeds|^Purchase|^IncreaseDecreaseIn|CashFlows")
EQUITY_CONCEPT = re.compile(r"^IncreaseDecreaseThrough|^DividendsPaid$|^IssueOfEquity|^PurchaseOfTreasuryShares$")
SPACED_DIGITS = re.compile(r"(?<=[\d,.(])\s+(?=[\d,.)])")
MINUS = str.maketrans({"−": "-", "–": "-", "—": "-"})


SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹", "JPY": "¥", "CNY": "¥"}
SCALE_WORDS = {3: r"thousands?|'000|’000|\b000s?\b|\bk\b|tsd|tkr|teur|tusd|kr\.?\s*000",
               6: r"millions?|\bmn\b|\bmio\b|\bm\b|mkr|meur|musd|msek|mdkk|mnok|£m|€m|\$m",
               9: r"billions?|\bbn\b|\bmrd\b"}


def states_unit(text: str, currency: str, scale: int) -> bool:
    """Whether the table text gives its currency and scale."""
    low = text.lower()
    has_currency = currency.lower() in low or (SYMBOLS.get(currency, "\0") in text)
    has_scale = scale == 0 or bool(re.search(SCALE_WORDS[scale], low))
    return has_currency and has_scale


def unit_line(currency: str, scale: int) -> str:
    word = {0: "", 3: " thousands", 6: " millions", 9: " billions"}[scale]
    sym = SYMBOLS.get(currency)
    return f"({sym} in{word})" if sym and scale else f"(in {currency}{word})"


@dataclass
class Fact:
    concept: str            # local name
    period: tuple           # (period_end, months or None)
    currency: str | None
    scale: int
    pos: int                # column of the figure: its cell's index in the row, or its place in a printed line


@dataclass
class Block:
    """A statement as printed: a <table>, or a page laid out by position (reports converted from PDF)."""
    facts: list             # (Fact, value as printed)
    table: object = None
    lines: list | None = None

    def rows(self) -> list[list[str]]:
        if self.table is not None:
            return [[line] for line in _heading(self.table)] + _rows(self.table)
        return [[line] for line in self.lines]


def _months(start: str, end: str) -> int:
    s, e = date.fromisoformat(start[:10]), date.fromisoformat(end[:10])
    days = (e - s).days + 1
    return max(1, round(days / 30.44))


def _local(qname: str | None) -> str:
    return (qname or "").split(":")[-1]


def _contexts(root) -> dict[str, tuple]:
    out = {}
    for ctx in root.iter(f"{{{XBRLI}}}context"):
        if ctx.find(f".//{{{XBRLDI}}}explicitMember") is not None or ctx.find(f".//{{{XBRLDI}}}typedMember") is not None:
            continue
        instant = ctx.findtext(f".//{{{XBRLI}}}instant")
        start, end = ctx.findtext(f".//{{{XBRLI}}}startDate"), ctx.findtext(f".//{{{XBRLI}}}endDate")
        if instant:
            out[ctx.get("id")] = (instant.strip()[:10], None)
        elif start and end:
            # an end date of 2025-12-31 or the day after the period, both seen in filings
            out[ctx.get("id")] = (end.strip()[:10], _months(start.strip(), end.strip()))
    return out


def _currencies(root) -> dict[str, str]:
    out = {}
    for unit in root.iter(f"{{{XBRLI}}}unit"):
        measure = unit.findtext(f"{{{XBRLI}}}measure") or ""
        code = measure.split(":")[-1].strip().upper()
        if code in CURRENCIES:
            out[unit.get("id")] = code
    return out


def _cell_of(el):
    for anc in el.iterancestors():
        if etree.QName(anc).localname in ("td", "th"):
            return anc
    return None


def _table_of(cell):
    for anc in cell.iterancestors():
        if etree.QName(anc).localname == "table":
            return anc
    return None


def _text(el) -> str:
    text = " ".join("".join(el.itertext()).split()).translate(MINUS)
    # reports converted from PDF split digit runs with spaces: "1,8 40. 3"
    if text and re.fullmatch(r"[\d,.()\s-]+", text) and re.search(r"\d", text):
        text = SPACED_DIGITS.sub("", text)
    return text


def _rows(table) -> list[list[str]]:
    """Table rows as cells, with currency signs dropped and split brackets joined."""
    rows = []
    for tr in table.iter("{*}tr"):
        cells = [_text(c) for c in tr if isinstance(c.tag, str) and etree.QName(c).localname in ("td", "th")]
        merged = []
        for c in cells:
            if c in ("$", "€", "£", "¥", "₹", "US$", "%"):
                continue
            if c in (")", ")%") and merged:
                merged[-1] += ")"
                continue
            merged.append(c)
        merged = [c for c in merged if c]
        if merged:
            rows.append(merged)
    return rows


def _heading(table, limit: int = 6) -> list[str]:
    """The lines just above a table: statement title and unit line, as on the page."""
    lines = []
    for node in table.itersiblings(preceding=True):
        if not isinstance(node.tag, str):
            continue
        if etree.QName(node).localname == "table" or node.find(".//{*}table") is not None:
            break
        text = _text(node)
        if text:
            lines.append(text)
        if len(lines) >= limit:
            break
    return [t for t in reversed(lines) if len(t) < 200]


def _fact_number(fact_el) -> float | None:
    """The figure as printed, without its sign; the tag's format says which mark is the decimal one."""
    shown = _text(fact_el).replace(" ", "").replace(" ", "").replace(" ", "").replace("'", "")
    if shown in ("-", "") or fact_el.get("format", "").endswith(("fixed-zero", "zerodash")):
        return 0.0
    if fact_el.get("format", "").replace("-", "").endswith("numcommadecimal"):
        shown = shown.replace(".", "").replace(",", ".")      # 1.234,5 -> 1234.5
    v = parse_number(shown.replace(",", ""))
    return None if v is None else abs(v)


def _printed_value(fact_el, cell) -> float | None:
    v = _fact_number(fact_el)
    if v is None:
        return None
    cell_text = _text(cell)
    if ("(" in cell_text or cell_text.startswith("-")
            or (cell.getnext() is not None and _text(cell.getnext()).startswith(")"))):
        v = -v
    return v


def _fact(el, period, currencies, pos: int) -> Fact:
    return Fact(_local(el.get("name")), period, currencies.get(el.get("unitRef")), int(el.get("scale") or 0), pos)


def read_document(path: Path) -> list[Block]:
    parser = etree.XMLParser(huge_tree=True, recover=True)
    root = etree.parse(str(path), parser).getroot()
    contexts, currencies = _contexts(root), _currencies(root)
    by_table: dict = defaultdict(list)
    loose = []                      # tagged figures outside any table
    for el in root.iter("{*}nonFraction"):
        period = contexts.get(el.get("contextRef"))
        if period is None:
            continue
        cell = _cell_of(el)
        table = _table_of(cell) if cell is not None else None
        if table is None:
            loose.append(el)
            continue
        value = _printed_value(el, cell)
        if value is None:
            continue
        pos = list(cell.getparent()).index(cell)
        by_table[table].append((_fact(el, period, currencies, pos), value))
    blocks = [Block(facts, table=table) for table, facts in by_table.items()]
    if loose:
        blocks += layout_blocks(root, loose, contexts, currencies)
    return blocks


# --- reports converted from PDF: every printed line is an absolutely positioned element ---

POSITION = re.compile(r"(?<![\w-])(left|top|bottom)\s*:\s*(-?[\d.]+)(px|pt|em|rem)?")
TO_PX = {None: 1.0, "": 1.0, "px": 1.0, "pt": 4 / 3, "em": 16.0, "rem": 16.0}
PAGE_MARK = re.compile(r"^(pf[0-9a-f]*|page[-_]?\d*)$", re.I)    # pdf2htmlEX "pf", "page_3"
SAME_ROW_PX = 3.0


def _without_print_rules(css: str) -> str:
    """The style sheet without its @media print blocks, which repeat the positions in print units."""
    out, i = [], 0
    while (j := css.find("@media print", i)) >= 0:
        out.append(css[i:j])
        k = css.find("{", j)
        if k < 0:
            return "".join(out)
        depth, k = 1, k + 1
        while k < len(css) and depth:
            depth += {"{": 1, "}": -1}.get(css[k], 0)
            k += 1
        i = k
    out.append(css[i:])
    return "".join(out)


def _class_positions(root) -> dict[str, dict[str, float]]:
    """Class -> {left/top/bottom: px} from the document's style sheets (screen rules only)."""
    css = "\n".join(st.text or "" for st in root.iter("{*}style"))
    out: dict[str, dict[str, float]] = {}
    for m in re.finditer(r"\.([\w-]+)\s*\{([^{}]*)\}", _without_print_rules(css)):
        props = {p: float(v) * TO_PX[u] for p, v, u in POSITION.findall(m.group(2))}
        if props:
            out.setdefault(m.group(1), props)
    return out


def _offset(el, classes) -> tuple[float, float] | None:
    """(x, y) of an element relative to its parent, y growing down the page; None if not positioned."""
    props: dict[str, float] = {}
    for c in (el.get("class") or "").split():
        props.update(classes.get(c, {}))
    props.update({p: float(v) * TO_PX[u] for p, v, u in POSITION.findall(el.get("style") or "")})
    if not props:
        return None
    y = props["top"] if "top" in props else -props.get("bottom", 0.0)
    return props.get("left", 0.0), y


def _page_of(el, body):
    """The page an element is printed on: the nearest ancestor marked as a page."""
    for anc in el.iterancestors():
        if anc is body:
            return None
        if isinstance(anc.tag, str) and any(PAGE_MARK.match(t) for t in
                                            [*(anc.get("class") or "").split(), anc.get("id") or ""]):
            return anc
    return None


def _top_branches(body, els):
    """Without page marks: the children of the first element whose figures spread over several children."""
    owner: dict = {}
    for el in els:
        chain = [a for a in el.iterancestors()]
        owner[el] = chain
    node = body
    while True:
        kids = Counter()
        for el, chain in owner.items():
            if node in chain:
                i = chain.index(node)
                if i > 0:
                    kids[chain[i - 1]] += 1
        if not kids:
            return {}
        if len(kids) > 1:
            pages = set(kids)
            return {el: next((a for a in chain if a in pages), None) for el, chain in owner.items()}
        node = next(iter(kids))


def _line_text(el, facts: dict) -> tuple[str, list]:
    """Text of a printed line with spacer gaps kept as column breaks, and where each figure sits in it."""
    parts: list[str] = []
    spans = []

    def walk(node):
        if isinstance(node.tag, str):
            local = etree.QName(node).localname
            cls = node.get("class") or ""
            if node in facts:
                start = sum(len(p) for p in parts)
                parts.append(" ".join("".join(node.itertext()).split()))
                spans.append((node, start, sum(len(p) for p in parts)))
            elif local in ("script", "style"):
                pass
            else:
                if cls.split()[:1] == ["_"] or local == "br":
                    parts.append("  ")          # pdf2htmlEX spacer: the gap between columns
                parts.append(node.text or "")
                for child in node:
                    walk(child)
        if node is not el and node.tail:
            parts.append(node.tail)

    walk(el)
    raw = "".join(parts).translate(MINUS)
    return raw, spans


def layout_blocks(root, loose, contexts, currencies) -> list[Block]:
    body = next(root.iter("{*}body"), root)
    classes = _class_positions(root)
    pages: dict = defaultdict(list)
    unmarked = []
    for el in loose:
        page = _page_of(el, body)
        (pages[page].append(el) if page is not None else unmarked.append(el))
    if unmarked:
        for el, page in _top_branches(body, unmarked).items():
            if page is not None:
                pages[page].append(el)

    blocks = []
    for page, els in pages.items():
        facts = {el: True for el in els}
        # the printed lines: positioned elements holding text and no positioned element below them
        lines = []
        for node in page.iter():
            if not isinstance(node.tag, str) or node is page or _offset(node, classes) is None:
                continue
            if any(_offset(d, classes) is not None for d in node.iterdescendants() if isinstance(d.tag, str)):
                continue
            if node in facts or any(a in facts for a in node.iterancestors()):
                continue
            text, spans = _line_text(node, facts)
            if not text.strip():
                continue
            x = y = 0.0
            for a in [node, *node.iterancestors()]:
                if a is page:
                    break
                off = _offset(a, classes) if isinstance(a.tag, str) else None
                if off:
                    x, y = x + off[0], y + off[1]
            lines.append((y, x, text, spans))
        if not lines:
            continue
        lines.sort(key=lambda t: (t[0], t[1]))
        rows, current = [], [lines[0]]
        for line in lines[1:]:
            if abs(line[0] - current[0][0]) <= SAME_ROW_PX:
                current.append(line)
            else:
                rows.append(current)
                current = [line]
        rows.append(current)

        out_lines, block_facts = [], []
        for row in rows:
            row.sort(key=lambda t: t[1])
            text_parts, row_facts = [], []
            for _, _, text, spans in row:
                for el, s, e in spans:
                    row_facts.append((el, text, s, e))
                text_parts.append(text)
            line = "  ".join(re.sub(r"\s{2,}", "  ", re.sub(r"[ \t\r\n ]", " ", t)).strip()
                             for t in text_parts)
            line = line.replace("( ", "(").replace(" )", ")")
            if line.strip():
                out_lines.append(line)
            for pos, (el, text, s, e) in enumerate(row_facts):
                v = _fact_number(el)
                if v is None:
                    continue
                before, after = text[:s].rstrip(), text[e:].lstrip()
                if before.endswith(("(", "-")) or after.startswith(")") or _text(el).startswith(("(", "-")):
                    v = -v
                period = contexts[el.get("contextRef")]
                block_facts.append((_fact(el, period, currencies, pos), v))
        if block_facts:
            blocks.append(Block(block_facts, lines=out_lines))
    return blocks


def _statement_of(facts) -> str | None:
    """Which primary statement a table is, from its concepts and periods; None for any other table."""
    concepts = [f.concept for f, _ in facts]
    n = len(concepts)
    instants = sum(1 for f, _ in facts if f.period[1] is None) / n
    found = {m for m, names in CONCEPTS.items() if set(concepts) & set(names)}
    of = {st: {m for m in found if METRICS[m][1] == st} for st in MIN_LABELLED}
    if instants > 0.8:
        return "balance_sheet" if len(of["balance_sheet"]) >= 2 else None
    if instants > 0.2 or sum(bool(EQUITY_CONCEPT.search(c)) for c in concepts) / n > 0.2:
        return None            # statement of changes in equity, or a note
    if sum(bool(CASH_FLOW_CONCEPT.search(c)) for c in concepts) / n > 0.3:
        return "cash_flow"
    if sum("ComprehensiveIncome" in c for c in concepts) / n > 0.3:
        return None            # statement of other comprehensive income
    return "profit_loss" if len(of["profit_loss"]) >= 2 else None


def build_examples(path: Path, source: str | None = None) -> list[Example]:
    """Examples from the primary statement tables of a report: at most two per statement."""
    found: dict[str, list[tuple[int, Example]]] = defaultdict(list)
    for block in read_document(path):
        statement = _statement_of(block.facts)
        if statement is None:
            continue
        example = _example(block, statement, source or str(path))
        if example is None:
            continue
        n = sum(len([v for v in row if v is not None]) for row in example.values.values())
        if len(example.values) >= MIN_LABELLED[statement]:
            found[statement].append((n, example))
    out = []
    for statement, items in found.items():
        items.sort(key=lambda t: -t[0])
        out += [ex for _, ex in items[:PER_STATEMENT]]
    return out


def _example(block: Block, statement: str, source: str) -> Example | None:
    facts = block.facts
    money = [f for f, _ in facts if f.currency]
    if not money:
        return None
    currency = Counter(f.currency for f in money).most_common(1)[0][0]
    scale = Counter(f.scale for f in money).most_common(1)[0][0]
    if scale not in SCALE_NAMES:
        return None
    # columns: the periods of the table's money facts, ordered as they appear across the page
    flows = statement != "balance_sheet"
    positions: dict[tuple, list[int]] = defaultdict(list)
    for f in money:
        if (f.period[1] is None) == flows or (flows and f.period[1] not in (3, 6, 9, 12)):
            continue
        positions[f.period].append(f.pos)
    periods = [p for p, pos in positions.items() if len(pos) >= 2]
    if not periods or len(periods) > 4:
        return None
    periods.sort(key=lambda p: sum(positions[p]) / len(positions[p]))

    values = {}
    for metric, names in CONCEPTS.items():
        if METRICS[metric][1] != statement:
            continue
        for name in names:
            got = {f.period: v for f, v in facts if f.concept == name and f.currency == currency}
            row = [got.get(p) for p in periods]
            if any(v is not None for v in row):
                values[metric] = row
                break
    example = Example(source, statement, block.rows(), unit_name(currency, SCALE_NAMES[scale]),
                      [Column(p[0], p[1]) for p in periods], {}, separator="  ")
    if not states_unit(example.text, currency, scale):
        # the unit is printed somewhere else on the page (a running header); put it above the table
        example.unit_line = unit_line(currency, scale)
    # every label must be readable in the input
    printed = {round(v, 2) for tok in NUMBER.findall(example.text) if (v := parse_number(tok)) is not None}
    printed |= {round(v, 2) for _, v in facts}     # figures in European format (1.234,5 or 1 234)
    printed |= {-v for v in printed} | {0.0}
    for metric, row in values.items():
        row = [v if v is not None and round(v, 2) in printed else None for v in row]
        if any(v is not None for v in row):
            example.values[metric] = row
    return example
