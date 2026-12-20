"""Render a company report as a PDF.

    pdf_bytes = render(gather(store, "Maruti Suzuki"), write(rep))

Front page: summary, headline figures and a scorecard against the previous year
and the other companies. Then up to eleven sections, each with computed commentary,
charts and tables: growth; profitability and cost structure; returns and
DuPont; balance sheet and working capital; liquidity and solvency; cash flow
and earnings quality; scores; parent and group; peers; market valuation
against sector peers (when a share price is saved); red flags and watch list.
Appendices give every figure with its source page, the figures held back by
validation, and definitions. Amounts are in the report's own currency: INR
crore with Indian digit grouping for Indian companies, millions otherwise
(finsight/report/money.py).
"""

from __future__ import annotations

import io
from datetime import date
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from finsight.analysis.deep import dupont_attribution
from finsight.analysis.ratios import cagr
from finsight.analysis.valuation import LABELS, MULTIPLES
from finsight.report import charts as ch
from finsight.report import commentary as cm
from finsight.report.charts import PEER_METRICS, fmt, short_name, value
from finsight.report.data import CompanyReport
from finsight.report.money import current, using
from finsight.report.summary import Summary

TEXT, MUTED, LINE, BAND = "#191919", "#666666", "#d9dee4", "#f3f5f7"

FIGURES = [
    ("revenue", "Revenue from operations"), ("other_income", "Other income"), ("total_income", "Total income"),
    ("cost_of_materials", "Cost of materials consumed"), ("employee_expense", "Employee benefit expense"),
    ("finance_costs", "Finance costs"), ("depreciation", "Depreciation and amortisation"),
    ("total_expenses", "Total expenses"), ("profit_before_tax", "Profit before tax"), ("tax_expense", "Tax expense"),
    ("net_profit", "Net profit"), ("total_assets", "Total assets"), ("current_assets", "Current assets"),
    ("inventories", "Inventories"), ("trade_receivables", "Trade receivables"),
    ("cash", "Cash and cash equivalents"), ("total_equity", "Total equity"),
    ("borrowings_non_current", "Borrowings, non-current"), ("borrowings_current", "Borrowings, current"),
    ("current_liabilities", "Current liabilities"), ("total_liabilities", "Total liabilities"),
    ("operating_cash_flow", "Cash from operations"), ("capex", "Capital expenditure"),
]

# area, key, name, kind, higher is better
SCORECARD = [
    ("Growth", "revenue_growth", "Revenue growth", "pct", True),
    ("Growth", "net_profit_growth", "Net profit growth", "pct", True),
    ("Profitability", "ebitda_margin", "EBITDA margin", "pct", True),
    ("Profitability", "net_margin", "Net margin", "pct", True),
    ("Returns", "roe", "Return on equity", "pct", True),
    ("Returns", "roce", "Return on capital employed", "pct", True),
    ("Efficiency", "asset_turnover", "Asset turnover", "x", True),
    ("Efficiency", "receivable_days", "Receivable days", "days", False),
    ("Liquidity", "current_ratio", "Current ratio", "x", True),
    ("Leverage", "debt_to_equity", "Debt to equity", "x", False),
    ("Leverage", "net_debt_to_ebitda", "Net debt / EBITDA", "x", False),
    ("Leverage", "interest_coverage", "Interest coverage", "x", True),
    ("Cash", "cfo_to_net_profit", "Cash from operations / net profit", "x", True),
    ("Cash", "fcf_margin", "Free cash flow margin", "pct", True),
    ("Quality", "piotroski_f", "Piotroski F-score (0-9)", "int", True),
]

SIGNALS = {
    "positive_roa": "Net profit positive", "positive_cfo": "Cash from operations positive",
    "improving_roa": "Return on assets rose", "cfo_exceeds_profit": "Cash from operations above net profit",
    "lower_long_term_leverage": "Long-term borrowings / assets fell", "higher_current_ratio": "Current ratio rose",
    "no_new_shares": "No new shares issued", "higher_gross_margin": "Gross margin rose",
    "higher_asset_turnover": "Asset turnover rose",
}

DEFINITIONS = [
    ("EBITDA", "Profit before tax + finance costs + depreciation - other income"),
    ("EBIT", "Profit before tax + finance costs"),
    ("Other costs", "Total expenses less materials, employee costs, finance costs and depreciation (purchases of "
                    "traded goods, change in inventories and other expenses)"),
    ("Return on equity", "Net profit / average total equity"),
    ("Return on assets", "Net profit / average total assets"),
    ("Return on capital employed", "EBIT / (total equity + borrowings)"),
    ("DuPont, three steps", "Net margin x asset turnover (revenue / average assets) x equity multiplier "
                            "(average assets / average equity)"),
    ("DuPont, five steps", "Tax burden (net profit / PBT) x interest burden (PBT / EBIT) x EBIT margin x asset "
                           "turnover x equity multiplier"),
    ("ROE change attribution", "Change in ROE split between the three DuPont factors in proportion to the log "
                               "change of each"),
    ("Receivable / inventory days", "Average trade receivables (inventories) / revenue x 365"),
    ("Net working capital", "Current assets - current liabilities"),
    ("Net debt", "Non-current + current borrowings - cash and cash equivalents"),
    ("Interest coverage", "EBIT / finance costs"),
    ("Free cash flow", "Cash from operations - capital expenditure"),
    ("Accruals ratio", "(Net profit - cash from operations) / average total assets"),
    ("Operating leverage", "EBITDA growth / revenue growth"),
    ("Effective tax rate", "Tax expense / profit before tax, with the tax line as extracted"),
    ("Piotroski F-score", "Nine yes/no tests of profitability, funding and efficiency (Piotroski, 2000); shown "
                          "when at least seven can be computed"),
    ("Averages", "Mean of opening and closing balance where the opening balance is known, else the closing "
                 "balance"),
]


def _styles():
    ss = getSampleStyleSheet()
    base = ParagraphStyle("base", parent=ss["Normal"], fontName="Helvetica", fontSize=9.2, leading=13,
                          textColor=colors.HexColor(TEXT))
    return {
        "title": ParagraphStyle("title", parent=base, fontName="Helvetica-Bold", fontSize=18, leading=22),
        "subtitle": ParagraphStyle("subtitle", parent=base, textColor=colors.HexColor(MUTED), fontSize=10),
        "h1": ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=13, leading=16,
                             spaceBefore=10, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=10, leading=13,
                             spaceBefore=8, spaceAfter=3),
        "body": base,
        "small": ParagraphStyle("small", parent=base, fontSize=7.6, leading=10, textColor=colors.HexColor(MUTED)),
        "cell": ParagraphStyle("cell", parent=base, fontSize=7.8, leading=9.6),
        "num": ParagraphStyle("num", parent=base, fontSize=7.8, leading=9.6, alignment=TA_RIGHT),
        "tile_label": ParagraphStyle("tl", parent=base, fontSize=7.2, leading=9, textColor=colors.HexColor(MUTED)),
        "tile_value": ParagraphStyle("tv", parent=base, fontName="Helvetica-Bold", fontSize=14, leading=17),
    }


ST = _styles()
WIDTH = A4[0] - 36 * mm
LABEL_W = 58 * mm


def _table(rows, col_widths, numeric=True, bands=(), text_cols=1):
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 7.8),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.8),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(MUTED)),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
        ("ALIGN", (text_cols, 0), (-1, -1), "RIGHT" if numeric else "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
    ]
    for i in bands:  # sub-heading rows
        style += [("FONT", (0, i), (-1, i), "Helvetica-Bold", 7.8), ("BACKGROUND", (0, i), (-1, i), colors.HexColor(BAND))]
    t.setStyle(TableStyle(style))
    return t


def _year_table(rep: CompanyReport, spec, head="", years=None):
    """spec: (label, key or function of a year, kind) rows, or a plain string for a sub-heading."""
    years = years or rep.years
    body = []   # (is sub-heading, cells)
    for item in spec:
        if isinstance(item, str):
            body.append((True, [item] + [""] * len(years)))
            continue
        label, key, kind = item
        get = key if callable(key) else (lambda y, k=key: value(y, k))
        vals = [get(y) for y in years]
        if any(v is not None for v in vals):
            body.append((False, [label] + [fmt(v, kind) for v in vals]))
    # drop sub-headings with no rows under them
    body = [b for i, b in enumerate(body) if not b[0] or (i + 1 < len(body) and not body[i + 1][0])]
    if not any(not sub for sub, _ in body):
        return None
    rows = [[head] + [f"FY{y.fiscal_year}" for y in years]] + [cells for _, cells in body]
    bands = [i + 1 for i, (sub, _) in enumerate(body) if sub]
    col = (WIDTH - LABEL_W) / len(years)
    return _table(rows, [LABEL_W] + [col] * len(years), bands=bands)


def _chart(result, story, gap=4):
    if result is None:
        return
    buf, ratio = result
    story += [Spacer(1, gap), Image(buf, width=WIDTH, height=WIDTH * ratio)]


def _para(text, story, style="body"):
    if text:
        story.append(Paragraph(escape(text), ST[style]))


def _section(title, story):
    story += [CondPageBreak(60 * mm), Paragraph(title, ST["h1"])]


def _change(cur, prev, kind, higher):
    if cur is None or prev is None:
        return "–"
    d = cur - prev
    if kind == "pct":
        text = f"{d * 100:+.1f} pts"
    elif kind == "x":
        text = f"{d:+.2f}x"
    elif kind == "days":
        text = f"{d:+.0f} days"
    else:
        text = f"{d:+.0f}"
    if not any(ch in "123456789" for ch in text):   # rounds to zero
        return text.lstrip("+-") + ", unchanged"
    return f"{text}, {'better' if (d > 0) == higher else 'worse'}"


def _pts(v):
    text = f"{v * 100:+.1f}"
    return ("0.0" if text in ("+0.0", "-0.0") else text) + " pts"


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(18 * mm, 10 * mm, "FinSight. Figures extracted from annual reports; not investment advice.")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


# ---- sections ------------------------------------------------------------------------------------

def _front(rep: CompanyReport, summary: Summary, story):
    years, y = rep.years, rep.latest
    span = f"FY{years[0].fiscal_year}" + (f"-FY{years[-1].fiscal_year}" if len(years) > 1 else "")
    story += [Paragraph(rep.company, ST["title"]),
              Paragraph(f"Annual report analysis, {span}, {rep.scope} statements. Prepared {date.today():%d %B %Y}.",
                        ST["subtitle"]), Spacer(1, 6), Paragraph("Summary", ST["h2"]), Paragraph(escape(summary.text), ST["body"])]
    note = ("Written by Qwen3.5-2B from the figures in this report; every number in it, and every rise or fall it "
            "describes, was checked against them, and sentences that did not match were removed."
            if summary.written_by == "model" else "Generated from the figures in this report.")
    story += [Spacer(1, 2), Paragraph(note, ST["small"])]

    def recent(key):
        for yr in reversed(years):
            if value(yr, key) is not None:
                return value(yr, key), yr.fiscal_year
        return None, y.fiscal_year

    nd, nd_year = recent("net_debt")
    tiles = [(f"Revenue, {current().label}", *recent("revenue"), "money"), (f"Net profit, {current().label}", *recent("net_profit"), "money"),
             ("EBITDA margin", *recent("ebitda_margin"), "pct"), ("Return on equity", *recent("roe"), "pct"),
             (f"Net cash, {current().label}" if nd is not None and nd < 0 else f"Net debt, {current().label}",
              abs(nd) if nd is not None else None, nd_year, "money"),
             ("Piotroski F-score", *recent("piotroski_f"), "int")]
    cells = [[Paragraph(f"{label}, FY{fy}", ST["tile_label"]) for label, _, fy, _ in tiles],
             [Paragraph(fmt(v, kind), ST["tile_value"]) for _, v, fy, kind in tiles]]
    tt = Table(cells, colWidths=[WIDTH / 6] * 6)
    tt.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
                            ("LINEAFTER", (0, 0), (4, -1), 0.4, colors.HexColor(LINE)),
                            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 1), (-1, 1), 6), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [Spacer(1, 8), tt]

    y, p = rep.focus, rep.focus_previous
    head = ["Area", "Measure"] + ([f"FY{p.fiscal_year}"] if p else []) + [f"FY{y.fiscal_year}", "Change",
                                                                          "Peer rank"]
    rows = [head]
    for area, key, name, kind, higher in SCORECARD:
        cur = value(y, key)
        prev = value(p, key) if p else None
        if cur is None and prev is None:
            continue
        r = cm.rank(rep, key, higher)
        rows.append([area, name] + ([fmt(prev, kind)] if p else []) + [fmt(cur, kind), _change(cur, prev, kind, higher),
                                                                       f"{r[0]} of {r[1]}" if r else "–"])
    n = len(head)
    rest = WIDTH - 74 * mm - 30 * mm - 22 * mm
    widths = [22 * mm, 52 * mm] + [rest / (n - 4)] * (n - 4) + [30 * mm, 22 * mm]
    story += [Paragraph("Scorecard", ST["h2"]), _table(rows, widths, text_cols=2),
              Paragraph("Change is against the previous year; better or worse follows the direction that is "
                        "favourable for each measure (lower is better for receivable days and leverage). Rank is "
                        f"among {len(rep.peers) + 1} companies, each in its latest year.", ST["small"])]
    if rep.focus is not rep.latest:
        story.append(Paragraph(f"Revenue for FY{rep.latest.fiscal_year} failed a validation check and is held back "
                               f"(see Appendix B), so the scorecard and the comparison with other companies use "
                               f"FY{y.fiscal_year}, the latest year with revenue.", ST["small"]))


def _growth(rep, story):
    _section("1. Growth", story)
    _para(cm.growth(rep), story)
    _chart(ch.revenue_profit(rep), story)
    if any(s.prior_year_column for yr in rep.years for s in yr.sources.values()):
        _para("Lighter bars: figures read from the prior-year column of the following year's report.", story, "small")
    keys = [("revenue_growth", "Revenue"), ("ebitda_growth", "EBITDA"), ("net_profit_growth", "Net profit")]
    _chart(ch.grouped(rep, "Growth on the previous year", keys, "pct", years=rep.years[1:]), story)

    levels = [("Revenue from operations", "revenue", "revenue_growth"),
              ("Total income", "total_income", "total_income_growth"),
              ("Total expenses", "total_expenses", "expense_growth"), ("EBITDA", "ebitda", "ebitda_growth"),
              ("Profit before tax", "profit_before_tax", "pbt_growth"),
              ("Net profit", "net_profit", "net_profit_growth"),
              ("Total assets", "total_assets", "total_assets_growth"),
              ("Total equity", "total_equity", "equity_growth"),
              ("Cash from operations", "operating_cash_flow", "cfo_growth")]
    years = rep.years[1:]
    if years:
        rows = [["Growth on the previous year"] + [f"FY{y.fiscal_year}" for y in years] + ["CAGR"]]
        for name, level, key in levels:
            vals = [value(y, key) for y in years]
            pts = [(y.fiscal_year, value(y, level)) for y in rep.years if value(y, level) is not None]
            rate = cagr(pts[-1][1], pts[0][1], pts[-1][0] - pts[0][0]) if len(pts) >= 2 else None
            if all(v is None for v in vals) and rate is None:
                continue
            rows.append([name] + [fmt(v, "pct") for v in vals] + [fmt(rate, "pct")])
        col = (WIDTH - LABEL_W) / (len(years) + 1)
        story += [Spacer(1, 4), _table(rows, [LABEL_W] + [col] * (len(years) + 1)),
                  Paragraph("CAGR: compound annual growth from the first to the last year with the figure. Growth is "
                            "not shown when the earlier value is zero or negative.", ST["small"])]

    p, y = rep.previous, rep.latest
    if p:
        rows = [[f"{current().label}", f"FY{p.fiscal_year}", f"FY{y.fiscal_year}", "Change", "Change %"]]
        for key, name in FIGURES:
            a, b = p.figures.get(key), y.figures.get(key)
            if a is None and b is None:
                continue
            d = None if a is None or b is None else b - a
            rows.append([name, fmt(a, "money"), fmt(b, "money"), fmt(d, "money"),
                         fmt(d / abs(a), "pct") if d is not None and a else "–"])
        col = (WIDTH - LABEL_W) / 4
        story += [KeepTogether([Paragraph(f"Year-on-year change, FY{p.fiscal_year} to FY{y.fiscal_year}", ST["h2"]),
                                _table(rows, [LABEL_W] + [col] * 4)])]


def _profitability(rep, story):
    _section("2. Profitability and cost structure", story)
    _para(cm.margins(rep), story)
    _chart(ch.waterfall(rep), story)
    _chart(ch.stacked(rep, "Cost structure, share of total expenses",
                      [("cost_of_materials", "Materials"), ("employee_expense", "Employee costs"),
                       ("other_costs", "Other costs"), ("depreciation", "Depreciation"),
                       ("finance_costs", "Finance costs")], percent=True), story)
    _chart(ch.lines(rep, "Margins", [("ebitda_margin", "EBITDA margin"), ("ebit_margin", "EBIT margin"),
                                     ("pbt_margin", "PBT margin"), ("net_margin", "Net margin")], "pct"), story)
    t = _year_table(rep, [
        "Costs as % of revenue",
        ("Materials", "materials_to_revenue", "pct"), ("Employee costs", "employee_to_revenue", "pct"),
        ("Other costs", "other_costs_to_revenue", "pct"), ("Depreciation", "depreciation_to_revenue", "pct"),
        ("Finance costs", "finance_to_revenue", "pct"), ("Total expenses", "expenses_to_revenue", "pct"),
        "Margins",
        ("EBITDA margin", "ebitda_margin", "pct"), ("EBIT margin", "ebit_margin", "pct"),
        ("Profit before tax margin", "pbt_margin", "pct"), ("Net margin", "net_margin", "pct"),
        "Other",
        (f"EBITDA, {current().label}", "ebitda", "money"), ("Effective tax rate", "effective_tax_rate", "pct"),
        ("Other income / profit before tax", "other_income_to_pbt", "pct"),
        ("Operating leverage (EBITDA growth / revenue growth)", "operating_leverage", "x"),
    ], head="Common-size statement of profit and loss")
    if t:
        story += [Spacer(1, 4), t]


def _returns(rep, story):
    _section("3. Returns and DuPont analysis", story)
    _para(cm.returns(rep), story)
    _chart(ch.lines(rep, "Returns", [("roe", "Return on equity"), ("roce", "Return on capital employed"),
                                     ("roa", "Return on assets")], "pct"), story)
    _chart(ch.dupont(rep), story)
    t = _year_table(rep, [
        "Three steps",
        ("Net margin", "net_margin", "pct"), ("Asset turnover", "asset_turnover", "x"),
        ("Equity multiplier", "equity_multiplier", "x"), ("Return on equity", "dupont_roe", "pct"),
        "Five steps",
        ("Tax burden (net profit / PBT)", "tax_burden", "x"), ("Interest burden (PBT / EBIT)", "interest_burden", "x"),
        ("EBIT margin", "ebit_margin", "pct"), ("Asset turnover", "asset_turnover", "x"),
        ("Equity multiplier", "equity_multiplier", "x"),
        "Other returns",
        ("Return on assets", "roa", "pct"), ("Return on capital employed", "roce", "pct"),
    ], head="DuPont analysis")
    if t:
        story += [Spacer(1, 4), t]
    rows = [["Change in return on equity", "ROE change", "Net margin", "Asset turnover", "Equity multiplier"]]
    for a, b in zip(rep.years, rep.years[1:]):
        split = dupont_attribution(b.ratios, a.ratios)
        if split:
            rows.append([f"FY{a.fiscal_year} to FY{b.fiscal_year}", _pts(sum(split.values()))]
                        + [_pts(split[k]) for k in ("net_margin", "asset_turnover", "equity_multiplier")])
    if len(rows) > 1:
        col = (WIDTH - LABEL_W) / 4
        story += [KeepTogether([Paragraph("What changed return on equity", ST["h2"]),
                                _table(rows, [LABEL_W] + [col] * 4),
                                Paragraph("Each factor's share of the change in ROE, in percentage points, in "
                                          "proportion to its log change.", ST["small"])])]


def _share_of_assets(key):
    def get(y):
        v, ta = value(y, key), y.figures.get("total_assets")
        return None if v is None or not ta else v / ta
    return get


def _balance(rep, story):
    _section("4. Balance sheet and working capital", story)
    _para(cm.balance(rep), story)
    _chart(ch.stacked(rep, f"Assets, {current().label}", [("non_current_assets", "Non-current assets"),
                                                  ("inventories", "Inventories"), ("trade_receivables", "Receivables"),
                                                  ("cash", "Cash"), ("other_current_assets", "Other current assets")]),
           story)
    _chart(ch.stacked(rep, f"Funding, {current().label}", [("total_equity", "Equity"),
                                                   ("borrowings_non_current", "Borrowings, non-current"),
                                                   ("borrowings_current", "Borrowings, current"),
                                                   ("other_liabilities", "Other liabilities")]), story)
    t = _year_table(rep, [
        "Assets",
        ("Non-current assets", _share_of_assets("non_current_assets"), "pct"),
        ("Inventories", _share_of_assets("inventories"), "pct"),
        ("Trade receivables", _share_of_assets("trade_receivables"), "pct"),
        ("Cash and cash equivalents", _share_of_assets("cash"), "pct"),
        ("Other current assets", _share_of_assets("other_current_assets"), "pct"),
        "Equity and liabilities",
        ("Total equity", _share_of_assets("total_equity"), "pct"),
        ("Borrowings, non-current", _share_of_assets("borrowings_non_current"), "pct"),
        ("Borrowings, current", _share_of_assets("borrowings_current"), "pct"),
        ("Other liabilities", _share_of_assets("other_liabilities"), "pct"),
    ], head="Common-size balance sheet, % of total assets")
    if t:
        story += [Spacer(1, 4), t]
    _chart(ch.lines(rep, "Working capital, days of revenue", [("receivable_days", "Receivable days"),
                                                               ("inventory_days", "Inventory days")], "days"), story, 8)
    t = _year_table(rep, [
        ("Receivable days", "receivable_days", "days"), ("Inventory days", "inventory_days", "days"),
        (f"Net working capital, {current().label}", "net_working_capital", "money"),
        ("Net working capital / revenue", "nwc_to_revenue", "pct"),
        ("Asset turnover", "asset_turnover", "x"), ("Non-current asset turnover", "non_current_asset_turnover", "x"),
    ], head="Efficiency")
    if t:
        story += [Spacer(1, 4), t]


def _solvency(rep, story):
    _section("5. Liquidity and solvency", story)
    _para(cm.solvency(rep), story)
    _chart(ch.lines(rep, "Liquidity (dashed line: 1.0x)", [("current_ratio", "Current ratio"),
                                                            ("quick_ratio", "Quick ratio"),
                                                            ("cash_ratio", "Cash ratio")], "x", ref=1.0), story)
    _chart(ch.grouped(rep, f"Borrowings and cash, {current().label}", [("total_debt", "Borrowings"), ("cash", "Cash"),
                                                               ("net_debt", "Net debt")], "money"), story)
    _chart(ch.lines(rep, "Leverage", [("debt_to_equity", "Debt to equity"),
                                      ("net_debt_to_equity", "Net debt to equity"),
                                      ("net_debt_to_ebitda", "Net debt / EBITDA")], "x"), story)
    t = _year_table(rep, [
        "Liquidity",
        ("Current ratio", "current_ratio", "x"), ("Quick ratio", "quick_ratio", "x"), ("Cash ratio", "cash_ratio", "x"),
        "Leverage",
        (f"Borrowings, {current().label}", "total_debt", "money"), (f"Cash, {current().label}", "cash", "money"),
        (f"Net debt, {current().label}", "net_debt", "money"), ("Debt to equity", "debt_to_equity", "x"),
        ("Net debt to equity", "net_debt_to_equity", "x"), ("Net debt / EBITDA", "net_debt_to_ebitda", "x"),
        ("Borrowings / total assets", "debt_to_assets", "pct"), ("Equity / total assets", "equity_ratio", "pct"),
        ("Interest coverage (EBIT / finance costs)", "interest_coverage", "x"),
    ], head="Liquidity and solvency")
    if t:
        story += [Spacer(1, 4), t]


def _cash(rep, story):
    _section("6. Cash flow and earnings quality", story)
    _para(cm.cash(rep), story)
    _chart(ch.grouped(rep, f"Profit and cash, {current().label}", [("net_profit", "Net profit"),
                                                           ("operating_cash_flow", "Cash from operations"),
                                                           ("capex", "Capital expenditure"),
                                                           ("free_cash_flow", "Free cash flow")], "money"), story)
    _chart(ch.lines(rep, "Cash conversion and reinvestment (dashed line: 1.0x)",
                    [("cfo_to_net_profit", "Cash from operations / net profit"),
                     ("capex_to_depreciation", "Capital expenditure / depreciation")], "x", ref=1.0), story)
    t = _year_table(rep, [
        (f"Cash from operations, {current().label}", "operating_cash_flow", "money"),
        (f"Capital expenditure, {current().label}", "capex", "money"),
        (f"Free cash flow, {current().label}", "free_cash_flow", "money"),
        ("Cash from operations / revenue", "cfo_margin", "pct"), ("Free cash flow / revenue", "fcf_margin", "pct"),
        ("Capital expenditure / revenue", "capex_to_revenue", "pct"),
        ("Capital expenditure / depreciation", "capex_to_depreciation", "x"),
        ("Cash from operations / net profit", "cfo_to_net_profit", "x"),
        ("Accruals ratio", "accruals_ratio", "pct"),
    ], head="Cash flow")
    if t:
        story += [Spacer(1, 4), t]


def _scores(rep, story):
    years = [y for y in rep.years if y.ratios.get("piotroski_signals")]
    _section("7. Scores", story)
    if years:
        rows = [["Piotroski F-score test"] + [f"FY{y.fiscal_year}" for y in years]]
        for key, name in SIGNALS.items():
            vals = [y.ratios["piotroski_signals"].get(key) for y in years]
            rows.append([name] + ["n/a" if v is None else ("Yes" if v else "No") for v in vals])
        rows.append(["Score"] + [fmt(y.ratios.get("piotroski_f"), "int") for y in years])
        col = (WIDTH - LABEL_W) / len(years)
        t = _table(rows, [LABEL_W] + [col] * len(years), bands=[len(rows) - 1])
        story += [t, Paragraph("Each test met scores one point. n/a: a figure the test needs was not extracted or "
                               "was held back; the score counts the tests that can be computed.", ST["small"])]
    else:
        _para("The Piotroski F-score needs two consecutive years of figures.", story)
    _para("Altman Z'' is not computed: it needs retained earnings (other equity), which is not among the 23 "
          "extracted line items.", story, "small")


def _group(rep, story):
    text = cm.group(rep)
    result = ch.scopes(rep)
    if not text and result is None:
        return
    _section("8. Parent company and group", story)
    _para(text, story)
    _chart(result, story)
    other = {y.fiscal_year: y for y in rep.other_scope}
    common = [y for y in rep.years if y.fiscal_year in other]
    if common:
        y = common[-1]
        o = other[y.fiscal_year]
        cons, stand = (y, o) if rep.scope == "consolidated" else (o, y)
        rows = [[f"FY{y.fiscal_year}, {current().label}", "Standalone", "Consolidated", "Standalone share"]]
        for key, name in FIGURES:
            s, c = stand.figures.get(key), cons.figures.get(key)
            if s is None and c is None:
                continue
            rows.append([name, fmt(s, "money"), fmt(c, "money"),
                         fmt(s / c, "pct") if s is not None and c and c > 0 and s >= 0 else "–"])
        col = (WIDTH - LABEL_W) / 3
        story += [Spacer(1, 4), _table(rows, [LABEL_W] + [col] * 3)]


def _peers(rep, story):
    if not rep.peers:
        return
    _section("9. Comparison with the other companies", story)
    _para(cm.peers(rep), story)
    _chart(ch.peers(rep), story)
    cols = sorted([rep.focus] + rep.peers, key=lambda y: y.company)
    head = ["Latest year"] + [f"{short_name(y.company)}\nFY{y.fiscal_year}" for y in cols] + ["Rank"]
    rows = [head]
    extra = [("revenue_growth", "Revenue growth", "pct", True), ("roa", "Return on assets", "pct", True),
             ("quick_ratio", "Quick ratio", "x", True), ("net_debt_to_ebitda", "Net debt / EBITDA", "x", False),
             ("interest_coverage", "Interest coverage", "x", True),
             ("receivable_days", "Receivable days", "days", False), ("inventory_days", "Inventory days", "days", False),
             ("fcf_margin", "Free cash flow margin", "pct", True), ("piotroski_f", "Piotroski F-score", "int", True)]
    for key, name, kind, higher in PEER_METRICS + extra:
        vals = [value(y, key) for y in cols]
        if all(v is None for v in vals):
            continue
        r = cm.rank(rep, key, higher)
        rows.append([name] + [fmt(v, kind) for v in vals] + [f"{r[0]} of {r[1]}" if r else "–"])
    label = 46 * mm
    col = (WIDTH - label - 16 * mm) / len(cols)
    t = _table(rows, [label] + [col] * len(cols) + [16 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (1 + cols.index(rep.focus), 0), (1 + cols.index(rep.focus), -1),
                            colors.HexColor(BAND))]))
    story += [Spacer(1, 4), t, Paragraph(f"Rank of {rep.company} (shaded) among companies with the figure; lower "
                                         "is better for debt, net debt and days. The companies' latest years "
                                         "differ where a later report has not been processed.", ST["small"])]


def _valuation(rep, story):
    v, rel = rep.valuation, rep.relative
    if v is None:
        return
    _section("10. Market valuation", story)
    _para(cm.valuation(rep), story)
    kinds = {"pe": "x", "pb": "x", "ev_ebitda": "x", "ev_revenue": "x", "fcf_yield": "pct"}
    rows = [[""] + [LABELS[k] for k in MULTIPLES]]
    own = [v] + sorted(rep.peer_values, key=lambda p: p.company)
    for x in own:
        rows.append([f"{short_name(x.company)}, FY{x.fiscal_year}"] + [fmt(x.multiples[k], kinds[k]) for k in MULTIPLES])
    if rel and rep.peer_values:
        rows.append(["Peer median"] + [fmt(rel.median[k], kinds[k]) for k in MULTIPLES])
        rows.append([f"{short_name(rep.company)} against the median"] +
                    [("–" if rel.premium[k] is None else f"{rel.premium[k]:+.0%}") for k in MULTIPLES])
    label = 52 * mm
    t = _table(rows, [label] + [(WIDTH - label) / len(MULTIPLES)] * len(MULTIPLES),
               bands=[len(own) + 1] if rel and rep.peer_values else ())
    t.setStyle(TableStyle([("BACKGROUND", (0, 1), (-1, 1), colors.HexColor(BAND))]))
    notes = " ".join(f"{short_name(x.company)}: {n}." for x in own for n in x.notes)
    story += [Spacer(1, 4), KeepTogether([t, Paragraph(
        f"Share prices from Yahoo Finance on {v.quote.as_of}; FCF is cash from operations less capex; multiples are trailing, today's price over the "
        "latest annual figures. Enterprise value is market capitalisation plus borrowings less cash and cash "
        "equivalents. Peers are the listed companies of the same sector with figures in FinSight, from their "
        "audited XBRL filings. " + notes + " Not investment advice.", ST["small"])])]


def _flags(rep, story):
    _section(f"{11 if rep.valuation else 10}. Red flags and watch list", story)
    _para("Red flags are conditions that often precede trouble; the watch list holds milder conditions worth a "
          "closer look. Both are computed from the figures by fixed rules.", story, "small")
    rows = [["Year", "Kind", "Condition"]]
    for y in reversed(rep.years):
        rows += [[f"FY{y.fiscal_year}", "Red flag", Paragraph(f, ST["cell"])] for f in y.red_flags]
        rows += [[f"FY{y.fiscal_year}", "Watch", Paragraph(w, ST["cell"])] for w in y.watch]
    if len(rows) > 1:
        story.append(_table(rows, [18 * mm, 20 * mm, WIDTH - 38 * mm], numeric=False))
    else:
        _para("None on the available figures.", story)


def _appendix(rep, story):
    years = rep.years
    story += [CondPageBreak(120 * mm), Paragraph("Appendix A. Figures and their sources", ST["h1"])]
    col = (WIDTH - LABEL_W) / len(years)
    rows = [[f"{current().label}"] + [f"FY{y.fiscal_year}" for y in years]]
    for key, name in FIGURES:
        if not any(y.figures.get(key) is not None for y in years):
            continue
        cells = [name]
        for y in years:
            v = y.figures.get(key)
            cells.append("–" if v is None else fmt(v, "money") + ("*" if y.sources[key].prior_year_column else ""))
        rows.append(cells)
    story.append(_table(rows, [LABEL_W] + [col] * len(years)))
    lines = "<br/>".join(f"FY{fy}: " + "; ".join(refs) for fy, refs in rep.sources_by_year().items() if refs)
    story += [Spacer(1, 3), Paragraph("Sources (printed page numbers of each annual report). * figure read from the "
                                      "prior-year column of the following year's report. – not available or held "
                                      "back by validation.<br/>" + lines, ST["small"])]

    if rep.held_back:
        rows = [["Report", "Statement", "Check failed"]]
        for h in rep.held_back:
            rows.append([h.doc_id.replace("_", " "), Paragraph(h.statement, ST["cell"]), Paragraph(h.message, ST["cell"])])
        story += [Paragraph("Appendix B. Figures held back by validation", ST["h1"]),
                  Paragraph("These extracted figures failed an accounting check and are left out of every table, "
                            "chart and measure in this report.", ST["small"]), Spacer(1, 3),
                  _table(rows, [34 * mm, 38 * mm, WIDTH - 72 * mm], numeric=False)]

    rows = [["Measure", "Definition"]] + [[Paragraph(a, ST["cell"]), Paragraph(b, ST["cell"])] for a, b in DEFINITIONS]
    story += [CondPageBreak(50 * mm), Paragraph("Appendix C. Definitions", ST["h1"]),
              _table(rows, [46 * mm, WIDTH - 46 * mm], numeric=False)]

    story += [Paragraph("Appendix D. How these numbers were produced", ST["h1"]), Paragraph(
        "Each annual report was read page by page; a page classifier found the balance sheet, statement of profit "
        "and loss and cash flow statement, and a fine-tuned Qwen3.5-2B model extracted 23 line items from them. "
        "On annual-report pages it was never trained on, the model reproduced 97.8% of figures exactly "
        "(Tata Motors test set). Extracted figures are checked against accounting identities, and figures "
        "that fail are held back. Every measure, chart and commentary sentence is computed in Python from the "
        "extracted figures; the language model performs no arithmetic and writes only the summary on the first "
        "page. On some statements the model read the current tax line rather than total tax, so the effective tax "
        "rate is approximate.", ST["body"])]


def render(rep: CompanyReport, summary: Summary) -> bytes:
    with using(rep.money):
        return _render(rep, summary)


def _render(rep: CompanyReport, summary: Summary) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title=f"{rep.company}: annual report analysis", author="FinSight")
    story = []
    _front(rep, summary, story)
    story.append(PageBreak())
    for section in (_growth, _profitability, _returns, _balance, _solvency, _cash, _scores, _group, _peers,
                    _valuation, _flags):
        section(rep, story)
    _appendix(rep, story)
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
