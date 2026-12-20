"""Render a company report as a PDF.

    pdf_bytes = render(gather(store, "Maruti Suzuki"), write(rep))

Sections: summary, headline figures, charts, key figures with their source pages,
ratios, red flags, figures held back by validation, and how the numbers were
produced. Amounts are INR crore with Indian digit grouping, as in the reports.
"""

from __future__ import annotations

import io
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_RIGHT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)

from finsight.report.data import CompanyReport  # noqa: E402
from finsight.report.summary import Summary, crore, pct, times  # noqa: E402

TEXT, MUTED, LINE, ACCENT = "#191919", "#666666", "#d9dee4", "#1f5f99"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]

FIGURES = [
    ("revenue", "Revenue from operations"), ("other_income", "Other income"),
    ("total_expenses", "Total expenses"), ("profit_before_tax", "Profit before tax"),
    ("net_profit", "Net profit"), ("total_assets", "Total assets"), ("total_equity", "Total equity"),
    ("borrowings_non_current", "Borrowings, non-current"), ("borrowings_current", "Borrowings, current"),
    ("current_assets", "Current assets"), ("current_liabilities", "Current liabilities"),
    ("cash", "Cash and cash equivalents"), ("operating_cash_flow", "Cash from operations"),
    ("capex", "Capital expenditure"),
]
RATIOS = [
    ("revenue_growth", "Revenue growth", pct), ("net_profit_growth", "Net profit growth", pct),
    ("ebitda_margin", "EBITDA margin", pct), ("net_margin", "Net margin", pct),
    ("roe", "Return on equity", pct), ("roa", "Return on assets", pct),
    ("roce", "Return on capital employed", pct), ("asset_turnover", "Asset turnover", times),
    ("equity_multiplier", "Equity multiplier", times), ("current_ratio", "Current ratio", times),
    ("quick_ratio", "Quick ratio", times), ("debt_to_equity", "Debt to equity", times),
    ("interest_coverage", "Interest coverage", times),
    ("cfo_to_net_profit", "Cash from operations / net profit", times),
    ("free_cash_flow", "Free cash flow (INR crore)", crore), ("piotroski_f", "Piotroski F-score (0-9)", str),
]


def _styles():
    ss = getSampleStyleSheet()
    base = ParagraphStyle("base", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13.5,
                          textColor=colors.HexColor(TEXT))
    return {
        "title": ParagraphStyle("title", parent=base, fontName="Helvetica-Bold", fontSize=18, leading=22),
        "subtitle": ParagraphStyle("subtitle", parent=base, textColor=colors.HexColor(MUTED), fontSize=10),
        "h2": ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=12, leading=15,
                             spaceBefore=12, spaceAfter=5),
        "body": base,
        "small": ParagraphStyle("small", parent=base, fontSize=7.8, leading=10.5, textColor=colors.HexColor(MUTED)),
        "cell": ParagraphStyle("cell", parent=base, fontSize=8, leading=10),
        "num": ParagraphStyle("num", parent=base, fontSize=8, leading=10, alignment=TA_RIGHT),
        "tile_label": ParagraphStyle("tl", parent=base, fontSize=7.5, leading=9, textColor=colors.HexColor(MUTED)),
        "tile_value": ParagraphStyle("tv", parent=base, fontName="Helvetica-Bold", fontSize=15, leading=18),
    }


def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _axes_style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors=MUTED, length=0, labelsize=7.5)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def _bars(rep: CompanyReport) -> io.BytesIO:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, (key, title) in zip(axes, (("revenue", "Revenue from operations, INR crore"),
                                       ("net_profit", "Net profit, INR crore"))):
        labels = [f"FY{y.fiscal_year}" for y in rep.years]
        values = [y.figures.get(key) for y in rep.years]
        prior = [bool(y.sources.get(key) and y.sources[key].prior_year_column) for y in rep.years]
        for i, (v, pr) in enumerate(zip(values, prior)):
            if v is None:
                continue
            ax.bar(i, v, width=0.6, color="#84b9f3" if pr else SERIES[0], zorder=2)
            ax.text(i, v, f" {crore(v)}", ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")
        ax.set_yticks([])
        _axes_style(ax)
        ax.yaxis.grid(False)
        top = max([v for v in values if v is not None] or [1])
        ax.set_ylim(min(0, min([v for v in values if v is not None] or [0])), top * 1.15)
    fig.tight_layout()
    return _png(fig)


def _returns(rep: CompanyReport) -> io.BytesIO | None:
    keys = [("ebitda_margin", "EBITDA margin"), ("net_margin", "Net margin"), ("roe", "Return on equity"),
            ("roce", "Return on capital employed")]
    series = [(name, [(y.fiscal_year, y.ratios.get(k)) for y in rep.years if y.ratios.get(k) is not None])
              for k, name in keys]
    series = [(n, pts) for n, pts in series if len(pts) >= 2]
    if not series:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    for i, (name, pts) in enumerate(series):
        xs, ys = zip(*pts)
        ax.plot(xs, [v * 100 for v in ys], color=SERIES[i], linewidth=2, marker="o", markersize=4,
                markeredgecolor="white", markeredgewidth=1, label=name, zorder=3)
        ax.annotate(f"{ys[-1] * 100:.1f}%", (xs[-1], ys[-1] * 100), xytext=(6, 0), textcoords="offset points",
                    fontsize=7, color=TEXT, va="center")
    years = sorted({x for _, pts in series for x, _ in pts})
    ax.set_xticks(years, [f"FY{y}" for y in years])
    ax.set_xlim(years[0] - 0.3, years[-1] + 0.6)
    ax.set_ylabel("%", color=MUTED, fontsize=8)
    ax.set_title("Margins and returns", fontsize=8.5, color=TEXT, loc="left")
    _axes_style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=len(series), loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    return _png(fig)


def _table(rows, col_widths, header_rows=1, numeric=True):
    t = Table(rows, colWidths=col_widths, repeatRows=header_rows)
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
        ("FONT", (0, 0), (-1, header_rows - 1), "Helvetica-Bold", 8),
        ("TEXTCOLOR", (0, 0), (-1, header_rows - 1), colors.HexColor(MUTED)),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT" if numeric else "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    t.setStyle(TableStyle(style))
    return t


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(18 * mm, 10 * mm, "FinSight. Figures extracted from annual reports; not investment advice.")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def render(rep: CompanyReport, summary: Summary) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title=f"{rep.company}: annual report analysis",
                            author="FinSight")
    width = A4[0] - 36 * mm
    y, years = rep.latest, rep.years
    story = []

    span = f"FY{years[0].fiscal_year}" + (f"–FY{years[-1].fiscal_year}" if len(years) > 1 else "")
    story += [Paragraph(rep.company, st["title"]),
              Paragraph(f"Annual report analysis, {span}, {rep.scope} statements. "
                        f"Prepared {date.today():%d %B %Y}.", st["subtitle"]), Spacer(1, 8)]

    # summary
    story.append(Paragraph("Summary", st["h2"]))
    story.append(Paragraph(summary.text, st["body"]))
    note = ("Written by Qwen3.5-2B from the figures in this report; every number in it, and every "
            "rise or fall it describes, was checked against them, and sentences that did not match were removed."
            if summary.written_by == "model" else "Generated from the figures in this report.")
    story += [Spacer(1, 3), Paragraph(note, st["small"])]

    # headline tiles
    r = y.ratios
    tiles = [("Revenue (INR crore)", crore(y.figures["revenue"]) if y.figures.get("revenue") is not None else "–"),
             ("Net profit (INR crore)", crore(y.figures["net_profit"]) if y.figures.get("net_profit") is not None else "–"),
             ("Net margin", pct(r["net_margin"]) if r.get("net_margin") is not None else "–"),
             ("Return on equity", pct(r["roe"]) if r.get("roe") is not None else "–")]
    tile_cells = [[Paragraph(f"{label}, FY{y.fiscal_year}", st["tile_label"]) for label, _ in tiles],
                  [Paragraph(value, st["tile_value"]) for _, value in tiles]]
    tt = Table(tile_cells, colWidths=[width / 4] * 4)
    tt.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
                            ("INNERGRID", (0, 0), (-1, -1), 0, colors.white),
                            ("LINEAFTER", (0, 0), (2, -1), 0.4, colors.HexColor(LINE)),
                            ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 1), (-1, 1), 6)]))
    story += [Spacer(1, 10), tt, Spacer(1, 10)]

    # charts
    story.append(Image(_bars(rep), width=width, height=width * 2.4 / 7.2))
    returns = _returns(rep)
    if returns:
        story += [Spacer(1, 4), Image(returns, width=width, height=width * 2.5 / 7.2)]
    if any(s.prior_year_column for yr in years for s in yr.sources.values()):
        story.append(Paragraph("Lighter bars: figures read from the prior-year column of the following year's report.",
                               st["small"]))

    # key figures
    label_w = 52 * mm
    col_w = (width - label_w) / len(years)
    head = ["INR crore"] + [f"FY{yr.fiscal_year}" for yr in years]
    rows = [head]
    for key, name in FIGURES:
        if not any(yr.figures.get(key) is not None for yr in years):
            continue
        row = [name]
        for yr in years:
            v = yr.figures.get(key)
            mark = "*" if v is not None and yr.sources[key].prior_year_column else ""
            row.append("–" if v is None else crore(v) + mark)
        rows.append(row)
    story += [Paragraph("Key figures", st["h2"]), _table(rows, [label_w] + [col_w] * len(years))]
    src = rep.sources_by_year()
    lines = "<br/>".join(f"FY{fy}: " + "; ".join(refs) for fy, refs in src.items() if refs)
    story += [Spacer(1, 4), Paragraph("Sources (printed page numbers of each annual report). "
                                      "* figure read from the prior-year column of the following year's report. "
                                      "– not available or held back by validation.<br/>" + lines, st["small"])]

    # ratios
    rows = [["Ratio"] + [f"FY{yr.fiscal_year}" for yr in years]]
    for key, name, fmt in RATIOS:
        if not any(yr.ratios.get(key) is not None for yr in years):
            continue
        rows.append([name] + ["–" if yr.ratios.get(key) is None else fmt(yr.ratios[key]) for yr in years])
    story.append(KeepTogether([Paragraph("Ratios", st["h2"]), _table(rows, [label_w] + [col_w] * len(years))]))
    story.append(Paragraph("Ratios use average balances where the opening balance is known. EBITDA is profit before "
                           "tax plus finance costs and depreciation, less other income.", st["small"]))

    # red flags
    story.append(Paragraph("Red flags", st["h2"]))
    flagged = [yr for yr in reversed(years) if yr.red_flags]
    if flagged:
        for yr in flagged:
            for flag in yr.red_flags:
                story.append(Paragraph(f"FY{yr.fiscal_year}: {flag}", st["body"]))
    else:
        story.append(Paragraph("None on the available figures.", st["body"]))

    # held back
    if rep.held_back:
        rows = [["Report", "Statement", "Check failed"]]
        for h in rep.held_back:
            rows.append([h.doc_id.replace("_", " "), Paragraph(h.statement, st["cell"]), Paragraph(h.message, st["cell"])])
        story.append(KeepTogether([
            Paragraph("Figures held back by validation", st["h2"]),
            Paragraph("These extracted figures failed an accounting check and are left out of every table, chart "
                      "and ratio above.", st["small"]), Spacer(1, 3),
            _table(rows, [34 * mm, 38 * mm, width - 72 * mm], numeric=False)]))

    # method
    story += [Paragraph("How these numbers were produced", st["h2"]), Paragraph(
        "Each annual report was read page by page; a page classifier found the balance sheet, statement of profit "
        "and loss and cash flow statement, and a fine-tuned Qwen3.5-2B model extracted 23 line items from them. "
        "On annual-report pages it was never trained on, the model reproduced 97.8% of figures exactly "
        "(Tata Motors test set). Extracted figures are checked against accounting identities, and figures "
        "that fail are held back. All ratios are computed in Python from the extracted figures; the language "
        "model performs no arithmetic.", st["body"])]

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
