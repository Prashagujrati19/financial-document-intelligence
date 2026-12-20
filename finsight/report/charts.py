"""Charts for the company report, drawn with matplotlib as PNG.

Each function takes a CompanyReport and returns (png, height / width) or None
when the figures it needs are missing. Colours follow one categorical order;
every chart sits beside a table with the same numbers.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from finsight.report.data import CompanyReport  # noqa: E402
from finsight.report.money import current  # noqa: E402
from finsight.report.summary import amount  # noqa: E402

TEXT, MUTED = "#191919", "#666666"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
LIGHT = "#84b9f3"      # prior-year-column figures
PEER = "#c4c9cf"       # other companies in the peer chart
ON_DARK = {"#257de0"}  # fills that need white labels
W = 7.2


def value(year, key):
    if key in year.figures:
        return year.figures[key]
    return year.ratios.get(key)


def fmt(v, kind: str) -> str:
    if v is None:
        return "–"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "x":
        return f"{v:.2f}x"
    if kind == "days":
        return f"{v:.0f}"
    if kind == "int":
        return str(int(v))
    return amount(v)


def _scale(v, kind):
    return v * 100 if kind == "pct" else v


def _axis_fmt(kind):
    if kind == "pct":
        return FuncFormatter(lambda v, _: f"{v:.0f}%")
    if kind == "x":
        return FuncFormatter(lambda v, _: f"{v:.1f}x")
    if kind == "days":
        return FuncFormatter(lambda v, _: f"{v:.0f}")
    return FuncFormatter(lambda v, _: amount(v))


def _png(fig, w, h):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf, h / w


def _style(ax, title=None):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors=MUTED, length=0, labelsize=7)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")


def _legend(ax, n):
    if n >= 2:
        ax.legend(frameon=False, fontsize=7, ncol=min(n, 5), loc="upper left", bbox_to_anchor=(0, -0.13),
                  handlelength=1.2, columnspacing=1.2)


def _fy(years):
    return [f"FY{y}" for y in years]


# ---- generic forms -------------------------------------------------------------------------------

def lines(rep: CompanyReport, title: str, keys, kind: str, ref: float | None = None, h: float = 2.3):
    series = []
    for key, name in keys:
        pts = [(y.fiscal_year, value(y, key)) for y in rep.years if value(y, key) is not None]
        if len(pts) >= 2:
            series.append((name, pts))
    if not series:
        return None
    fig, ax = plt.subplots(figsize=(W, h))
    ends = []
    for i, (name, pts) in enumerate(series):
        xs, ys = zip(*pts)
        ax.plot(xs, [_scale(v, kind) for v in ys], color=SERIES[i], linewidth=2, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=1, label=name, zorder=3)
        ends.append([_scale(ys[-1], kind), fmt(ys[-1], kind), xs[-1]])
    if ref is not None:
        ax.axhline(_scale(ref, kind), color="#999999", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.08
    ends.sort(key=lambda e: e[0])
    for j in range(1, len(ends)):            # keep end labels apart
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + gap)
    for yv, text, xv in ends:
        ax.annotate(text, (xv, yv), xytext=(7, 0), textcoords="offset points", fontsize=7, color=TEXT,
                    va="center")
    years = sorted({x for _, pts in series for x, _ in pts})
    ax.set_xticks(years, _fy(years))
    ax.set_xlim(years[0] - 0.3, years[-1] + 0.55)
    ax.yaxis.set_major_formatter(_axis_fmt(kind))
    _style(ax, title)
    _legend(ax, len(series))
    fig.tight_layout()
    return _png(fig, W, h)


def grouped(rep: CompanyReport, title: str, keys, kind: str, h: float = 2.4, years=None):
    years = years or rep.years
    data = [(name, [value(y, key) for y in years]) for key, name in keys]
    data = [(n, vs) for n, vs in data if any(v is not None for v in vs)]
    if not data or not years:
        return None
    n = len(data)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(W, h))
    label_all = n * len(years) <= 12
    for i, (name, vs) in enumerate(data):
        for j, v in enumerate(vs):
            if v is None:
                continue
            x = j - 0.4 + width * (i + 0.5)
            ax.bar(x, _scale(v, kind), width=width, color=SERIES[i], edgecolor="white", linewidth=1,
                   label=name if j == next(k for k, w in enumerate(vs) if w is not None) else None, zorder=2)
            if label_all or j == len(years) - 1:
                ax.annotate(fmt(v, kind), (x, _scale(v, kind)), xytext=(0, 2 if v >= 0 else -2),
                            textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top",
                            fontsize=6.3, color=TEXT)
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_xticks(range(len(years)), _fy([y.fiscal_year for y in years]))
    ax.yaxis.set_major_formatter(_axis_fmt(kind))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - (hi - lo) * 0.05 if lo < 0 else lo, hi + (hi - lo) * 0.08)
    _style(ax, title)
    ax.spines["bottom"].set_visible(False)
    _legend(ax, n)
    fig.tight_layout()
    return _png(fig, W, h)


def stacked(rep: CompanyReport, title: str, keys, percent: bool = False, h: float = 2.6):
    years, cols = [], []
    for y in rep.years:
        vs = [value(y, k) for k, _ in keys]
        if any(v is None or v < 0 for v in vs) or sum(vs) <= 0:
            continue
        years.append(y.fiscal_year)
        cols.append(vs)
    if not years:
        return None
    fig, ax = plt.subplots(figsize=(W, h))
    bottoms = [0.0] * len(years)
    for i, (key, name) in enumerate(keys):
        for j, vs in enumerate(cols):
            total = sum(vs)
            v = vs[i] / total * 100 if percent else vs[i]
            ax.bar(j, v, bottom=bottoms[j], width=0.55, color=SERIES[i], edgecolor="white", linewidth=1.2,
                   label=name if j == 0 else None, zorder=2)
            share = vs[i] / total
            if share >= 0.07:
                ax.text(j, bottoms[j] + v / 2, f"{share * 100:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="white" if SERIES[i] in ON_DARK else TEXT)
            bottoms[j] += v
    if not percent:
        for j, b in enumerate(bottoms):
            ax.annotate(amount(b), (j, b), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5,
                        color=TEXT)
    ax.set_xticks(range(len(years)), _fy(years))
    ax.yaxis.set_major_formatter(_axis_fmt("pct" if percent else "money"))
    if percent:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_ylim(0, 100)
    _style(ax, title)
    _legend(ax, len(keys))
    fig.tight_layout()
    return _png(fig, W, h)


# ---- specific charts ---------------------------------------------------------------------------

def revenue_profit(rep: CompanyReport):
    h = 2.3
    fig, axes = plt.subplots(1, 2, figsize=(W, h))
    for ax, (key, title) in zip(axes, (("revenue", f"Revenue from operations, {current().label}"),
                                       ("net_profit", f"Net profit, {current().label}"))):
        vals = [y.figures.get(key) for y in rep.years]
        for i, y in enumerate(rep.years):
            v = vals[i]
            if v is None:
                continue
            prior = y.sources.get(key) is not None and y.sources[key].prior_year_column
            ax.bar(i, v, width=0.6, color=LIGHT if prior else SERIES[0], zorder=2)
            ax.annotate(amount(v), (i, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7,
                        color=TEXT)
        ax.set_xticks(range(len(rep.years)), _fy([y.fiscal_year for y in rep.years]))
        ax.set_yticks([])
        _style(ax, title)
        ax.yaxis.grid(False)
        known = [v for v in vals if v is not None] or [1]
        ax.set_ylim(min(0, min(known)), max(known) * 1.15 if max(known) > 0 else 1)
    fig.tight_layout()
    return _png(fig, W, h)


def waterfall(rep: CompanyReport):
    """From revenue to net profit for the latest year with the figures."""
    for y in reversed(rep.years):
        f, r = y.figures, y.ratios
        if all(f.get(k) is not None for k in ("revenue", "profit_before_tax", "net_profit", "total_expenses")):
            break
    else:
        return None
    steps = [("Revenue", f["revenue"], "total")]
    if f.get("other_income") is not None:
        steps.append(("Other\nincome", f["other_income"], "delta"))
    parts = [("Materials", f.get("cost_of_materials")), ("Employee\ncosts", f.get("employee_expense")),
             ("Other\ncosts", r.get("other_costs")), ("Depreciation", f.get("depreciation")),
             ("Finance\ncosts", f.get("finance_costs"))]
    if all(v is not None for _, v in parts):
        steps += [(name, -v, "delta") for name, v in parts]
    else:
        steps.append(("Total\nexpenses", -f["total_expenses"], "delta"))
    running = sum(v for _, v, _ in steps)
    rest = f["profit_before_tax"] - running
    if abs(rest) > 0.002 * f["revenue"]:
        steps.append(("Exceptional\nand other", rest, "delta"))
    steps.append(("Profit\nbefore tax", f["profit_before_tax"], "total"))
    tax = f.get("tax_expense")
    if tax is not None:
        steps.append(("Tax", -tax, "delta"))
        rest = f["net_profit"] - (f["profit_before_tax"] - tax)
        if abs(rest) > 0.002 * f["revenue"]:
            steps.append(("Associates,\ndiscontinued", rest, "delta"))
    steps.append(("Net profit", f["net_profit"], "total"))

    h = 2.7
    fig, ax = plt.subplots(figsize=(W, h))
    level = 0.0
    for i, (name, v, kind) in enumerate(steps):
        if kind == "total":
            bottom, height, color = 0, v, SERIES[0]
            level = v
        else:
            bottom, height = (level, v) if v >= 0 else (level + v, -v)
            color = SERIES[2] if v >= 0 else SERIES[1]
            level += v
        ax.bar(i, height, bottom=bottom, width=0.62, color=color, zorder=2)
        top = bottom + height
        label = amount(v) if kind == "total" else ("+" if v >= 0 else "") + amount(v)
        ax.annotate(label, (i, top), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.2,
                    color=TEXT)
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=6.3)
    ax.yaxis.set_major_formatter(_axis_fmt("money"))
    _style(ax, f"From revenue to net profit, FY{y.fiscal_year}, {current().label}")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="Total"), Patch(color=SERIES[2], label="Adds"),
                       Patch(color=SERIES[1], label="Deducts")], frameon=False, fontsize=7, ncol=3,
              loc="upper left", bbox_to_anchor=(0, -0.2))
    fig.tight_layout()
    return _png(fig, W, h)


def dupont(rep: CompanyReport):
    panels = [("net_margin", "Net margin", "pct"), ("asset_turnover", "Asset turnover", "x"),
              ("equity_multiplier", "Equity multiplier", "x"), ("roe", "Return on equity", "pct")]
    data = [(name, kind, [(y.fiscal_year, value(y, k)) for y in rep.years if value(y, k) is not None])
            for k, name, kind in panels]
    if sum(len(pts) >= 2 for _, _, pts in data) < 3:
        return None
    h = 1.9
    fig, axes = plt.subplots(1, 4, figsize=(W, h))
    for ax, (name, kind, pts), sign in zip(axes, data, ("x", "x", "=", "")):
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, [_scale(v, kind) for v in ys], color=SERIES[0], linewidth=2, marker="o", markersize=4,
                    markeredgecolor="white", markeredgewidth=1, zorder=3)
            for xv, yv in pts:
                ax.annotate(fmt(yv, kind), (xv, _scale(yv, kind)), xytext=(0, 5), textcoords="offset points",
                            ha="center", fontsize=6.2, color=TEXT)
            ax.set_xticks(xs, [f"FY{str(x)[2:]}" for x in xs])
            ax.set_xlim(xs[0] - 0.4, xs[-1] + 0.4)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - (hi - lo) * 0.15, hi + (hi - lo) * 0.3)
        ax.set_yticks([])
        _style(ax, name)
        ax.yaxis.grid(False)
        ax.title.set_fontsize(7.5)
    fig.suptitle("DuPont: net margin x asset turnover x equity multiplier = return on equity", fontsize=8.5,
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return _png(fig, W, h)


def short_name(company: str) -> str:
    return (company.replace("(Commercial Vehicles)", "CV").replace("Commercial Vehicles", "CV")
            .replace("Passenger Vehicles", "PV").replace("Mahindra & Mahindra", "M&M"))


PEER_METRICS = [("roe", "Return on equity", "pct", True), ("roce", "Return on capital employed", "pct", True),
                ("ebitda_margin", "EBITDA margin", "pct", True), ("net_margin", "Net margin", "pct", True),
                ("asset_turnover", "Asset turnover", "x", True), ("current_ratio", "Current ratio", "x", True),
                ("debt_to_equity", "Debt to equity", "x", False),
                ("cfo_to_net_profit", "Cash from operations / net profit", "x", True)]


def peers(rep: CompanyReport):
    if not rep.peers:
        return None
    rows = sorted([rep.focus] + rep.peers, key=lambda y: y.company)
    h = 3.6
    fig, axes = plt.subplots(2, 4, figsize=(W, h))
    for idx, (ax, (key, name, kind, _)) in enumerate(zip(axes.flat, PEER_METRICS)):
        for i, y in enumerate(rows):
            v = value(y, key)
            if v is None:
                continue
            ax.barh(i, _scale(v, kind), height=0.62, color=SERIES[0] if y.company == rep.company else PEER,
                    zorder=2)
            ax.annotate(fmt(v, kind), (_scale(v, kind), i), xytext=(2 if v >= 0 else -2, 0),
                        textcoords="offset points", va="center", ha="left" if v >= 0 else "right",
                        fontsize=5.8, color=TEXT)
        ax.set_yticks(range(len(rows)), [short_name(y.company) for y in rows] if idx % 4 == 0 else [""] * len(rows),
                      fontsize=6.3)
        ax.invert_yaxis()
        ax.set_xticks([])
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.tick_params(length=0, colors=TEXT)
        ax.set_title(name, fontsize=7, color=TEXT, loc="left")
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, 0), hi + (hi - lo) * 0.3)
    fig.tight_layout()
    return _png(fig, W, h)


def scopes(rep: CompanyReport):
    other = {y.fiscal_year: y for y in rep.other_scope}
    years = [y for y in rep.years if y.fiscal_year in other]
    if not years:
        return None
    h = 2.3
    fig, axes = plt.subplots(1, 2, figsize=(W, h))
    names = (rep.scope.capitalize(), rep.other_scope_name.capitalize())
    for ax, (key, title) in zip(axes, (("revenue", f"Revenue from operations, {current().label}"),
                                       ("net_profit", f"Net profit, {current().label}"))):
        for j, y in enumerate(years):
            for i, src in enumerate((y, other[y.fiscal_year])):
                v = src.figures.get(key)
                if v is None:
                    continue
                x = j - 0.2 + 0.4 * i
                ax.bar(x, v, width=0.4, color=SERIES[i], edgecolor="white", linewidth=1, zorder=2,
                       label=names[i] if j == 0 else None)
                ax.annotate(amount(v), (x, v), xytext=(0, 2), textcoords="offset points", ha="center",
                            fontsize=5.8, color=TEXT)
        ax.set_xticks(range(len(years)), _fy([y.fiscal_year for y in years]))
        ax.yaxis.set_major_formatter(_axis_fmt("money"))
        _style(ax, title)
        _legend(ax, 2)
    fig.tight_layout()
    return _png(fig, W, h)
