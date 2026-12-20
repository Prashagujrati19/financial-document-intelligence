// One company over the years: headline figures, charts, the figures with their pages,
// ratios, valuation against peers and red flags.
import { $, el, api, enc, analysis, money, fmt, unitWord, countUp, openFigure, docName } from "./core.js";
import { barChart, lineChart } from "./charts.js";

const view = $("#view-company");

export const FIGURES = [
  ["revenue", "Revenue from operations"], ["other_income", "Other income"], ["total_expenses", "Total expenses"],
  ["profit_before_tax", "Profit before tax"], ["net_profit", "Net profit"], ["total_assets", "Total assets"],
  ["total_equity", "Total equity"], ["borrowings_non_current", "Borrowings, non-current"],
  ["borrowings_current", "Borrowings, current"], ["current_assets", "Current assets"],
  ["current_liabilities", "Current liabilities"], ["inventories", "Inventories"], ["cash", "Cash and cash equivalents"],
  ["operating_cash_flow", "Cash from operations"], ["capex", "Capital expenditure"],
];

export const RATIOS = [
  ["revenue_growth", "Revenue growth", "pct"], ["net_profit_growth", "Net profit growth", "pct"],
  ["ebitda_margin", "EBITDA margin", "pct"], ["net_margin", "Net margin", "pct"],
  ["roe", "Return on equity", "pct"], ["roa", "Return on assets", "pct"], ["roce", "Return on capital employed", "pct"],
  ["asset_turnover", "Asset turnover", "x"], ["equity_multiplier", "Equity multiplier", "x"],
  ["current_ratio", "Current ratio", "x"], ["quick_ratio", "Quick ratio", "x"], ["debt_to_equity", "Debt to equity", "x"],
  ["interest_coverage", "Interest coverage", "x"], ["cfo_to_net_profit", "Cash from operations / net profit", "x"],
  ["free_cash_flow", "Free cash flow", "cr"], ["piotroski_f", "Piotroski F-score (0–9)", "int"],
];

const MULTIPLES = [["pe", "P/E", "x"], ["pb", "P/B", "x"], ["ev_ebitda", "EV/EBITDA", "x"],
  ["ev_revenue", "EV/revenue", "x"], ["fcf_yield", "FCF yield", "pct"]];

const has = (v) => v !== null && v !== undefined && !Number.isNaN(v);

// ------------------------------------------------------------------ headline tiles
function tile(name, year, value, kind, currency, change, better = "up", source = null) {
  const valueNode = el("div", { class: "tile-value mono" });
  countUp(valueNode, value, (v) => fmt(v, kind, currency));
  let delta = null;
  if (has(change.value)) {
    const good = better === "up" ? change.value > 0 : change.value < 0;
    const text = change.kind === "pp" ? `${change.value > 0 ? "+" : "−"}${Math.abs(change.value * 100).toFixed(1)} pts`
      : `${change.value > 0 ? "+" : "−"}${Math.abs(change.value * 100).toFixed(1)}%`;
    delta = el("div", { class: `tile-delta ${change.value === 0 ? "" : good ? "good" : "bad"}` },
      el("span", { class: "arrow", "aria-hidden": "true" }, change.value > 0 ? "▲" : change.value < 0 ? "▼" : "–"),
      `${text} vs FY${year - 1}`);
  }
  const node = el(source ? "button" : "div", { class: `tile${source ? " linked" : ""}`, type: source ? "button" : null },
    el("div", { class: "tile-label" }, name), valueNode,
    el("div", { class: "tile-unit" }, kind === "cr" ? `${currency} ${unitWord(currency)}, FY${year}` : `FY${year}`),
    delta);
  if (source) node.addEventListener("click", () => openFigure(source, `${name}, FY${year}`));
  return node;
}

// ------------------------------------------------------------------ the page
let state = { company: null, scope: "consolidated" };

export async function show(params) {
  const [cons, stand] = await Promise.all([analysis("consolidated"), analysis("standalone")]);
  const names = [...new Set([...cons, ...stand].map((r) => r.company))].sort();
  if (!names.length) {
    view.replaceChildren(el("div", { class: "empty" }, el("h1", { class: "display" }, "No companies yet."),
      el("p", { class: "lede" }, "Process an annual report on the overview page and its figures appear here."),
      el("a", { class: "btn primary", href: "#/" }, "Process a report")));
    return;
  }
  state.company = names.includes(params.name) ? params.name : (names.includes(state.company) ? state.company : names[0]);
  if (params.scope) state.scope = params.scope;
  let rows = (state.scope === "consolidated" ? cons : stand).filter((r) => r.company === state.company);
  let fellBack = false;
  if (!rows.length) {   // a company with standalone statements only
    fellBack = true;
    state.scope = state.scope === "consolidated" ? "standalone" : "consolidated";
    rows = (state.scope === "consolidated" ? cons : stand).filter((r) => r.company === state.company);
  }
  const years = rows.sort((a, b) => a.fiscal_year - b.fiscal_year);
  render(names, years, fellBack);
}

function render(names, years, fellBack) {
  const latest = years[years.length - 1];
  const prev = years.length > 1 ? years[years.length - 2] : null;
  const cur = latest.currency || "INR";
  const unit = latest.unit || `${cur} ${unitWord(cur)}`;
  const company = state.company;
  const docs = [...new Set(years.flatMap((y) => Object.values(y.sources).map((s) => s.doc_id)))];
  const go = (scope) => { location.hash = `#/company/${enc(company)}?scope=${scope}`; };

  const scopeSwitch = el("div", { class: "segmented", role: "group", "aria-label": "Statements" },
    ...["consolidated", "standalone"].map((s) => el("button", { type: "button", "aria-pressed": String(s === state.scope),
      onclick: () => go(s) }, s === "consolidated" ? "Consolidated" : "Standalone")));

  // each headline from the latest year that has it, compared with the year before that one
  const at = (get) => {
    for (let i = years.length - 1; i >= 0; i--) if (has(get(years[i]))) return [years[i], i > 0 ? years[i - 1] : null];
    return [latest, prev];
  };
  const figTile = (name, key, growth) => {
    const [y] = at((r) => r.figures[key]);
    return tile(name, y.fiscal_year, y.figures[key] ?? null, "cr", cur, { value: y.ratios[growth] }, "up", y.sources[key]);
  };
  const ratioTile = (name, key, kind, better = "up", relative = false) => {
    const [y, p] = at((r) => r.ratios[key]);
    const d = p && has(y.ratios[key]) && has(p.ratios[key])
      ? (relative ? (y.ratios[key] - p.ratios[key]) / (Math.abs(p.ratios[key]) || 1) : y.ratios[key] - p.ratios[key]) : null;
    return tile(name, y.fiscal_year, y.ratios[key] ?? null, kind, cur, { value: d, kind: relative ? "rel" : "pp" }, better);
  };

  view.replaceChildren(
    el("header", { class: "page-head" },
      el("div", {},
        el("div", { class: "eyebrow" }, "Company"),
        el("h1", { class: "display" }, company),
        el("div", { class: "meta" }, `FY${years[0].fiscal_year}–FY${latest.fiscal_year}  ·  ${docs.length} reports read  ·  ${unit}`,
          fellBack ? el("span", { class: "muted" }, `  ·  only ${state.scope} statements were read`) : null)),
      el("div", { class: "head-actions" }, scopeSwitch,
        el("a", { class: "btn", href: `#/ask?company=${enc(company)}` }, "Ask about it"),
        el("a", { class: "btn primary", href: `#/report?company=${enc(company)}&scope=${state.scope}` }, "PDF report"))),
    el("nav", { class: "tabs", "aria-label": "Companies" }, ...names.map((n) =>
      el("a", { href: `#/company/${enc(n)}?scope=${state.scope}`, class: n === company ? "active" : null }, n))),

    el("div", { class: "tiles" },
      figTile("Revenue", "revenue", "revenue_growth"),
      figTile("Net profit", "net_profit", "net_profit_growth"),
      ratioTile("EBITDA margin", "ebitda_margin", "pct"),
      ratioTile("Return on equity", "roe", "pct"),
      ratioTile("Debt to equity", "debt_to_equity", "x", "down", true)),

    el("div", { class: "chart-grid" },
      el("figure", { class: "panel" }, el("figcaption", {}, "Revenue from operations", el("span", {}, unit)), el("div", { id: "c-revenue" })),
      el("figure", { class: "panel" }, el("figcaption", {}, "Net profit", el("span", {}, unit)), el("div", { id: "c-profit" })),
      el("figure", { class: "panel" }, el("figcaption", {}, "Margins", el("span", {}, "% of revenue")), el("div", { id: "c-margin" }))),

    el("div", { class: "section-head" }, el("h2", {}, "Figures"), el("span", { class: "muted small" }, `${unit}. Click a figure to see its page.`)),
    el("div", { class: "panel table-wrap" }, el("table", { id: "t-figures", class: "data" })),
    el("p", { class: "note" }, "A figure marked ", el("span", { class: "prior-mark" }, "p"),
      " was read from the prior-year column of the next year's report. Figures that failed a validation check are not shown."),

    el("div", { class: "section-head" }, el("h2", {}, "Ratios")),
    el("div", { class: "panel table-wrap" }, el("table", { id: "t-ratios", class: "data" })),

    el("div", { class: "section-head" }, el("h2", {}, "Market valuation"), el("span", { id: "v-date", class: "muted small" })),
    el("div", { id: "valuation" }),

    el("div", { class: "section-head" }, el("h2", {}, "Red flags and watch list")),
    el("div", { id: "flags", class: "flags" }),
  );

  const series = (key) => years.map((y) => ({ label: `FY${y.fiscal_year}`, value: y.figures[key] ?? null,
    source: y.sources[key], prior: y.sources[key]?.prior_year_column }));
  const pick = (p) => openFigure(p.source, p.label);
  barChart($("#c-revenue"), series("revenue"), { currency: cur, unit, onPick: pick });
  barChart($("#c-profit"), series("net_profit"), { currency: cur, unit, onPick: pick });
  lineChart($("#c-margin"), years.map((y) => `FY${y.fiscal_year}`), [
    { name: "EBITDA", values: years.map((y) => y.ratios.ebitda_margin ?? null), color: "var(--s1)" },
    { name: "Net", values: years.map((y) => y.ratios.net_margin ?? null), color: "var(--s2)" },
  ]);

  const head = () => el("thead", {}, el("tr", {}, el("th", {}, ""), ...years.map((y) => el("th", { class: "num" }, `FY${y.fiscal_year}`))));
  $("#t-figures").replaceChildren(head(), el("tbody", {}, ...FIGURES.filter(([k]) => years.some((y) => has(y.figures[k])))
    .map(([k, name]) => el("tr", {}, el("td", {}, name), ...years.map((y) => {
      const v = y.figures[k], src = y.sources[k];
      if (!has(v)) return el("td", { class: "num muted" }, "–");
      return el("td", { class: "num" }, el("button", { type: "button", class: "figure-link mono",
        title: `${docName(src.doc_id)}, page ${src.page_nos.join("–")}`,
        onclick: () => openFigure(src, `${name}, FY${y.fiscal_year}`) }, money(v, cur)),
      src.prior_year_column ? el("span", { class: "prior-mark", title: "prior-year column" }, "p") : null);
    })))));

  $("#t-ratios").replaceChildren(head(), el("tbody", {}, ...RATIOS.filter(([k]) => years.some((y) => has(y.ratios[k])))
    .map(([k, name, kind]) => el("tr", {}, el("td", {}, name),
      ...years.map((y) => el("td", { class: "num mono" }, fmt(y.ratios[k], kind, cur)))))));

  const flagged = years.filter((y) => y.red_flags.length || (y.watch || []).length).reverse();
  $("#flags").replaceChildren(...(flagged.length ? flagged.map((y) => el("div", { class: "flag-year panel" },
    el("div", { class: "flag-fy mono" }, `FY${y.fiscal_year}`),
    el("ul", {}, ...y.red_flags.map((f) => el("li", { class: "red" }, el("span", { class: "flag-tag" }, "Red flag"), f)),
      ...(y.watch || []).map((f) => el("li", { class: "watch" }, el("span", { class: "flag-tag" }, "Watch"), f)))))
    : [el("p", { class: "muted" }, "None on the available figures.")]));

  loadValuation(company);
}

// ------------------------------------------------------------------ valuation against peers
async function loadValuation(company) {
  const box = $("#valuation");
  let v;
  try {
    v = await api(`/api/valuation?company=${enc(company)}`);
  } catch {
    box.replaceChildren(el("p", { class: "muted" }, "No share price saved for this company. Prices are saved with " +
      "scripts/value_companies.py --refresh."));
    return;
  }
  if (company !== state.company) return;
  const own = v.valuation;
  const cur = own.currency;
  const price = (p) => p.toLocaleString(cur === "INR" ? "en-IN" : "en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  $("#v-date").textContent = `prices as of ${own.quote.as_of}`;

  const row = (label, m, cls = "") => el("tr", { class: cls }, el("td", {}, label),
    ...MULTIPLES.map(([k, , kind]) => el("td", { class: "num mono" }, fmt(m[k], kind))));
  const rows = [row(`${own.company}, FY${own.fiscal_year}`, own.multiples, "own"),
    ...v.peers.map((p) => row(`${p.company}, FY${p.fiscal_year}`, p.multiples))];
  if (v.peers.length) {
    rows.push(row("Peer median", v.median, "median"));
    rows.push(el("tr", { class: "premium" }, el("td", {}, `${own.company} against the median`), ...MULTIPLES.map(([k]) => {
      const p = v.premium[k];
      return el("td", { class: "num mono" }, has(p) ? `${p > 0 ? "+" : "−"}${Math.abs(p * 100).toFixed(0)}%` : "–");
    })));
  }
  const implied = Object.entries(v.implied_price || {}).filter(([, p]) => has(p));
  const notes = [own, ...v.peers].flatMap((p) => p.notes.map((n) => `${p.company}: ${n}.`));

  box.replaceChildren(
    el("div", { class: "valuation-top" },
      el("div", { class: "panel stat" }, el("div", { class: "tile-label" }, "Share price"),
        el("div", { class: "tile-value mono" }, price(own.quote.price)), el("div", { class: "tile-unit" }, `${cur}, ${own.quote.ticker}`)),
      el("div", { class: "panel stat" }, el("div", { class: "tile-label" }, "Market capitalisation"),
        el("div", { class: "tile-value mono" }, money(own.market_cap, cur)), el("div", { class: "tile-unit" }, own.unit)),
      ...implied.slice(0, 2).map(([k, p]) => {
        const name = (MULTIPLES.find(([m]) => m === k) || [k, k])[1];
        const diff = p / own.quote.price - 1;
        return el("div", { class: "panel stat" }, el("div", { class: "tile-label" }, `Price at the peer median ${name}`),
          el("div", { class: "tile-value mono" }, price(p)),
          el("div", { class: `tile-delta ${diff >= 0 ? "good" : "bad"}` }, `${diff >= 0 ? "+" : "−"}${Math.abs(diff * 100).toFixed(0)}% against today's price`));
      })),
    el("div", { class: "panel table-wrap" }, el("table", { class: "data" },
      el("thead", {}, el("tr", {}, el("th", {}, v.peers.length ? `Sector peers in ${cur}` : "No peers with prices"),
        ...MULTIPLES.map(([, n]) => el("th", { class: "num" }, n)))),
      el("tbody", {}, ...rows))),
    el("p", { class: "note" }, "Trailing multiples: today's price over the latest annual figures. Enterprise value is " +
      `market capitalisation plus borrowings less cash. ${notes.join(" ")}`));
}
