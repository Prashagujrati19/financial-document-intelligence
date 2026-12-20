// Company and comparison views over /api/analysis. Uses api(), el() and $() from app.js.

const FIGURES = [
  ["revenue", "Revenue from operations"],
  ["other_income", "Other income"],
  ["total_expenses", "Total expenses"],
  ["profit_before_tax", "Profit before tax"],
  ["net_profit", "Net profit"],
  ["total_assets", "Total assets"],
  ["total_equity", "Total equity"],
  ["borrowings_non_current", "Borrowings, non-current"],
  ["borrowings_current", "Borrowings, current"],
  ["current_assets", "Current assets"],
  ["current_liabilities", "Current liabilities"],
  ["cash", "Cash and cash equivalents"],
  ["operating_cash_flow", "Cash from operations"],
  ["capex", "Capital expenditure"],
];

// ratio key, label, format, and for the comparison whether higher is better
const RATIOS = [
  ["revenue_growth", "Revenue growth", "pct"],
  ["net_profit_growth", "Net profit growth", "pct"],
  ["ebitda_margin", "EBITDA margin", "pct"],
  ["net_margin", "Net margin", "pct"],
  ["roe", "Return on equity", "pct"],
  ["roa", "Return on assets", "pct"],
  ["roce", "Return on capital employed", "pct"],
  ["asset_turnover", "Asset turnover", "x"],
  ["equity_multiplier", "Equity multiplier", "x"],
  ["current_ratio", "Current ratio", "x"],
  ["quick_ratio", "Quick ratio", "x"],
  ["debt_to_equity", "Debt to equity", "x"],
  ["interest_coverage", "Interest coverage", "x"],
  ["cfo_to_net_profit", "Cash from operations / net profit", "x"],
  ["free_cash_flow", "Free cash flow", "cr"],
  ["piotroski_f", "Piotroski F-score (0-9)", "int"],
];

// Amounts arrive in INR crore for Indian companies and in millions otherwise (the row's
// "unit"); each is grouped the way its reports print it: 1,83,266 or 183,266.
let currency = "INR";
const money = (v) => v.toLocaleString(currency === "INR" ? "en-IN" : "en-US", { maximumFractionDigits: 0 });
function fmt(v, kind) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (kind === "pct") return `${(v * 100).toFixed(1)}%`;
  if (kind === "x") return `${v.toFixed(2)}x`;
  if (kind === "int") return String(v);
  return money(v);
}

const pdfLink = (src) => `/api/documents/${encodeURIComponent(src.doc_id)}/pdf#page=${src.page_nos[0]}`;
const sourceText = (src) => `${src.doc_id}, PDF page ${src.page_nos.join("–")}` +
  (src.prior_year_column ? " (prior-year column)" : "");

// ---------------------------------------------------------------- tooltip
const tip = $("#tooltip");
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.hidden = false;
  const pad = 12;
  const x = Math.min(evt.clientX + pad, window.innerWidth - tip.offsetWidth - pad);
  tip.style.left = `${x}px`;
  tip.style.top = `${evt.clientY - tip.offsetHeight - pad}px`;
}
const hideTip = () => { tip.hidden = true; };

// ---------------------------------------------------------------- bar chart (SVG, one series)
const SVG = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

function barChart(target, points) {
  // points: [{label, value, source}]
  const W = 420, H = 190, top = 22, bottom = 24, left = 8, right = 8;
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const values = points.map((p) => p.value).filter((v) => v !== null);
  if (!values.length) { target.replaceChildren(el("p", { class: "muted" }, "No figures")); return; }
  const lo = Math.min(0, ...values), hi = Math.max(0, ...values);
  const y = (v) => top + (hi - v) / (hi - lo || 1) * (H - top - bottom);
  const slot = (W - left - right) / points.length;
  const bw = Math.min(56, slot * 0.6);
  chart.append(svg("line", { x1: left, x2: W - right, y1: y(0), y2: y(0), class: "axis" }));
  points.forEach((p, i) => {
    const cx = left + slot * (i + 0.5);
    chart.append(Object.assign(svg("text", { x: cx, y: H - 6, class: "tick" }), { textContent: p.label }));
    if (p.value === null) return;
    const y0 = y(0), y1 = y(p.value);
    const h = Math.max(Math.abs(y0 - y1), 1);
    const r = Math.min(4, h / 2);
    // rounded only at the data end, square at the baseline
    const up = p.value >= 0;
    const x0 = cx - bw / 2, x1 = cx + bw / 2, end = up ? y1 : y1;
    const d = up
      ? `M${x0},${y0} V${end + r} Q${x0},${end} ${x0 + r},${end} H${x1 - r} Q${x1},${end} ${x1},${end + r} V${y0} Z`
      : `M${x0},${y0} V${end - r} Q${x0},${end} ${x0 + r},${end} H${x1 - r} Q${x1},${end} ${x1},${end - r} V${y0} Z`;
    const bar = svg("path", { d, class: p.prior ? "bar prior" : "bar" });
    chart.append(bar);
    chart.append(Object.assign(svg("text", { x: cx, y: up ? y1 - 6 : y1 + 14, class: "value" }), { textContent: money(p.value) }));
    // hit target wider than the bar
    const hit = svg("rect", { x: cx - slot / 2, y: top, width: slot, height: H - top - bottom, class: "hit" });
    hit.addEventListener("mousemove", (e) => showTip(e,
      `<b>${p.label}</b><br>${money(p.value)} ${unitWord()}<br><span class="muted">${p.source ? sourceText(p.source) : ""}</span>`));
    hit.addEventListener("mouseleave", hideTip);
    if (p.source) hit.addEventListener("click", () => window.open(pdfLink(p.source), "_blank"));
    chart.append(hit);
  });
  target.replaceChildren(chart);
}

// ---------------------------------------------------------------- company view
let analysisRows = [];
let selectedCompany = null;

async function loadAnalysis() {
  analysisRows = await api(`/api/analysis?scope=${$("#scope").value}`);
  const companies = [...new Set(analysisRows.map((r) => r.company))].sort();
  $("#company-empty").hidden = companies.length > 0;
  $("#company-body").hidden = companies.length === 0;
  if (!companies.length) return;
  if (!companies.includes(selectedCompany)) selectedCompany = companies[0];
  $("#company-picker").replaceChildren(...companies.map((c) => {
    const b = el("button", { type: "button", "aria-pressed": String(c === selectedCompany) }, c);
    b.addEventListener("click", () => { selectedCompany = c; loadAnalysis(); });
    return b;
  }));
  showCompany();
}

const unitWord = () => (currency === "INR" ? "crore" : "million");

function figureCell(year, key) {
  currency = year.currency || "INR";
  const v = year.figures[key];
  const src = year.sources[key];
  if (v === undefined || v === null) return el("td", { class: "num muted" }, "–");
  const link = el("a", { href: pdfLink(src), target: "_blank", title: sourceText(src) }, money(v));
  return el("td", { class: "num" }, link, src.prior_year_column ? el("span", { class: "prior-mark" }, "*") : "");
}

// The PDF takes a few seconds (the summary is written by the language model), so the
// link fetches it and reports progress instead of navigating away.
$("#download-report").addEventListener("click", async (e) => {
  e.preventDefault();
  const link = e.currentTarget;
  if (link.classList.contains("busy")) return;
  link.classList.add("busy");
  $("#report-status").textContent = "Writing the report…";
  try {
    const url = `/api/report?company=${encodeURIComponent(selectedCompany)}&scope=${$("#scope").value}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || resp.statusText);
    const blob = await resp.blob();
    const a = el("a", { href: URL.createObjectURL(blob),
      download: `${selectedCompany.replace(/[^A-Za-z0-9]+/g, "_").replace(/^_|_$/g, "")}_${$("#scope").value}.pdf` });
    document.body.append(a);
    a.click();
    a.remove();
    $("#report-status").textContent = "";
  } catch (err) {
    $("#report-status").textContent = `Could not build the report: ${err.message}`;
  } finally {
    link.classList.remove("busy");
  }
});

function showCompany() {
  const years = analysisRows.filter((r) => r.company === selectedCompany).sort((a, b) => a.fiscal_year - b.fiscal_year);
  const latest = years[years.length - 1];
  currency = latest.currency || "INR";
  const unit = latest.unit || "INR crore";
  document.querySelectorAll("#view-company .unit").forEach((n) => { n.textContent = unit; });
  const head = el("tr", {}, el("th", {}, ""), ...years.map((y) => el("th", { class: "num" }, `FY${y.fiscal_year}`)));

  // headline tiles for the latest year
  const tiles = [
    ["Revenue", fmt(latest.figures.revenue, "cr"), unit],
    ["Net profit", fmt(latest.figures.net_profit, "cr"), unit],
    ["Net margin", fmt(latest.ratios.net_margin, "pct"), ""],
    ["Return on equity", fmt(latest.ratios.roe, "pct"), ""],
  ];
  $("#tiles").replaceChildren(...tiles.map(([name, value, unit]) => el("div", { class: "tile" },
    el("div", { class: "tile-label" }, `${name}, FY${latest.fiscal_year}`),
    el("div", { class: "tile-value" }, value), el("div", { class: "tile-unit" }, unit))));

  const series = (key) => years.map((y) => ({ label: `FY${y.fiscal_year}`, value: y.figures[key] ?? null,
    source: y.sources[key], prior: y.sources[key]?.prior_year_column }));
  barChart($("#chart-revenue"), series("revenue"));
  barChart($("#chart-profit"), series("net_profit"));

  $("#figures").replaceChildren(el("thead", {}, head.cloneNode(true)), el("tbody", {},
    ...FIGURES.filter(([k]) => years.some((y) => y.figures[k] !== undefined)).map(([k, name]) =>
      el("tr", {}, el("td", {}, name), ...years.map((y) => figureCell(y, k))))));

  $("#ratios").replaceChildren(el("thead", {}, head.cloneNode(true)), el("tbody", {},
    ...RATIOS.filter(([k]) => years.some((y) => y.ratios[k] !== null && y.ratios[k] !== undefined)).map(([k, name, kind]) =>
      el("tr", {}, el("td", {}, name), ...years.map((y) => el("td", { class: "num" }, fmt(y.ratios[k], kind)))))));

  loadValuation(selectedCompany);

  const flagged = years.filter((y) => y.red_flags.length).reverse();
  $("#flags").replaceChildren(...(flagged.length ? flagged.map((y) => el("div", { class: "flag-year" },
    el("h3", {}, `FY${y.fiscal_year}`), el("ul", {}, ...y.red_flags.map((f) => el("li", {}, f)))))
    : [el("p", { class: "muted" }, "None on the available figures.")]));
}

// ---------------------------------------------------------------- valuation
const MULTIPLES = [["pe", "P/E", "x"], ["pb", "P/B", "x"], ["ev_ebitda", "EV/EBITDA", "x"],
  ["ev_revenue", "EV/revenue", "x"], ["fcf_yield", "FCF yield", "pct"]];

async function loadValuation(company) {
  const box = $("#valuation");
  $("#valuation-date").textContent = "";
  const resp = await fetch(`/api/valuation?company=${encodeURIComponent(company)}`);
  if (!resp.ok) {
    box.replaceChildren(el("p", { class: "muted" },
      "No share price saved for this company (scripts/value_companies.py --refresh)."));
    return;
  }
  const v = await resp.json();
  const own = v.valuation;
  $("#valuation-date").textContent = `price ${own.currency} ${own.quote.price.toLocaleString(own.currency === "INR" ? "en-IN" : "en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} on ${own.quote.as_of}`;
  const head = el("tr", {}, el("th", {}, ""), ...MULTIPLES.map(([, name]) => el("th", { class: "num" }, name)));
  const row = (label, m, cls = "") => el("tr", { class: cls }, el("td", {}, label),
    ...MULTIPLES.map(([k, , kind]) => el("td", { class: "num" }, fmt(m[k], kind))));
  const rows = [row(`${own.company}, FY${own.fiscal_year}`, own.multiples, "own"),
    ...v.peers.map((p) => row(`${p.company}, FY${p.fiscal_year}`, p.multiples))];
  if (v.peers.length) {
    rows.push(row("Peer median", v.median, "median"));
    rows.push(el("tr", {}, el("td", {}, "Against the median"), ...MULTIPLES.map(([k]) => el("td", { class: "num" },
      v.premium[k] === null || v.premium[k] === undefined ? "–" : `${v.premium[k] > 0 ? "+" : ""}${(v.premium[k] * 100).toFixed(0)}%`))));
  }
  const notes = [own, ...v.peers].flatMap((p) => p.notes.map((n) => `${p.company}: ${n}.`));
  box.replaceChildren(el("div", { class: "table-wrap" }, el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows))),
    el("p", { class: "note" }, `Trailing multiples: today's price over the latest annual figures. Enterprise value is ` +
      `market capitalisation plus borrowings less cash. ${notes.join(" ")}`));
}

// ---------------------------------------------------------------- comparison view
async function loadCompare() {
  const rows = await api(`/api/analysis?scope=${$("#compare-scope").value}`);
  // latest year per company that has its own report, not only a prior-year column
  const latest = new Map();
  for (const r of rows) {
    const own = Object.values(r.sources).some((s) => !s.prior_year_column);
    if (!own) continue;
    const seen = latest.get(r.company);
    if (!seen || r.fiscal_year > seen.fiscal_year) latest.set(r.company, r);
  }
  const cols = [...latest.values()].sort((a, b) => a.company.localeCompare(b.company));
  if (!cols.length) { $("#compare").replaceChildren(); return; }
  const head = el("tr", {}, el("th", {}, ""), ...cols.map((c) => el("th", { class: "num" }, c.company, el("br"),
    el("span", { class: "muted small" }, `FY${c.fiscal_year}, ${c.unit || "INR crore"}`))));
  // amounts stay in each company's own currency; the unit is under its name
  const figRows = [["revenue", "Revenue"], ["net_profit", "Net profit"],
    ["total_assets", "Total assets"]].map(([k, name]) =>
    el("tr", {}, el("td", {}, name), ...cols.map((c) => figureCell(c, k))));
  const ratioRows = RATIOS.filter(([k]) => cols.some((c) => c.ratios[k] !== null && c.ratios[k] !== undefined))
    .map(([k, name, kind]) => {
      const vals = cols.map((c) => c.ratios[k]);
      const max = Math.max(...vals.filter((v) => v !== null && v !== undefined).map(Math.abs), 1e-9);
      return el("tr", {}, el("td", {}, name), ...vals.map((v) => {
        const cell = el("td", { class: "num" }, fmt(v, kind));
        if (v !== null && v !== undefined && kind !== "int") {
          const bar = el("div", { class: `inline-bar${v < 0 ? " neg" : ""}` });
          bar.style.width = `${Math.round(Math.abs(v) / max * 100)}%`;
          cell.append(bar);
        }
        return cell;
      }));
    });
  $("#compare").replaceChildren(el("thead", {}, head), el("tbody", {}, ...figRows, ...ratioRows));
}

// ---------------------------------------------------------------- navigation
const views = { company: loadAnalysis, compare: loadCompare, reports: loadDocuments, chat: () => {} };
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("nav button").forEach((o) => o.classList.toggle("active", o === b));
  document.querySelectorAll(".view").forEach((v) => { v.hidden = v.id !== `view-${b.dataset.view}`; });
  views[b.dataset.view]();
}));
$("#scope").addEventListener("change", loadAnalysis);
$("#compare-scope").addEventListener("change", loadCompare);
loadAnalysis();
