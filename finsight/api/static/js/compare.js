// Companies side by side at their latest fiscal year.
import { $, el, enc, analysis, money, fmt, unitWord, openFigure } from "./core.js";
import { RATIOS } from "./company.js";

const view = $("#view-compare");
let scope = "consolidated";

export async function show(params) {
  if (params.scope) scope = params.scope;
  const rows = await analysis(scope);
  // the latest year of each company that has a report of its own, not only a prior-year column
  const latest = new Map();
  for (const r of rows) {
    if (!Object.values(r.sources).some((s) => !s.prior_year_column)) continue;
    const seen = latest.get(r.company);
    if (!seen || r.fiscal_year > seen.fiscal_year) latest.set(r.company, r);
  }
  const cols = [...latest.values()].sort((a, b) => a.company.localeCompare(b.company));

  const scopeSwitch = el("div", { class: "segmented", role: "group" }, ...["consolidated", "standalone"].map((s) =>
    el("button", { type: "button", "aria-pressed": String(s === scope), onclick: () => { location.hash = `#/compare?scope=${s}`; } },
      s === "consolidated" ? "Consolidated" : "Standalone")));

  const head = el("header", { class: "page-head" },
    el("div", {}, el("div", { class: "eyebrow" }, "Compare"),
      el("h1", { class: "display" }, "Side by side."),
      el("div", { class: "meta" }, "Each company at its latest fiscal year, amounts in its own currency. Bars show each ratio against the highest value in its row.")),
    el("div", { class: "head-actions" }, scopeSwitch));

  if (!cols.length) {
    view.replaceChildren(head, el("p", { class: "muted" }, `No ${scope} statements read yet.`));
    return;
  }

  const th = el("tr", {}, el("th", {}, ""), ...cols.map((c) => el("th", { class: "num" },
    el("a", { href: `#/company/${enc(c.company)}?scope=${scope}` }, c.company), el("br"),
    el("span", { class: "muted small" }, `FY${c.fiscal_year}, ${c.unit || `${c.currency} ${unitWord(c.currency)}`}`))));

  const figRows = [["revenue", "Revenue"], ["net_profit", "Net profit"], ["total_assets", "Total assets"], ["total_equity", "Total equity"]]
    .map(([k, name]) => el("tr", {}, el("td", {}, name), ...cols.map((c) => {
      const v = c.figures[k];
      if (v === undefined || v === null) return el("td", { class: "num muted" }, "–");
      return el("td", { class: "num" }, el("button", { type: "button", class: "figure-link mono",
        onclick: () => openFigure(c.sources[k], `${c.company}, ${name}, FY${c.fiscal_year}`) }, money(v, c.currency)));
    })));

  const ratioRows = RATIOS.filter(([k]) => cols.some((c) => c.ratios[k] !== null && c.ratios[k] !== undefined))
    .map(([k, name, kind]) => {
      const vals = cols.map((c) => c.ratios[k]);
      const max = Math.max(...vals.filter((v) => v !== null && v !== undefined).map(Math.abs), 1e-9);
      return el("tr", {}, el("td", {}, name), ...vals.map((v, i) => {
        const cell = el("td", { class: "num mono bar-cell" }, fmt(v, kind, cols[i].currency));
        if (v !== null && v !== undefined && kind !== "int" && kind !== "cr") {
          const bar = el("div", { class: `inline-bar${v < 0 ? " neg" : ""}` });
          bar.style.width = `${Math.round(Math.abs(v) / max * 100)}%`;
          cell.append(bar);
        }
        return cell;
      }));
    });

  view.replaceChildren(head,
    el("div", { class: "panel table-wrap" }, el("table", { class: "data compare" },
      el("thead", {}, th), el("tbody", {}, ...figRows, el("tr", { class: "spacer" }, el("td", { colspan: cols.length + 1 })), ...ratioRows))));
}
