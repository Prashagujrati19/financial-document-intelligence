// Every processed report: where its statements sit, what was extracted from them and
// which validation checks failed.
import { $, el, api, enc, documents, money, words, openSource } from "./core.js";
import { pageMap, pageLegend, pageStrip } from "./charts.js";

const view = $("#view-library");
const STATEMENTS = { balance_sheet: "Balance sheet", profit_loss: "Statement of profit and loss", cash_flow: "Cash flow statement" };
const pagesCache = new Map();
const pagesOf = (docId) => {
  if (!pagesCache.has(docId)) pagesCache.set(docId, api(`/api/documents/${enc(docId)}/pages`));
  return pagesCache.get(docId);
};
window.addEventListener("finsight:data", () => pagesCache.clear());

export async function show(params) {
  if (params.doc) return detail(params.doc, params.flagged === "1");
  const docs = (await documents()).slice().sort((a, b) => a.company.localeCompare(b.company) || b.fiscal_year - a.fiscal_year);
  const body = el("tbody");
  view.replaceChildren(
    el("header", { class: "page-head" }, el("div", {}, el("div", { class: "eyebrow" }, "Documents"),
      el("h1", { class: "display" }, "The reports read so far."),
      el("div", { class: "meta" }, "Each strip is a whole report, first page on the left; marks are the pages the classifier labelled as statements.")),
    el("div", { class: "head-actions" }, el("a", { class: "btn primary", href: "#/" }, "Process a report"))),
    docs.length ? el("div", { class: "panel table-wrap" }, el("table", { class: "data docs" },
      el("thead", {}, el("tr", {}, el("th", {}, "Document"), el("th", {}, "Company"), el("th", { class: "num" }, "Fiscal year"),
        el("th", { class: "num" }, "Pages"), el("th", { class: "strip-col" }, "Where the statements are"), el("th", {}, "Processed"))),
      body)) : el("p", { class: "muted" }, "No reports processed yet."),
    docs.length ? pageLegend([]) : null);
  for (const d of docs) {
    const strip = el("td", { class: "strip-col" });
    const row = el("tr", { class: "clickable", onclick: () => { location.hash = `#/library/${enc(d.doc_id)}`; } },
      el("td", { class: "mono" }, d.doc_id), el("td", {}, d.company), el("td", { class: "num mono" }, String(d.fiscal_year)),
      el("td", { class: "num mono" }, String(d.n_pages)), strip, el("td", { class: "muted small" }, d.created_at.slice(0, 10)));
    body.append(row);
    pagesOf(d.doc_id).then((pages) => strip.append(pageStrip(pages))).catch(() => {});
  }
  view.querySelector(".legend")?.querySelectorAll("b").forEach((b) => b.remove());
}

function period(col) {
  if (!col || !col.period_end) return "";
  const d = new Date(`${col.period_end}T00:00:00`);
  const end = d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
  return col.months ? `${col.months} months to ${end}` : `As at ${end}`;
}

async function detail(docId, flagged) {
  const [doc, facts, pages, issues] = await Promise.all([
    api(`/api/documents/${enc(docId)}`),
    api(`/api/documents/${enc(docId)}/facts?include_flagged=${flagged}`),
    pagesOf(docId),
    api(`/api/documents/${enc(docId)}/issues`),
  ]);
  const printed = Object.fromEntries(pages.map((p) => [p.page_no, p.printed_page]));
  const open = (n, title, quote) => openSource({ docId, page: n, printed: printed[n], title, quote });

  const byStatement = new Map();
  for (const f of facts) {
    if (!byStatement.has(f.statement_id)) byStatement.set(f.statement_id, []);
    byStatement.get(f.statement_id).push(f);
  }
  const issuesBy = new Map();
  for (const i of issues) {
    const k = `${i.scope}:${i.statement}`;
    if (!issuesBy.has(k)) issuesBy.set(k, []);
    issuesBy.get(k).push(i);
  }

  const blocks = doc.statements.map((s) => {
    const rows = byStatement.get(s.id) || [];
    const title = `${s.scope === "consolidated" ? "Consolidated" : "Standalone"} ${STATEMENTS[s.statement].toLowerCase()}`;
    const links = s.page_nos.map((n) => el("button", { type: "button", class: "page-chip mono", onclick: () => open(n, title) },
      printed[n] ? `p. ${printed[n]}` : `page ${n}`));
    const own = issuesBy.get(`${s.scope}:${s.statement}`) || [];
    const head = el("div", { class: "statement-head" },
      el("div", {}, el("h3", {}, title), el("div", { class: "muted small" }, `${s.unit || "unit not read"}`)),
      el("div", { class: "chips" }, ...links,
        el("span", { class: `badge ${!s.parsed ? "failed" : own.length ? "warn" : "done"}` },
          !s.parsed ? "not read" : own.length ? `${own.length} check${own.length > 1 ? "s" : ""} failed` : "all checks pass")));
    if (!s.parsed) return el("section", { class: "statement panel" }, head, el("p", { class: "muted" }, "The model output for this statement could not be read."));

    const cur = /crore|lakh|inr|rupee/i.test(s.unit || "") ? "INR" : "USD";
    const columns = (s.columns || []).map(period);
    const ncol = Math.max(columns.length, ...rows.map((r) => r.column_index + 1), 1);
    const metrics = new Map();
    for (const r of rows) {
      if (!metrics.has(r.metric)) metrics.set(r.metric, { cells: Array(ncol).fill(null), flagged: false });
      const m = metrics.get(r.metric);
      m.cells[r.column_index] = r.value;
      m.flagged ||= Boolean(r.flagged);
    }
    return el("section", { class: "statement panel" }, head,
      el("div", { class: "table-wrap" }, el("table", { class: "data" },
        el("thead", {}, el("tr", {}, el("th", {}, "Line item"), ...Array.from({ length: ncol }, (_, i) => el("th", { class: "num" }, columns[i] || `Column ${i + 1}`)))),
        el("tbody", {}, ...[...metrics].map(([metric, m]) => el("tr", { class: m.flagged ? "flagged" : "" },
          el("td", {}, words(metric), m.flagged ? el("span", { class: "flag-tag inline" }, "failed check") : null),
          ...m.cells.map((v) => el("td", { class: "num mono" }, v === null ? "" : money(v, cur, 2)))))))),
      own.length ? el("ul", { class: "issue-list" }, ...own.map((i) => el("li", {}, i.message))) : null);
  });

  const counts = doc.page_labels;
  view.replaceChildren(
    el("a", { class: "back", href: "#/library" }, "All documents"),
    el("header", { class: "page-head" },
      el("div", {}, el("div", { class: "eyebrow mono" }, doc.doc_id),
        el("h1", { class: "display" }, `${doc.company}, FY${doc.fiscal_year}`),
        el("div", { class: "meta" }, `${doc.n_pages} pages  ·  ${(counts.balance_sheet || 0) + (counts.profit_loss || 0) + (counts.cash_flow || 0)} statement pages  ·  ` +
          `${doc.statements.length} statements extracted  ·  ${issues.length} validation issues`)),
      el("div", { class: "head-actions" },
        el("button", { type: "button", class: "btn", onclick: () => open(1, "First page") }, "Open the PDF"),
        el("a", { class: "btn", href: `#/company/${enc(doc.company)}` }, "Company figures"),
        el("a", { class: "btn primary", href: `#/ask?doc=${enc(doc.doc_id)}` }, "Ask about this report"))),
    el("div", { class: "section-head" }, el("h2", {}, "Page map"), pageLegend(pages)),
    el("div", { class: "panel" }, pageMap(pages, { onPick: (p) => open(p.page_no, `page ${p.page_no}`) })),
    el("div", { class: "section-head" }, el("h2", {}, "Extracted statements"),
      el("label", { class: "toggle" }, el("input", { type: "checkbox", checked: flagged, onchange: (e) => {
        location.hash = `#/library/${enc(docId)}${e.target.checked ? "?flagged=1" : ""}`;
      } }), "Show figures that failed a check")),
    ...blocks);
}
