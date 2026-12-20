// The PDF analysis report: choose a company, build it, read it in the page, download it.
import { $, el, enc, analysis, elapsed, toast } from "./core.js";

const view = $("#view-report");
let built = false;
const made = [];                 // reports built in this session: {company, scope, summary, url, bytes, at, seconds}
let opts = { company: null, scope: "consolidated", summary: "model" };

const SECTIONS = ["Summary written from the figures", "Growth", "Profitability and cost structure", "Returns and DuPont analysis",
  "Balance sheet and working capital", "Liquidity and solvency", "Cash flow and earnings quality",
  "Scores", "Parent company and group", "Comparison with the other companies",
  "Market valuation against peers", "Red flags and watch list"];

const fileName = (r) => `${r.company.replace(/[^A-Za-z0-9]+/g, "_").replace(/^_|_$/g, "")}_${r.scope}.pdf`;

function segmented(name, choices, value, onPick) {
  return el("div", { class: "segmented wide", role: "group", "aria-label": name }, ...choices.map(([v, label]) =>
    el("button", { type: "button", "aria-pressed": String(v === value), onclick: (e) => {
      e.currentTarget.parentNode.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget)));
      onPick(v);
    } }, label)));
}

function preview(r) {
  $("#report-preview").replaceChildren(
    el("div", { class: "preview-bar" },
      el("div", {}, el("b", {}, fileName(r)), el("span", { class: "muted small" },
        `  ${(r.bytes / 1024).toFixed(0)} KB  ·  built in ${r.seconds}  ·  ${r.summary === "model" ? "summary by qwen3.5:2b" : "template summary"}`)),
      el("div", { class: "head-actions" },
        el("a", { class: "btn", href: r.url, target: "_blank" }, "Open in a new tab"),
        el("a", { class: "btn primary", href: r.url, download: fileName(r) }, "Download PDF"))),
    el("iframe", { class: "pdf-frame", src: `${r.url}#page=1`, title: "Report preview" }));
}

function history() {
  $("#report-history-wrap").hidden = !made.length;
  $("#report-history").replaceChildren(...made.slice().reverse().map((r) => el("li", {},
    el("button", { type: "button", class: "link-button", onclick: () => preview(r) }, `${r.company}, ${r.scope}`),
    el("span", { class: "muted small mono" }, r.at))));
}

async function build_() {
  const button = $("#report-go");
  button.disabled = true;
  const started = Date.now();
  const steps = opts.summary === "model"
    ? ["Gathering the validated figures", "Writing the summary with qwen3.5:2b", "Drawing the charts and tables"]
    : ["Gathering the validated figures", "Drawing the charts and tables"];
  const clock = el("span", { class: "mono" }, "0s");
  $("#report-preview").replaceChildren(el("div", { class: "building" },
    el("div", { class: "pages-art", "aria-hidden": "true" }, el("i"), el("i"), el("i")),
    el("div", { class: "building-title" }, `Building the report for ${opts.company}`),
    el("ul", { class: "building-steps" }, ...steps.map((s) => el("li", {}, s))),
    el("div", { class: "muted small" }, "Elapsed ", clock)));
  const timer = setInterval(() => { clock.textContent = elapsed(Date.now() - started); }, 500);
  try {
    const url = `/api/report?company=${enc(opts.company)}&scope=${opts.scope}&summary=${opts.summary}&inline=true`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || resp.statusText);
    const blob = await resp.blob();
    const r = { ...opts, url: URL.createObjectURL(blob), bytes: blob.size, seconds: elapsed(Date.now() - started),
      at: new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }) };
    made.push(r);
    preview(r);
    history();
  } catch (err) {
    $("#report-preview").replaceChildren(el("div", { class: "building" },
      el("div", { class: "building-title bad-text" }, "The report could not be built"), el("p", { class: "muted" }, err.message)));
    toast(`Report failed: ${err.message}`, "bad");
  } finally {
    clearInterval(timer);
    button.disabled = false;
  }
}

function build() {
  built = true;
  view.replaceChildren(el("div", { class: "studio" },
    el("div", { class: "studio-side" },
      el("div", { class: "eyebrow" }, "PDF reports"),
      el("h1", { class: "display small-display" }, "The written analysis."),
      el("p", { class: "muted" }, "A report of about twelve pages: charts, ratios, peer comparison and valuation, with a summary " +
        "written by the local model from the validated figures only."),
      el("label", { class: "field" }, "Company", el("select", { id: "report-company" })),
      el("div", { class: "field" }, "Statements", el("div", { id: "report-scope" })),
      el("div", { class: "field" }, "Summary", el("div", { id: "report-summary" })),
      el("button", { id: "report-go", type: "button", class: "btn primary block", onclick: build_ }, "Build the report"),
      el("div", { class: "contents" }, el("div", { class: "muted small" }, "Contents"),
        el("ol", {}, ...SECTIONS.map((s) => el("li", {}, s)))),
      el("div", { id: "report-history-wrap", hidden: true }, el("div", { class: "muted small" }, "Built in this session"),
        el("ul", { id: "report-history", class: "history" }))),
    el("div", { id: "report-preview", class: "preview panel" },
      el("div", { class: "building" },
        el("div", { class: "pages-art idle", "aria-hidden": "true" }, el("i"), el("i"), el("i")),
        el("div", { class: "building-title" }, "The report appears here"),
        el("div", { class: "muted small" }, "Choose a company and build it. The template summary takes a second; the model summary takes longer.")))));
  $("#report-company").addEventListener("change", (e) => { opts.company = e.target.value; });
}

export async function show(params) {
  if (!built) build();
  const rows = [...await analysis("consolidated"), ...await analysis("standalone")];
  const names = [...new Set(rows.map((r) => r.company))].sort();
  if (params.company && names.includes(params.company)) opts.company = params.company;
  if (!names.includes(opts.company)) opts.company = names[0] || null;
  if (params.scope) opts.scope = params.scope;
  $("#report-company").replaceChildren(...names.map((n) => el("option", { value: n }, n)));
  if (opts.company) $("#report-company").value = opts.company;
  $("#report-go").disabled = !names.length;
  $("#report-scope").replaceChildren(segmented("Statements", [["consolidated", "Consolidated"], ["standalone", "Standalone"]],
    opts.scope, (v) => { opts.scope = v; }));
  $("#report-summary").replaceChildren(segmented("Summary", [["model", "Written by the model"], ["template", "Template"]],
    opts.summary, (v) => { opts.summary = v; }));
}
