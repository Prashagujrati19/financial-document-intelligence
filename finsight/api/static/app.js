// Upload a report, follow its job, and browse the stored figures with their source pages.

const STATEMENTS = { balance_sheet: "Balance sheet", profit_loss: "Statement of profit and loss", cash_flow: "Cash flow statement" };
const $ = (sel) => document.querySelector(sel);
let current = null;

async function api(path, options) {
  const resp = await fetch(path, options);
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(body.detail || resp.statusText);
  return body;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v; else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

const label = (metric) => metric.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
const amount = (v) => v.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

function period(col) {
  if (!col || !col.period_end) return "";
  const d = new Date(col.period_end + "T00:00:00");
  const end = d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
  return col.months ? `${col.months} months to ${end}` : `As at ${end}`;
}

async function loadDocuments() {
  const docs = await api("/api/documents");
  const body = $("#documents tbody");
  body.replaceChildren(...docs.map((d) => {
    const row = el("tr", {}, el("td", {}, d.doc_id), el("td", {}, d.company), el("td", {}, String(d.fiscal_year)),
      el("td", { class: "num" }, String(d.n_pages)), el("td", {}, d.created_at.slice(0, 10)));
    if (d.doc_id === current) row.classList.add("selected");
    row.addEventListener("click", () => showDocument(d.doc_id));
    return row;
  }));
  $("#no-documents").hidden = docs.length > 0;
}

async function showDocument(docId) {
  current = docId;
  const flagged = $("#show-flagged").checked;
  const [doc, facts, pages, issues] = await Promise.all([
    api(`/api/documents/${encodeURIComponent(docId)}`),
    api(`/api/documents/${encodeURIComponent(docId)}/facts?include_flagged=${flagged}`),
    api(`/api/documents/${encodeURIComponent(docId)}/pages`),
    api(`/api/documents/${encodeURIComponent(docId)}/issues`),
  ]);
  const printed = Object.fromEntries(pages.map((p) => [p.page_no, p.printed_page]));
  const pdf = `/api/documents/${encodeURIComponent(docId)}/pdf`;

  $("#detail").hidden = false;
  $("#detail-title").textContent = `${doc.company}, FY${doc.fiscal_year}`;
  const counts = doc.page_labels;
  $("#detail-summary").textContent = `${doc.n_pages} pages: ${counts.balance_sheet || 0} balance sheet, ` +
    `${counts.profit_loss || 0} profit and loss, ${counts.cash_flow || 0} cash flow. ` +
    `${doc.statements.length} statements extracted.`;

  const byStatement = new Map();
  for (const f of facts) {
    if (!byStatement.has(f.statement_id)) byStatement.set(f.statement_id, []);
    byStatement.get(f.statement_id).push(f);
  }

  const blocks = doc.statements.map((s) => {
    const rows = byStatement.get(s.id) || [];
    const links = s.page_nos.map((n, i) => [i ? ", " : "", el("a", { href: `${pdf}#page=${n}`, target: "_blank" },
      printed[n] ? `p. ${printed[n]}` : `PDF page ${n}`)]).flat();
    const meta = el("div", { class: "meta" }, `${s.unit || "unit not read"} · `, ...links);
    const title = el("h3", {}, `${s.scope === "consolidated" ? "Consolidated" : "Standalone"} ${STATEMENTS[s.statement].toLowerCase()}`);
    if (!s.parsed) return el("div", { class: "statement" }, title, meta, el("p", { class: "muted" }, "The model output for this statement could not be read."));

    const columns = (s.columns || []).map(period);
    const ncol = Math.max(columns.length, ...rows.map((r) => r.column_index + 1), 1);
    const metrics = new Map();
    for (const r of rows) {
      if (!metrics.has(r.metric)) metrics.set(r.metric, { cells: Array(ncol).fill(null), flagged: false });
      const m = metrics.get(r.metric);
      m.cells[r.column_index] = r.value;
      m.flagged ||= Boolean(r.flagged);
    }
    const head = el("tr", {}, el("th", {}, "Line item"),
      ...Array.from({ length: ncol }, (_, i) => el("th", { class: "num" }, columns[i] || `Column ${i + 1}`)));
    const bodyRows = [...metrics].map(([metric, m]) => el("tr", { class: m.flagged ? "flagged" : "" },
      el("td", {}, label(metric)), ...m.cells.map((v) => el("td", { class: "num" }, v === null ? "" : amount(v)))));
    return el("div", { class: "statement" }, title, meta,
      el("table", {}, el("thead", {}, head), el("tbody", {}, ...bodyRows)));
  });
  $("#statements").replaceChildren(...blocks);

  $("#issues").replaceChildren(...(issues.length ? issues.map((i) =>
    el("li", {}, `${label(i.scope)} ${(STATEMENTS[i.statement] || i.statement).toLowerCase()}: ${i.message}`)) : [el("li", { class: "muted" }, "None")]));
  loadDocuments();
}

async function follow(jobId) {
  const box = $("#job");
  box.hidden = false;
  box.classList.remove("failed");
  for (;;) {
    const job = await api(`/api/jobs/${jobId}`);
    $("#job-stage").textContent = job.status === "running" ? job.stage || "running" : job.status;
    $("#job-message").textContent = job.message || "";
    $("#job-progress").value = job.status === "done" ? 1 : job.progress;
    if (job.status === "done") return job;
    if (job.status === "failed") { box.classList.add("failed"); throw new Error(job.message); }
    await new Promise((r) => setTimeout(r, 1500));
  }
}

$("#upload").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target;
  const button = form.querySelector("button");
  button.disabled = true;
  try {
    const { job_id, doc_id } = await api("/api/reports", { method: "POST", body: new FormData(form) });
    await follow(job_id);
    await showDocument(doc_id);
  } catch (err) {
    $("#job").hidden = false;
    $("#job").classList.add("failed");
    $("#job-stage").textContent = "failed";
    $("#job-message").textContent = err.message;
  } finally {
    button.disabled = false;
  }
});

$("#show-flagged").addEventListener("change", () => current && showDocument(current));
loadDocuments();
