// Overview: upload reports, follow their processing, and the companies already read.
import { $, el, api, enc, documents, companiesOf, analysis, invalidate, refreshStatus, toast, money,
  fmt, signed, unitWord, elapsed, openSource } from "./core.js";
import { pageMap, pageLegend, sparkline } from "./charts.js";

const view = $("#view-home");
let built = false;
const live = new Map();          // job_id -> card being followed

const STAGES = [
  ["parse", "Read pages", "Text and page numbers from every page"],
  ["classify", "Find statements", "DistilBERT page classifier"],
  ["extract", "Extract figures", "Qwen3.5-2B, fine-tuned"],
  ["store", "Check and save", "Accounting identities, then SQLite"],
];

// ------------------------------------------------------------------ guesses from the file name
function guessYear(name) {
  const span = name.match(/(20\d\d)\s*[-_–]\s*(\d\d)(?!\d)/);
  if (span) return Number(span[1].slice(0, 2)) * 100 + Number(span[2]);
  const years = [...name.matchAll(/20\d\d/g)].map((m) => Number(m[0]));
  return years.length ? Math.max(...years) : new Date().getFullYear();
}

function guessCompany(name, known) {
  const flat = name.toLowerCase().replace(/[^a-z]+/g, " ");
  for (const c of known) {
    const first = c.toLowerCase().replace(/[^a-z ]+/g, " ").trim().split(/\s+/)[0];
    if (first && first.length > 2 && flat.split(" ").includes(first)) return c;
  }
  const skip = new Set(["annual", "report", "integrated", "ar", "fy", "final", "web", "pdf", "ltd", "limited", "the"]);
  const words = flat.split(" ").filter((w) => w.length > 1 && !skip.has(w)).slice(0, 4);
  return words.map((w) => w[0].toUpperCase() + w.slice(1)).join(" ");
}

function suggestId(company, year, docs) {
  const mine = docs.find((d) => d.company === company && d.doc_id.includes("_FY"));
  const prefix = mine ? mine.doc_id.split("_FY")[0]
    : (company.split(/\s+/).length >= 3
      ? company.split(/\s+/).map((w) => w[0]).join("")
      : company.split(/\s+/)[0]).toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 10) || "REPORT";
  return `${prefix}_FY${year}`;
}

// ------------------------------------------------------------------ queue of files to send
export async function addFiles(files) {
  build();
  const pdfs = [...files].filter((f) => f.type === "application/pdf" || /\.pdf$/i.test(f.name));
  if (pdfs.length < files.length) toast("Only PDF files are read.", "warn");
  const docs = await documents();
  const known = companiesOf(docs);
  for (const file of pdfs) $("#queue").prepend(pendingCard(file, docs, known));
  $("#queue").scrollIntoView({ behavior: "smooth", block: "start" });
}

function pendingCard(file, docs, known) {
  const year = guessYear(file.name);
  const company = guessCompany(file.name, known);
  const fCompany = el("input", { name: "company", value: company, required: true, list: "known-companies", autocomplete: "off" });
  const fYear = el("input", { name: "fiscal_year", type: "number", min: 1990, max: 2100, value: year, required: true });
  const fId = el("input", { name: "doc_id", value: suggestId(company, year, docs), required: true,
    pattern: "[A-Za-z0-9][A-Za-z0-9_.\\-]{0,63}", title: "Letters, digits, _ . and -" });
  let idEdited = false;
  fId.addEventListener("input", () => { idEdited = true; });
  const resync = () => { if (!idEdited) fId.value = suggestId(fCompany.value.trim(), fYear.value, docs); };
  fCompany.addEventListener("input", resync);
  fYear.addEventListener("input", resync);

  const replaces = () => docs.some((d) => d.doc_id === fId.value);
  const warn = el("div", { class: "field-note" });
  const checkId = () => { warn.textContent = replaces() ? "A report with this ID exists and will be replaced." : ""; };
  fId.addEventListener("input", checkId);
  fCompany.addEventListener("input", checkId);
  checkId();

  const form = el("form", { class: "card pending" },
    el("div", { class: "card-head" },
      el("div", {}, el("div", { class: "file-name" }, file.name),
        el("div", { class: "muted small" }, `${(file.size / 2 ** 20).toFixed(1)} MB, ready to process`)),
      el("button", { type: "button", class: "btn ghost small", onclick: () => form.remove() }, "Remove")),
    el("div", { class: "fields" },
      el("label", {}, "Company", fCompany),
      el("label", { class: "narrow" }, "Fiscal year", fYear),
      el("label", {}, "Document ID", fId),
      el("button", { type: "submit", class: "btn primary" }, "Process")),
    warn);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const body = new FormData();
    body.append("file", file);
    body.append("doc_id", fId.value.trim());
    body.append("company", fCompany.value.trim());
    body.append("fiscal_year", fYear.value);
    form.querySelector("button[type=submit]").disabled = true;
    try {
      const job = await api("/api/reports", { method: "POST", body });
      const card = jobCard({ job_id: job.job_id, doc_id: job.doc_id, status: "queued", progress: 0 },
        { company: fCompany.value.trim(), year: fYear.value, file: file.name });
      form.replaceWith(card);
      follow(job.job_id, card);
    } catch (err) {
      form.querySelector("button[type=submit]").disabled = false;
      toast(`Upload refused: ${err.message}`, "bad");
    }
  });
  return form;
}

// ------------------------------------------------------------------ a job being processed
function jobCard(job, meta = {}) {
  const steps = el("ol", { class: "stepper" }, ...STAGES.map(([key, name, how]) =>
    el("li", { "data-stage": key }, el("span", { class: "step-dot" }), el("div", {},
      el("div", { class: "step-name" }, name), el("div", { class: "step-how" }, how)))));
  const card = el("article", { class: "card job", "data-job": job.job_id },
    el("div", { class: "card-head" },
      el("div", {},
        el("div", { class: "file-name" }, job.doc_id || "Report"),
        el("div", { class: "muted small" }, [meta.company, meta.year ? `FY${meta.year}` : null, meta.file]
          .filter(Boolean).join("  ·  "))),
      el("div", { class: "job-state" }, el("span", { class: "badge" }, "queued"), el("span", { class: "timer mono" }, ""))),
    steps,
    el("div", { class: "progress" }, el("div", { class: "progress-fill" })),
    el("div", { class: "job-message mono small" }, "Waiting for the worker"),
    el("div", { class: "job-map" }),
    el("div", { class: "job-done" }));
  card._started = Date.now();
  card._ranges = [];
  return card;
}

const order = (stage) => Math.max(0, STAGES.findIndex(([k]) => k === stage));

async function follow(jobId, card) {
  if (live.has(jobId)) return;
  live.set(jobId, card);
  const timer = setInterval(() => {
    card.querySelector(".timer").textContent = elapsed(Date.now() - card._started);
  }, 1000);
  try {
    for (;;) {
      const job = await api(`/api/jobs/${jobId}`);
      await render(card, job);
      if (job.status === "done" || job.status === "failed") return;
      await new Promise((r) => setTimeout(r, 1000));
    }
  } catch (err) {
    card.querySelector(".job-message").textContent = err.message;
  } finally {
    clearInterval(timer);
    live.delete(jobId);
  }
}

async function render(card, job) {
  const badge = card.querySelector(".badge");
  badge.textContent = job.status === "running" ? (job.stage === "load" ? "loading models" : "running") : job.status;
  badge.className = `badge ${job.status}`;
  const now = job.status === "done" ? STAGES.length : order(job.stage);
  card.querySelectorAll(".stepper li").forEach((li, i) => {
    li.classList.toggle("done", job.status === "done" || (job.status === "running" && i < now));
    li.classList.toggle("active", job.status === "running" && i === now && job.stage !== "load");
    li.classList.toggle("failed", job.status === "failed" && i === now);
  });
  // overall progress: each stage a quarter, extraction moves within its quarter
  const within = job.stage === "extract" ? job.progress : 0;
  const pct = job.status === "done" ? 100 : job.status === "queued" ? 0 : ((now + within) / STAGES.length) * 100;
  card.querySelector(".progress-fill").style.width = `${pct.toFixed(1)}%`;
  card.querySelector(".job-message").textContent = job.status === "queued" ? "Waiting for the job ahead to finish"
    : job.message ? (job.stage === "extract" && job.status === "running" ? `Reading the ${job.message}` : job.message) : "";
  card.classList.toggle("failed", job.status === "failed");

  // the page map, once the classifier has stored the pages
  const mapBox = card.querySelector(".job-map");
  if (!card._pages && job.doc_id && (["extract", "store"].includes(job.stage) || job.status === "done")) {
    card._pages = await api(`/api/documents/${enc(job.doc_id)}/pages`).catch(() => null);
    if (card._pages) {
      mapBox.replaceChildren(el("div", { class: "map-head" }, el("span", { class: "small muted" },
        `${card._pages.length} pages, statements found by the classifier`), pageLegend(card._pages)),
      pageMap(card._pages, { size: "compact", onPick: (p) => openSource({ docId: job.doc_id, page: p.page_no, printed: p.printed_page }) }));
    }
  }
  if (card._pages) {
    const m = job.status === "running" && job.message && job.message.match(/pages (\d+)-(\d+)/);
    if (m) {
      const range = [Number(m[1]), Number(m[2])];
      if (!card._ranges.some((r) => r[0] === range[0])) card._ranges.push(range);
    }
    mapBox.querySelectorAll(".cell").forEach((c) => {
      const n = Number(c.dataset.page);
      const inRange = ([a, b]) => n >= a && n <= b;
      const current = m && inRange([Number(m[1]), Number(m[2])]);
      c.classList.toggle("reading", Boolean(current));
      c.classList.toggle("read", job.status === "done" ? true
        : !current && card._ranges.some(inRange));
    });
  }

  if (job.status === "done" && !card._finished) {
    card._finished = true;
    invalidate();
    refreshStatus();
    const doc = await api(`/api/documents/${enc(job.doc_id)}`).catch(() => null);
    const company = doc ? doc.company : "";
    toast(`${job.doc_id} is ready: ${job.message}`, "good");
    card.querySelector(".job-done").replaceChildren(
      el("a", { class: "btn primary", href: `#/company/${enc(company)}` }, "See the figures"),
      el("a", { class: "btn", href: `#/ask?doc=${enc(job.doc_id)}` }, "Ask about this report"),
      el("a", { class: "btn", href: `#/report?company=${enc(company)}` }, "Build the PDF report"),
      el("a", { class: "btn ghost", href: `#/library/${enc(job.doc_id)}` }, "Statements and checks"));
    loadCompanies();
    loadRecent();
  }
  if (job.status === "failed" && !card._finished) {
    card._finished = true;
    toast(`${job.doc_id || "The report"} failed: ${job.message}`, "bad");
  }
}

// ------------------------------------------------------------------ companies already read
async function loadCompanies() {
  const box = $("#home-companies");
  const [cons, stand] = await Promise.all([analysis("consolidated"), analysis("standalone")]);
  const names = [...new Set([...cons, ...stand].map((r) => r.company))].sort();
  if (!names.length) {
    box.replaceChildren(el("p", { class: "muted" }, "No reports processed yet. The first one appears here when it is done."));
    return;
  }
  box.replaceChildren(...names.map((name) => {
    const pick = (rows) => rows.filter((r) => r.company === name && r.figures.revenue !== undefined)
      .sort((a, b) => a.fiscal_year - b.fiscal_year);
    let years = pick(cons);
    if (!years.length) years = pick(stand);
    if (!years.length) return null;
    const last = years[years.length - 1];
    const cur = last.currency || "INR";
    return el("a", { class: "company-card", href: `#/company/${enc(name)}` },
      el("div", { class: "cc-name" }, name),
      el("div", { class: "cc-meta" }, `FY${years[0].fiscal_year}–FY${last.fiscal_year}  ·  ${last.scope}`),
      el("div", { class: "cc-row" },
        el("div", {}, el("div", { class: "cc-label" }, `Revenue, FY${last.fiscal_year}`),
          el("div", { class: "cc-value mono" }, money(last.figures.revenue, cur)),
          el("div", { class: "cc-unit" }, `${cur} ${unitWord(cur)}`)),
        sparkline(years.map((y) => y.figures.revenue ?? null))),
      el("div", { class: "cc-foot" },
        el("span", {}, "Growth ", el("b", { class: "mono" }, signed(last.ratios.revenue_growth))),
        el("span", {}, "Net margin ", el("b", { class: "mono" }, fmt(last.ratios.net_margin, "pct")))));
  }).filter(Boolean));
}

async function loadRecent() {
  const jobs = await api("/api/jobs?limit=12").catch(() => []);
  for (const j of jobs) {
    if ((j.status === "queued" || j.status === "running") && !live.has(j.job_id)) {
      const card = jobCard(j);
      card._started = Date.parse(j.created_at) || Date.now();
      $("#queue").append(card);
      follow(j.job_id, card);
    }
  }
  const finished = jobs.filter((j) => j.status === "done" || j.status === "failed").slice(0, 6);
  $("#home-recent-wrap").hidden = !finished.length;
  $("#home-recent").replaceChildren(...finished.map((j) => el("li", { class: j.status },
    el("span", { class: `badge ${j.status}` }, j.status),
    j.status === "done" && j.doc_id ? el("a", { href: `#/library/${enc(j.doc_id)}` }, j.doc_id) : el("span", {}, j.doc_id || "–"),
    el("span", { class: "muted small grow" }, j.message || ""),
    el("span", { class: "muted small mono" }, new Date(j.updated_at).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })))));
}

// ------------------------------------------------------------------ the page
function build() {
  if (built) return;
  built = true;
  const input = $("#file-input");
  const zone = el("button", { type: "button", class: "dropzone", onclick: () => input.click() },
    el("div", { class: "dz-art", "aria-hidden": "true" }, el("i"), el("i"), el("i")),
    el("div", { class: "dz-title" }, "Drop annual reports here, or choose files"),
    el("div", { class: "dz-sub" }, "PDF, up to 200 MB each. Nothing leaves this machine."));
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));

  view.replaceChildren(
    el("header", { class: "hero" },
      el("div", { class: "eyebrow" }, "Annual report intelligence"),
      el("h1", { class: "display" }, "Every figure, traced to the page it came from."),
      el("p", { class: "lede" }, "A page classifier finds the financial statements in a report, a fine-tuned Qwen3.5-2B reads them, " +
        "and accounting checks decide which figures to keep. The figures feed ratios, peer valuation, a written " +
        "PDF analysis and answers to questions, each with its page.")),
    zone,
    el("datalist", { id: "known-companies" }),
    el("div", { id: "queue", class: "queue" }),
    el("ol", { class: "pipeline" }, ...[
      ["01", "Classify", "Every page labelled balance sheet, profit and loss, cash flow or other."],
      ["02", "Extract", "Statement pages turned into line items and columns by the extractor model."],
      ["03", "Validate", "Totals, balance and sign checks; a figure that fails is held back."],
      ["04", "Use", "Ratios, red flags, valuation against peers, chat and the PDF report."],
    ].map(([n, t, d]) => el("li", {}, el("span", { class: "mono muted" }, n), el("b", {}, t), el("span", {}, d)))),
    el("div", { class: "section-head" }, el("h2", {}, "Companies"),
      el("a", { href: "#/compare", class: "link" }, "Compare them")),
    el("div", { id: "home-companies", class: "company-grid" }),
    el("div", { id: "home-recent-wrap", hidden: true },
      el("div", { class: "section-head" }, el("h2", {}, "Recent processing")),
      el("ul", { id: "home-recent", class: "recent" })),
  );
}

export async function show() {
  build();
  const docs = await documents();
  $("#known-companies").replaceChildren(...companiesOf(docs).map((c) => el("option", { value: c })));
  await Promise.all([loadCompanies(), loadRecent()]);
}

window.addEventListener("finsight:data", () => { if (built && !view.hidden) loadCompanies(); });
