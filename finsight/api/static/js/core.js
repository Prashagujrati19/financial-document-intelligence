// Shared helpers: requests, element building, number formats, the source drawer,
// the tooltip and small notices.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
export const enc = encodeURIComponent;

export async function api(path, options) {
  const resp = await fetch(path, options);
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const err = new Error(typeof body.detail === "string" ? body.detail : resp.statusText);
    err.status = resp.status;
    throw err;
  }
  return body;
}

// el("a", {href, class, onclick}, child, ...): null, false and undefined children are skipped
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (k === "html") node.innerHTML = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

const SVGNS = "http://www.w3.org/2000/svg";
export function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

// ------------------------------------------------------------------ formats
export const words = (key) => key.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
export const unitWord = (currency) => (currency === "INR" ? "crore" : "million");

// INR amounts are grouped the Indian way (1,83,266), others the international way (183,266)
export function money(v, currency = "INR", digits = 0) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return v.toLocaleString(currency === "INR" ? "en-IN" : "en-US",
    { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function fmt(v, kind, currency) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (kind === "pct") return `${(v * 100).toFixed(1)}%`;
  if (kind === "x") return `${v.toFixed(2)}x`;
  if (kind === "int") return String(v);
  return money(v, currency);
}

export function signed(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(digits)}%`;
}

// a page number counts printed pages; the server opens the PDF at the page that holds it
export const pdfUrl = (docId, page) => (page ? `/api/documents/${enc(docId)}/page/${page}` : `/api/documents/${enc(docId)}/pdf`);
export const docName = (docId) => docId.replace(/_/g, " ");

export function elapsed(ms) {
  const s = Math.round(ms / 1000);
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}

// ------------------------------------------------------------------ source drawer
const drawer = $("#drawer");

export function openSource({ docId, page, printed, title, quote }) {
  $("#drawer-title").textContent = title || docName(docId);
  $("#drawer-sub").textContent = [docName(docId), printed ? `printed page ${printed}` : page ? `page ${page}` : null]
    .filter(Boolean).join("  ·  ");
  $("#drawer-open").href = pdfUrl(docId, page);
  const q = $("#drawer-quote");
  q.hidden = !quote;
  q.textContent = quote ? (quote.length > 600 ? `${quote.slice(0, 600)}…` : quote) : "";
  // a fresh frame, so the PDF viewer opens at the page even when only the page changes
  $("#drawer-frame").replaceChildren(el("iframe", { src: pdfUrl(docId, page), title: "Source page" }));
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
}

export function closeSource() {
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  setTimeout(() => { if (!drawer.classList.contains("open")) $("#drawer-frame").replaceChildren(); }, 250);
}
$("#drawer-close").addEventListener("click", closeSource);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSource(); });

// a figure's source as the analysis endpoint gives it: {doc_id, page_nos, prior_year_column}
export const openFigure = (src, title) => openSource({ docId: src.doc_id, page: src.page_nos[0], title });

// ------------------------------------------------------------------ tooltip
const tip = $("#tooltip");
export function showTip(evt, content) {
  tip.replaceChildren(...(Array.isArray(content) ? content : [content]));
  tip.hidden = false;
  const pad = 14;
  const x = Math.min(evt.clientX + pad, window.innerWidth - tip.offsetWidth - pad);
  const y = evt.clientY - tip.offsetHeight - pad;
  tip.style.left = `${Math.max(pad, x)}px`;
  tip.style.top = `${y < pad ? evt.clientY + pad : y}px`;
}
export const hideTip = () => { tip.hidden = true; };

// ------------------------------------------------------------------ notices
export function toast(message, kind = "") {
  const node = el("div", { class: `toast ${kind}` }, message);
  $("#toasts").append(node);
  setTimeout(() => node.classList.add("leaving"), 4200);
  setTimeout(() => node.remove(), 4600);
}

// ------------------------------------------------------------------ shared data
let docsCache = null;
export async function documents(force = false) {
  if (!docsCache || force) docsCache = await api("/api/documents");
  return docsCache;
}
export const companiesOf = (docs) => [...new Set(docs.map((d) => d.company))].sort();

const analysisCache = new Map();
export async function analysis(scope = "consolidated", force = false) {
  if (!analysisCache.has(scope) || force) analysisCache.set(scope, api(`/api/analysis?scope=${scope}`));
  try {
    return await analysisCache.get(scope);
  } catch (err) {
    analysisCache.delete(scope);
    throw err;
  }
}

// called after a report is processed, so every view reads the new figures
export function invalidate() {
  docsCache = null;
  analysisCache.clear();
  window.dispatchEvent(new CustomEvent("finsight:data"));
}

// rows of /api/analysis for a company, oldest year first; falls back to standalone
export async function companyYears(company, scope) {
  const rows = (await analysis(scope)).filter((r) => r.company === company);
  return rows.sort((a, b) => a.fiscal_year - b.fiscal_year);
}

// ------------------------------------------------------------------ number animation
const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
export function countUp(node, value, format, ms = 700) {
  if (still || value === null || value === undefined || Number.isNaN(value)) {
    node.textContent = format(value);
    return;
  }
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - start) / ms);
    const eased = 1 - (1 - t) ** 3;
    node.textContent = format(value * eased);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ------------------------------------------------------------------ system status
export async function refreshStatus() {
  let s;
  try {
    s = await api("/api/status");
  } catch {
    $("#system-list").replaceChildren(el("li", { class: "bad" }, el("i"), "API not answering"));
    return null;
  }
  const row = (ok, name, detail) => el("li", { class: ok ? "ok" : "bad", title: detail },
    el("i"), el("span", {}, name), el("small", {}, ok ? "ready" : "missing"));
  $("#system-list").replaceChildren(
    row(s.classifier.ready, "Page classifier", s.classifier.name),
    row(s.extractor.ready, "Extractor", s.extractor.name),
    row(s.chat.ready, "Chat model", s.chat.name),
    row(true, s.embedder.tuned ? "Search, tuned" : "Search, base", s.embedder.name),
    el("li", { class: "count" }, `${s.documents} reports, ${s.companies} companies`),
  );
  if (!s.ollama) $("#system-list").prepend(el("li", { class: "bad" }, el("i"), "Ollama is not running"));
  return s;
}
