// Questions answered from the reports, streamed as the model writes, with numbered
// citations that open the page they came from.
import { $, el, enc, documents, companiesOf, docName, openSource, showTip, hideTip, elapsed } from "./core.js";

const view = $("#view-ask");
let built = false;
let busy = false;
const CITE = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

// ------------------------------------------------------------------ scope
function scopeValue() {
  const v = $("#ask-scope").value;
  if (v.startsWith("d:")) return { doc_id: v.slice(2) };
  if (v.startsWith("c:")) return { company: v.slice(2) };
  return {};
}

function scopeLabel() {
  const o = $("#ask-scope").selectedOptions[0];
  return o ? o.textContent : "All reports";
}

async function fillScopes(params = {}) {
  const docs = await documents();
  const sel = $("#ask-scope");
  const keep = params.doc ? `d:${params.doc}` : params.company ? `c:${params.company}` : sel.value;
  sel.replaceChildren(el("option", { value: "" }, "All reports"),
    el("optgroup", { label: "Company" }, ...companiesOf(docs).map((c) => el("option", { value: `c:${c}` }, c))),
    el("optgroup", { label: "One report" }, ...docs.slice().sort((a, b) => a.company.localeCompare(b.company) || b.fiscal_year - a.fiscal_year)
      .map((d) => el("option", { value: `d:${d.doc_id}` }, `${d.company}, FY${d.fiscal_year} (${d.doc_id})`))));
  if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
  suggestions(docs);
}

function suggestions(docs) {
  const box = $("#ask-suggest");
  if (!box) return;
  const s = scopeValue();
  let qs;
  if (s.company || s.doc_id) {
    const doc = s.doc_id ? docs.find((d) => d.doc_id === s.doc_id) : null;
    const c = doc ? doc.company : s.company;
    const fy = doc ? doc.fiscal_year : Math.max(...docs.filter((d) => d.company === c).map((d) => d.fiscal_year));
    qs = [`What was ${c}'s revenue from operations in FY${fy}?`, `How much does ${c} borrow, and has it gone up?`,
      `What does ${c} say about electric vehicles?`, `What risks does ${c} describe around raw material prices?`];
  } else {
    qs = ["What do the reports say about electric vehicles?", "Which companies talk about export markets, and what do they say?",
      "What dividends were recommended?", "What do the reports say about semiconductor or chip shortages?"];
  }
  box.replaceChildren(...qs.map((q) => el("button", { type: "button", class: "chip", onclick: () => ask(q) }, q)));
}

// ------------------------------------------------------------------ rendering an answer
function citeTip(c) {
  return [el("b", {}, `[${c.n}] ${docName(c.doc_id)}, ${c.printed_page ? `p. ${c.printed_page}` : `page ${c.page_no}`}`),
    el("div", { class: "tip-sub" }, c.kind === "figure" ? "Validated figures" : "Report text"),
    el("div", { class: "tip-quote" }, c.text.length > 260 ? `${c.text.slice(0, 260)}…` : c.text)];
}

const openCitation = (c) => openSource({ docId: c.doc_id, page: c.page_no, printed: c.printed_page,
  title: `Source ${c.n}: ${c.kind === "figure" ? "validated figures" : "report text"}`, quote: c.text });

function markNumbers(text, unsupported) {
  if (!unsupported.length) return [text];
  const esc = unsupported.map((u) => u.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).sort((a, b) => b.length - a.length);
  const re = new RegExp(`(?<![\\d.,])(${esc.join("|")})(?![\\d])`, "g");
  const out = [];
  let last = 0;
  for (const m of text.matchAll(re)) {
    out.push(text.slice(last, m.index), el("mark", { class: "unsupported", title: "Not found in the sources, or in a different unit" }, m[0]));
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

function inline(text, byN, unsupported) {
  const nodes = [];
  let last = 0;
  for (const m of text.matchAll(CITE)) {
    nodes.push(...bold(text.slice(last, m.index), unsupported));
    const chips = m[1].split(",").map((x) => Number(x.trim())).filter((n) => byN.has(n)).map((n) => {
      const c = byN.get(n);
      return el("button", { type: "button", class: "cite", onclick: () => openCitation(c),
        onmousemove: (e) => showTip(e, citeTip(c)), onmouseleave: hideTip }, String(n));
    });
    nodes.push(el("span", { class: "cites" }, ...chips));
    last = m.index + m[0].length;
  }
  nodes.push(...bold(text.slice(last), unsupported));
  return nodes;
}

function bold(text, unsupported) {
  return text.split(/\*\*(.+?)\*\*/g).flatMap((part, i) =>
    i % 2 ? [el("strong", {}, ...markNumbers(part, unsupported))] : markNumbers(part, unsupported));
}

function answerBody(text, sources, unsupported) {
  const byN = new Map(sources.map((c) => [c.n, c]));
  return text.split(/\n{2,}/).map((para) => {
    const lines = para.split("\n").filter((l) => l.trim());
    if (lines.length > 1 && lines.every((l) => /^\s*([-*]|\d+\.)\s+/.test(l))) {
      return el("ul", {}, ...lines.map((l) => el("li", {}, ...inline(l.replace(/^\s*([-*]|\d+\.)\s+/, ""), byN, unsupported))));
    }
    return el("p", {}, ...inline(lines.join(" "), byN, unsupported));
  });
}

function sourceCard(c, cited) {
  return el("button", { type: "button", class: `source${cited ? " cited" : ""}`, onclick: () => openCitation(c) },
    el("span", { class: "source-n mono" }, String(c.n)),
    el("span", { class: "source-body" },
      el("span", { class: "source-head" }, el("b", {}, docName(c.doc_id)),
        el("span", { class: "muted" }, c.printed_page ? `p. ${c.printed_page}` : `page ${c.page_no}`),
        el("span", { class: `kind ${c.kind}` }, c.kind === "figure" ? "Validated figures" : "Report text")),
      el("span", { class: "source-text" }, c.text.length > 220 ? `${c.text.slice(0, 220)}…` : c.text)));
}

function finish(card, ans, started) {
  const cited = new Set(ans.citations.map((c) => c.n));
  const body = card.querySelector(".answer-body");
  body.classList.remove("streaming");
  const units = ans.unit_mismatch || [];
  const marked = [...ans.unsupported, ...units.map((u) => u.split(" ")[0])];
  body.replaceChildren(...answerBody(ans.text || "The model gave no answer.", ans.sources, marked));
  const extra = ans.sources.filter((c) => !cited.has(c.n));
  const problems = [
    ans.unsupported.length ? `Not found in any source: ${ans.unsupported.join(", ")}.` : null,
    units.length ? `Unit differs from the source: ${units.join("; ")}.` : null,
  ].filter(Boolean);
  card.querySelector(".answer-foot").replaceChildren(
    problems.length ? el("div", { class: "check bad" }, el("span", { class: "flag-tag" }, "Check"),
      `${problems.join(" ")} Verify before use.`)
      : ans.text && cited.size ? el("div", { class: "check good" }, el("span", { class: "flag-tag" }, "Checked"),
        "Every number appears in a source, in the source's unit.") : null,
    ans.citations.length ? el("div", { class: "sources" }, ...ans.citations.map((c) => sourceCard(c, true)))
      : el("p", { class: "muted small" }, "The answer cites no source."),
    extra.length ? el("details", { class: "more-sources" }, el("summary", {}, `${extra.length} more sources given to the model`),
      el("div", { class: "sources" }, ...extra.map((c) => sourceCard(c, false)))) : null);
  card.querySelector(".answer-status").replaceChildren(el("span", { class: "mono" }, ans.model),
    el("span", {}, `  ·  ${elapsed(Date.now() - started)}  ·  cited ${cited.size} of ${ans.sources.length} sources`));
}

// ------------------------------------------------------------------ asking
async function ask(question) {
  if (busy || !question.trim()) return;
  busy = true;
  $("#ask-send").disabled = true;
  $("#ask-empty")?.remove();
  const started = Date.now();
  const thread = $("#thread");
  thread.append(el("div", { class: "msg q" }, el("div", { class: "q-scope" }, scopeLabel()), el("div", {}, question)));
  const status = el("div", { class: "answer-status" }, el("span", { class: "pulse" }),
    el("span", { class: "s-text" }, "Searching the reports"), el("span", { class: "t mono muted" }));
  const body = el("div", { class: "answer-body streaming" });
  const card = el("article", { class: "msg a" }, status, body, el("div", { class: "answer-foot" }));
  thread.append(card);
  card.scrollIntoView({ behavior: "smooth", block: "end" });
  const timer = setInterval(() => {
    const t = status.querySelector(".t");
    if (t) t.textContent = `  ${elapsed(Date.now() - started)}`;
  }, 500);

  let raw = "";
  try {
    const resp = await fetch("/api/chat/stream", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, ...scopeValue() }) });
    if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || resp.statusText);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let done = false;
    while (!done) {
      const chunk = await reader.read();
      done = chunk.done;
      buf += dec.decode(chunk.value || new Uint8Array(), { stream: !done });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i);
        buf = buf.slice(i + 2);
        for (const line of block.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const ev = JSON.parse(line.slice(6));
          if (ev.event === "sources") {
            const figs = ev.sources.filter((s) => s.kind === "figure").length;
            status.querySelector(".s-text").textContent = `Reading ${ev.sources.length} sources: ` +
              `${ev.sources.length - figs} passages${figs ? `, ${figs} sets of validated figures` : ""}`;
          } else if (ev.event === "token") {
            raw += ev.text;
            body.textContent = raw;
            if (thread.scrollHeight - window.scrollY < window.innerHeight * 2) card.scrollIntoView({ block: "end" });
          } else if (ev.event === "answer") {
            finish(card, ev, started);
          } else if (ev.event === "error") {
            throw new Error(ev.detail);
          }
        }
      }
    }
  } catch (err) {
    body.classList.remove("streaming");
    status.replaceChildren(el("span", { class: "bad-text" }, "No answer"));
    body.replaceChildren(el("p", { class: "error-text" }, err.message));
  } finally {
    clearInterval(timer);
    busy = false;
    $("#ask-send").disabled = false;
    $("#ask-input").focus();
  }
}

// ------------------------------------------------------------------ the page
function build() {
  built = true;
  const input = el("textarea", { id: "ask-input", rows: 1, placeholder: "Ask about revenue, debt, risks, plans, anything in the reports",
    autocomplete: "off" });
  input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight, 180)}px`; });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask-form").requestSubmit(); }
  });
  const scope = el("select", { id: "ask-scope", "aria-label": "Reports to search" });
  scope.addEventListener("change", async () => suggestions(await documents()));

  view.replaceChildren(
    el("header", { class: "page-head" },
      el("div", {}, el("div", { class: "eyebrow" }, "Ask the reports"),
        el("h1", { class: "display" }, "Questions, answered from the pages."),
        el("div", { class: "meta" }, "Hybrid keyword and embedding search finds the passages; for a company, its validated figures are added. " +
          "qwen3.5:2b writes the answer on this machine and cites each source.")),
      el("div", { class: "head-actions" }, el("label", { class: "field-inline" }, "Search in", scope),
        el("button", { type: "button", class: "btn ghost", onclick: () => {
          $("#thread").replaceChildren(empty());
          documents().then(suggestions);
        } }, "Clear"))),
    el("div", { id: "thread", class: "thread" }, empty()),
    el("form", { id: "ask-form", class: "composer" }, input,
      el("button", { id: "ask-send", type: "submit", class: "btn primary" }, "Ask")),
  );
  $("#ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    input.style.height = "auto";
    ask(q);
  });
}

function empty() {
  return el("div", { id: "ask-empty", class: "ask-empty" },
    el("div", { class: "muted small" }, "Try one of these"),
    el("div", { id: "ask-suggest", class: "chips" }));
}

export async function show(params) {
  if (!built) build();
  await fillScopes(params);
  $("#ask-input").focus();
}
