// Questions about the reports, answered with page citations (POST /api/chat).
// Uses api(), el() and $() from app.js.

const chatLog = $("#chat-log");

async function loadChatCompanies() {
  const docs = await api("/api/documents");
  const names = [...new Set(docs.map((d) => d.company))].sort();
  const pick = $("#chat-company");
  const keep = pick.value;
  pick.replaceChildren(el("option", { value: "" }, "All companies"), ...names.map((n) => el("option", { value: n }, n)));
  if (names.includes(keep)) pick.value = keep;
}

function citationLink(c) {
  const page = c.printed_page ?? c.page_no;
  const a = el("a", { href: `/api/documents/${encodeURIComponent(c.doc_id)}/pdf#page=${c.page_no}`, target: "_blank" },
    `[${c.n}] ${c.doc_id.replace(/_/g, " ")}, p. ${page}`);
  const kind = el("span", { class: "muted small" }, c.kind === "figure" ? " validated figures" : " report text");
  const quote = el("div", { class: "quote" }, c.text.length > 420 ? `${c.text.slice(0, 420)}…` : c.text);
  return el("li", {}, a, kind, quote);
}

function showAnswer(question, ans) {
  const parts = [el("p", { class: "question" }, question), el("p", { class: "answer" }, ans.text)];
  if (ans.unsupported.length) {
    parts.push(el("p", { class: "warning" },
      `Not found in any source, check before use: ${ans.unsupported.join(", ")}.`));
  }
  if (ans.citations.length) {
    parts.push(el("details", { open: "" }, el("summary", {}, `Sources cited (${ans.citations.length})`),
      el("ul", { class: "citations" }, ...ans.citations.map(citationLink))));
  } else {
    parts.push(el("p", { class: "muted small" }, "The answer cites no source."));
  }
  chatLog.prepend(el("article", { class: "exchange" }, ...parts));
}

$("#chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("#chat-question").value.trim();
  if (!question) return;
  const button = $("#chat-form button");
  button.disabled = true;
  $("#chat-status").textContent = "Searching the reports and writing the answer…";
  try {
    const ans = await api("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, company: $("#chat-company").value || null }),
    });
    showAnswer(question, ans);
    $("#chat-question").value = "";
    $("#chat-status").textContent = "";
  } catch (err) {
    $("#chat-status").textContent = `No answer: ${err.message}`;
  } finally {
    button.disabled = false;
  }
});

document.querySelector('nav button[data-view="chat"]').addEventListener("click", loadChatCompanies);
