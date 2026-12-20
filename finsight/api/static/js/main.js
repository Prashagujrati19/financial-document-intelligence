// Routing between the views, the global drop target, keyboard shortcuts and the model status.
import { $, $$, refreshStatus, closeSource, toast } from "./core.js";
import * as home from "./home.js";
import * as company from "./company.js";
import * as compare from "./compare.js";
import * as ask from "./ask.js";
import * as report from "./report.js";
import * as library from "./library.js";

const ROUTES = { "": home, company, compare, ask, report, library };
const NAMES = { "": "home", company: "company", compare: "compare", ask: "ask", report: "report", library: "library" };

// #/company/Maruti%20Suzuki?scope=standalone -> {route: "company", name: "Maruti Suzuki", scope: "standalone"}
function parse() {
  const [path, query = ""] = location.hash.replace(/^#\/?/, "").split("?");
  const [route, ...rest] = path.split("/");
  const params = Object.fromEntries(new URLSearchParams(query));
  const arg = rest.length ? decodeURIComponent(rest.join("/")) : undefined;
  if (route === "company") params.name = arg;
  if (route === "library") params.doc = arg;
  return { route: route in ROUTES ? route : "", params };
}

let token = 0;
async function go() {
  const { route, params } = parse();
  const name = NAMES[route];
  const mine = ++token;
  $$(".view").forEach((v) => { v.hidden = v.id !== `view-${name}`; });
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === name));
  closeSource();
  try {
    await ROUTES[route].show(params);
  } catch (err) {
    if (mine === token) toast(`Could not load this page: ${err.message}`, "bad");
    console.error(err);
  }
  if (mine === token && !params.keepScroll) window.scrollTo({ top: 0 });
}
window.addEventListener("hashchange", go);

// ------------------------------------------------------------------ files from anywhere
const overlay = $("#drop-overlay");
let depth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
window.addEventListener("dragenter", (e) => { if (hasFiles(e)) { depth += 1; overlay.hidden = false; } });
window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) overlay.hidden = true; });
window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  depth = 0;
  overlay.hidden = true;
  receive(e.dataTransfer.files);
});

async function receive(files) {
  if (!files.length) return;
  if (parse().route !== "") {
    location.hash = "#/";
    await new Promise((r) => setTimeout(r, 50));
  }
  home.addFiles(files);
}
$("#upload-button").addEventListener("click", () => $("#file-input").click());
$("#file-input").addEventListener("change", (e) => { receive([...e.target.files]); e.target.value = ""; });

// ------------------------------------------------------------------ keys 1-6 move between views
const KEYS = ["#/", "#/company", "#/compare", "#/ask", "#/report", "#/library"];
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
  const i = Number(e.key) - 1;
  if (i >= 0 && i < KEYS.length) location.hash = KEYS[i];
});

refreshStatus();
setInterval(refreshStatus, 30000);
go();
