// SVG charts drawn by hand: bars for one figure over the years, lines for two or three
// ratios, a small trend line, and the page map of a report.
import { el, svg, showTip, hideTip, money, fmt, docName } from "./core.js";

export const LABEL_NAMES = { balance_sheet: "Balance sheet", profit_loss: "Profit and loss",
  cash_flow: "Cash flow", notes: "Notes", other: "Other pages" };

// ------------------------------------------------------------------ bars
// points: [{label, value, source, prior}]; one series, so one colour and no legend
export function barChart(target, points, { currency = "INR", unit = "", onPick } = {}) {
  const W = 360, H = 200, top = 26, bottom = 26, left = 4, right = 4;
  const values = points.map((p) => p.value).filter((v) => v !== null && v !== undefined);
  if (!values.length) { target.replaceChildren(el("p", { class: "muted small" }, "No figures for these years.")); return; }
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Bar chart" });
  const lo = Math.min(0, ...values), hi = Math.max(0, ...values);
  const y = (v) => top + (hi - v) / (hi - lo || 1) * (H - top - bottom);
  const slot = (W - left - right) / points.length;
  const bw = Math.min(44, slot * 0.5);
  for (const f of [0.5, 1]) {        // two quiet gridlines
    const v = hi * f;
    if (v > 0) chart.append(svg("line", { x1: left, x2: W - right, y1: y(v), y2: y(v), class: "grid" }));
  }
  const last = points.map((p) => p.value !== null && p.value !== undefined).lastIndexOf(true);
  points.forEach((p, i) => {
    const cx = left + slot * (i + 0.5);
    chart.append(svg("text", { x: cx, y: H - 8, class: "tick" }, p.label));
    if (p.value === null || p.value === undefined) return;
    const y0 = y(0), y1 = y(p.value);
    const h = Math.max(Math.abs(y0 - y1), 1);
    const r = Math.min(4, h / 2);
    const x0 = cx - bw / 2, x1 = cx + bw / 2;
    const up = p.value >= 0;
    const s = up ? 1 : -1;      // the rounded end is the data end, the baseline end is square
    const d = `M${x0},${y0} V${y1 + s * r} Q${x0},${y1} ${x0 + r},${y1} H${x1 - r} Q${x1},${y1} ${x1},${y1 + s * r} V${y0} Z`;
    const bar = svg("path", { d, class: `bar${p.prior ? " prior" : ""}${i === last ? " latest" : ""}` });
    chart.append(bar);
    if (i === last) {
      chart.append(svg("text", { x: cx, y: up ? y1 - 8 : y1 + 16, class: "value" }, money(p.value, currency)));
    }
    const hit = svg("rect", { x: cx - slot / 2, y: 0, width: slot, height: H - bottom + 4, class: "hit" });
    hit.addEventListener("mousemove", (e) => {
      bar.classList.add("hover");
      showTip(e, [el("b", {}, p.label), el("div", { class: "tip-value" }, `${money(p.value, currency)} ${unit}`),
        p.source ? el("div", { class: "tip-sub" }, `${docName(p.source.doc_id)}, page ${p.source.page_nos[0]}` +
          (p.prior ? ", prior-year column" : "")) : null,
        p.source ? el("div", { class: "tip-hint" }, "Click to open the page") : null]);
    });
    hit.addEventListener("mouseleave", () => { bar.classList.remove("hover"); hideTip(); });
    if (p.source && onPick) hit.addEventListener("click", () => onPick(p));
    chart.append(hit);
  });
  chart.append(svg("line", { x1: left, x2: W - right, y1: y(0), y2: y(0), class: "axis" }));
  target.replaceChildren(chart);
}

// ------------------------------------------------------------------ lines
// series: [{name, values: [number|null], color}] over labels; ends are labelled, so no legend
export function lineChart(target, labels, series, kind = "pct") {
  const W = 360, H = 200, top = 18, bottom = 26, left = 6, right = 104;
  const all = series.flatMap((s) => s.values).filter((v) => v !== null && v !== undefined);
  if (!all.length || labels.length < 2) {
    target.replaceChildren(el("p", { class: "muted small" }, "Needs two years of figures."));
    return;
  }
  const lo = Math.min(0, ...all), hi = Math.max(...all) * 1.1 || 1;
  const x = (i) => left + 18 + i * ((W - left - right - 36) / (labels.length - 1));
  const y = (v) => top + (hi - v) / (hi - lo || 1) * (H - top - bottom);
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Line chart" });
  chart.append(svg("line", { x1: left, x2: W - right + 6, y1: y(0), y2: y(0), class: "axis" }));
  labels.forEach((l, i) => chart.append(svg("text", { x: x(i), y: H - 8, class: "tick" }, l)));

  // end labels, nudged apart so they never overlap
  const ends = series.map((s) => {
    const i = s.values.map((v) => v !== null && v !== undefined).lastIndexOf(true);
    return { s, i, y: i < 0 ? null : y(s.values[i]) };
  }).filter((e) => e.y !== null).sort((a, b) => a.y - b.y);
  for (let k = 1; k < ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 15);

  for (const s of series) {
    let d = "";
    s.values.forEach((v, i) => {
      if (v === null || v === undefined) return;
      d += `${d ? "L" : "M"}${x(i)},${y(v)} `;
    });
    chart.append(svg("path", { d, class: "line", stroke: s.color }));
    s.values.forEach((v, i) => {
      if (v === null || v === undefined) return;
      chart.append(svg("circle", { cx: x(i), cy: y(v), r: 4, class: "dot", fill: s.color }));
    });
  }
  for (const e of ends) {
    chart.append(svg("text", { x: x(e.i) + 12, y: e.y + 4, class: "end-label" }, `${e.s.name} ${fmt(e.s.values[e.i], kind)}`));
  }

  // crosshair over the nearest year
  const cross = svg("line", { x1: 0, x2: 0, y1: top - 6, y2: H - bottom, class: "crosshair", visibility: "hidden" });
  chart.append(cross);
  const hit = svg("rect", { x: 0, y: 0, width: W - right + 10, height: H, class: "hit" });
  hit.addEventListener("mousemove", (e) => {
    const box = chart.getBoundingClientRect();
    const px = (e.clientX - box.left) / box.width * W;
    let i = 0;
    labels.forEach((_, k) => { if (Math.abs(x(k) - px) < Math.abs(x(i) - px)) i = k; });
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    showTip(e, [el("b", {}, labels[i]), ...series.map((s) => el("div", { class: "tip-row" },
      el("i", { class: "swatch", style: `background:${s.color}` }), `${s.name} `, el("span", { class: "tip-value" }, fmt(s.values[i], kind))))]);
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  chart.append(hit);
  target.replaceChildren(chart);
}

// ------------------------------------------------------------------ small trend line
export function sparkline(values) {
  const W = 120, H = 34, pad = 4;
  const pts = values.map((v, i) => [i, v]).filter(([, v]) => v !== null && v !== undefined);
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "spark", "aria-hidden": "true" });
  if (pts.length < 2) return chart;
  const vs = pts.map(([, v]) => v);
  const lo = Math.min(...vs), hi = Math.max(...vs);
  const x = (i) => pad + i * ((W - 2 * pad) / (values.length - 1));
  const y = (v) => H - pad - (v - lo) / (hi - lo || 1) * (H - 2 * pad);
  chart.append(svg("path", { d: pts.map(([i, v], k) => `${k ? "L" : "M"}${x(i)},${y(v)}`).join(" "), class: "spark-line" }));
  const [li, lv] = pts[pts.length - 1];
  chart.append(svg("circle", { cx: x(li), cy: y(lv), r: 3, class: "spark-dot" }));
  return chart;
}

// ------------------------------------------------------------------ page map
// every page of a report as a cell, coloured by what the classifier said it is
export function pageMap(pages, { onPick, size = "" } = {}) {
  const grid = el("div", { class: `page-map ${size}` });
  for (const p of pages) {
    const cell = el("button", { type: "button", class: `cell ${p.label}`, "data-page": p.page_no,
      "aria-label": `Page ${p.page_no}, ${LABEL_NAMES[p.label] || p.label}` });
    cell.addEventListener("mousemove", (e) => showTip(e, [el("b", {}, `page ${p.page_no}`
      + (p.printed_page ? `, printed ${p.printed_page}` : "")),
    el("div", {}, LABEL_NAMES[p.label] || p.label),
    p.confidence !== undefined && p.confidence !== null ? el("div", { class: "tip-sub" }, `classifier confidence ${(p.confidence * 100).toFixed(0)}%`) : null]));
    cell.addEventListener("mouseleave", hideTip);
    if (onPick) cell.addEventListener("click", () => onPick(p));
    grid.append(cell);
  }
  return grid;
}

export function pageLegend(pages) {
  const counts = {};
  for (const p of pages) counts[p.label] = (counts[p.label] || 0) + 1;
  return el("div", { class: "legend" }, ...["balance_sheet", "profit_loss", "cash_flow", "notes", "other"].map((k) =>
    el("span", {}, el("i", { class: `swatch ${k}` }), `${LABEL_NAMES[k]} `, el("b", {}, String(counts[k] || 0)))));
}

// a whole report as one thin strip, a mark wherever a statement page sits
export function pageStrip(pages) {
  const W = 300, H = 14;
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "strip", preserveAspectRatio: "none", "aria-hidden": "true" });
  chart.append(svg("rect", { x: 0, y: 0, width: W, height: H, class: "strip-bg" }));
  const w = Math.max(W / pages.length, 1.2);
  pages.forEach((p, i) => {
    if (p.label === "other") return;
    chart.append(svg("rect", { x: i * W / pages.length, y: 0, width: w, height: H, class: `strip-mark ${p.label}` }));
  });
  return chart;
}
