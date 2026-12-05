// Graph view: the experiments of the closeout file as a tree table. Each row is one experiment under its parent
// (file-tree connectors), then its family, method and comparison, then its score on an axis shared by all rows.
// Relations other than the parent are chips on the target row. Text from the file is shown as written.
const EG_VS = {better: "better than its control", indistinguishable: "no clear difference from its control", worse: "worse than its control"};
const EG_UNREVIEWED = {scored: "not reviewed", under_review: "under review", not_accepted: "not accepted"};
const EG_ROW = 28, EG_STEP = 14;
const egScore = v => v == null ? "—" : (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);
const egSigned = v => v == null ? "" : (v < 0 ? "−" : "+") + Math.abs(v).toFixed(2);

function egModel(g) {
  const by = new Map(g.experiments.map(e => [e.number, e])), kids = new Map([[0, []]]);
  for (const e of g.experiments) kids.set(e.number, []);
  for (const e of g.experiments) kids.get(e.parent).push(e.number);
  for (const list of kids.values()) list.sort((a, b) => a - b);
  // The selected experiment's parent chain, and for each node on it the child that continues it.
  const chain = new Set(), next = new Map();
  for (let n = by.has(g.selected) ? g.selected : null; n != null; n = n ? by.get(n).parent : null) chain.add(n);
  for (const n of chain) if (n) next.set(by.get(n).parent, n);
  const rows = [], stack = [[0, []]];
  while (stack.length) {
    const [n, anc] = stack.pop();
    rows.push({n, anc, e: by.get(n)});
    for (const k of [...kids.get(n)].reverse()) stack.push([k, [...anc, n]]);
  }
  const pairs = g.relations.flatMap(r => r.to.map(to => ({...r, to})));
  const related = new Map(g.experiments.map(e => [e.number, new Set([e.number, ...(e.parent ? [e.parent] : []), ...kids.get(e.number)])]));
  for (const p of pairs) { related.get(p.from).add(p.to); related.get(p.to).add(p.from); }
  const families = [];
  for (const e of g.experiments) if (e.family && !families.includes(e.family)) families.push(e.family);
  const scores = [...g.experiments.filter(e => e.kind !== "study").map(e => e.score), g.baseline_score].filter(v => v != null);
  return {by, kids, chain, next, rows, pairs, related, families, axis: egAxis(scores), depth: Math.max(...rows.map(r => r.anc.length))};
}

// Axis range from the data with a little room at both ends, and round ticks inside it.
function egAxis(values) {
  if (!values.length) return null;
  let lo = Math.min(...values), hi = Math.max(...values);
  const pad = (hi - lo) * .06 || Math.abs(hi) * .05 || .5;
  lo -= pad; hi += pad;
  const raw = (hi - lo) / 4, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(k => k * mag).find(s => s >= raw);
  const ticks = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) ticks.push(Number(t.toFixed(10)));
  return {lo, hi, ticks, x: v => (v - lo) / (hi - lo) * 100, label: t => (t < 0 ? "−" : "") + Math.abs(t).toFixed(Math.max(0, -Math.floor(Math.log10(step))))};
}

const egCx = level => 6 + level * EG_STEP;
function egTree(r, m, width) {
  const d = r.anc.length, path = [...r.anc, r.n], light = [], heavy = [], down = [];
  const seg = (x1, y1, x2, y2, h) => {
    (h ? heavy : light).push(`M${x1} ${y1}L${x2} ${y2}`);
    if (y2 === EG_ROW) down.push([x1, h]);  // lines that continue into the next row
  };
  const later = (p, c) => { const s = m.kids.get(p); return s[s.length - 1] !== c; };
  const chainLater = (p, c) => m.next.get(p) > c;
  for (let L = 0; L <= d - 2; L++) if (later(path[L], path[L + 1])) seg(egCx(L), 0, egCx(L), EG_ROW, chainLater(path[L], path[L + 1]));
  const mid = EG_ROW / 2, x = egCx(d), on = m.chain.has(r.n);
  if (d >= 1) {
    const p = path[d - 1];
    seg(egCx(d - 1), 0, egCx(d - 1), mid, on || chainLater(p, r.n));
    seg(egCx(d - 1), mid, x - 6, mid, on);
    if (later(p, r.n)) seg(egCx(d - 1), mid, egCx(d - 1), EG_ROW, chainLater(p, r.n));
  }
  if (m.kids.get(r.n).length) seg(x, mid + 5, x, EG_ROW, on && m.next.has(r.n));
  const kind = !r.n ? `<circle class="eg-mk" cx="${x}" cy="${mid}" r="4"/>` : r.e.kind === "study"
    ? `<path class="eg-mk" d="M${x} ${mid - 5}L${x + 5} ${mid}L${x} ${mid + 5}L${x - 5} ${mid}Z"/>` : `<rect class="eg-mk" x="${x - 4}" y="${mid - 4}" width="8" height="8"/>`;
  const label = r.n ? String(r.n) : "Baseline";
  const svg = unsafe(`<svg width="${width}" height="${EG_ROW}" aria-hidden="true">${light.length ? `<path class="eg-ln" d="${light.join("")}"/>` : ""}${heavy.length ? `<path class="eg-ln eg-heavy" d="${heavy.join("")}"/>` : ""}${kind}<text class="eg-num" x="${x + 9}" y="${mid + 4.5}">${label}</text></svg>`);
  return {svg, down};
}

const EG_SHAPE = {better: "M0 -5.5L5.5 4L-5.5 4Z", worse: "M0 5.5L5.5 -4L-5.5 -4Z", indistinguishable: null};
function egDot(e) {
  const shape = EG_SHAPE[e.control];
  const fill = e.status === "accepted" ? "eg-fill" : "eg-hollow";
  if (shape) return `<path class="eg-dot eg-v-${e.control} ${fill}" d="${shape}"/>`;
  if (e.control === "indistinguishable") return `<circle class="eg-dot eg-v-same ${fill}" r="4.5"/>`;
  return `<path class="eg-dot eg-v-none" d="M0 -6V6"/>`;
}
function egAxisCell(r, m, g) {
  const a = m.axis, parts = [];
  if (a) {
    for (const t of a.ticks) parts.push(`<line class="eg-grid" x1="${a.x(t)}%" x2="${a.x(t)}%" y1="0" y2="${EG_ROW}"/>`);
    if (g.baseline_score != null) parts.push(`<line class="eg-base" x1="${a.x(g.baseline_score)}%" x2="${a.x(g.baseline_score)}%" y1="0" y2="${EG_ROW}"/>`);
  }
  const e = r.e, y = EG_ROW / 2;
  const label = (p, text, cls) => p > 72 ? `<text class="${cls}" x="${p}%" dx="-10" y="${y + 4}" text-anchor="end">${esc(text)}</text>` : `<text class="${cls}" x="${p}%" dx="10" y="${y + 4}">${esc(text)}</text>`;
  if (!r.n) {
    if (a && g.baseline_score != null) parts.push(label(a.x(g.baseline_score), `${egScore(g.baseline_score)} baseline`, "eg-score eg-dim"));
  } else if (e.kind === "study") {
    const c = e.conclusion, icon = {supported: "✓", refuted: "✗", inconclusive: "?"}[c] || "";
    // A study's comparison belongs in its details, off the candidate score axis.
    const x = a && g.baseline_score != null ? `${a.x(g.baseline_score)}%" dx="8` : "4";
    parts.push(`<text class="eg-concl eg-c-${c || "none"}" x="${x}" y="${y + 4}">${icon ? `<tspan class="eg-ci">${icon}</tspan> ` : ""}${esc(c ? T.conclusion[c] : "no conclusion")}${EG_UNREVIEWED[e.status] ? ` · ${EG_UNREVIEWED[e.status]}` : ""}</text>`);
  } else if (a && e.score != null) {
    const p = a.x(e.score);
    parts.push(`<svg x="${p}%" y="${y}" overflow="visible">${egDot(e)}</svg>`, label(p, (e.status === "not_accepted" ? "✗ " : "") + egScore(e.score), "eg-score"));
  } else parts.push(`<text class="eg-score eg-dim" x="4" y="${y + 4}">no score</text>`);
  return unsafe(`<svg class="eg-axis" width="100%" height="${EG_ROW}" aria-hidden="true">${parts.join("")}</svg>`);
}

// Chip text: "after" names its source as a study or a result; other types have a fixed lead-in.
function egChipText(type, from, m) {
  const [lead] = T.relation[type] || [type];
  if (type !== "finding") return `${lead} ${from.join(", ")}`;
  return `${lead} ${m.by.get(from[0]).kind === "study" ? "study" : "result"} ${from.join(", ")}`;
}
function egChips(n, m) {
  const groups = new Map();
  for (const p of m.pairs) if (p.to === n) {
    const key = p.type === "finding" ? `finding:${m.by.get(p.from).kind === "study"}` : p.type;
    (groups.get(key) || groups.set(key, {type: p.type, from: []}).get(key)).from.push(p.from);
  }
  return [...groups.values()].map(({type, from}) => html`<span class="eg-chip" title="${T.relation[type]?.[1] || type}">${egChipText(type, from.sort((a, b) => a - b), m)}</span>`);
}

function egSummary(g) {
  const ex = g.experiments, studies = ex.filter(e => e.kind === "study").length, at = n => ex.find(e => e.number === n);
  const bits = [`${plural(ex.length, "experiment")}: ${plural(ex.length - studies, "candidate")}, ${studies} ${studies === 1 ? "study" : "studies"}`];
  if (g.baseline_score != null) bits.push(`baseline ${egScore(g.baseline_score)}`);
  const sel = at(g.selected), best = at(g.best);
  if (sel) bits.push(`selected ${sel.number}${sel.score != null ? ` at ${egScore(sel.score)}` : ""}`);
  if (best && best !== sel) bits.push(`best score ${best.number} at ${egScore(best.score)}`);
  const direct = ex.filter(e => !e.parent).length;
  bits.push(`${direct} start${direct === 1 ? "s" : ""} from the baseline`);
  return bits.join(" · ");
}

const EG_KEY = {finding: "after study / result N", study_to_candidate: "full run of study N", transfer: "method from N", starts_from: "code from N", member: "blends N", recipe: "same recipe as N"};
function egLegend(g, m, times) {
  const rank = t => { const i = Object.keys(EG_KEY).indexOf(t); return i < 0 ? 99 : i; };
  const types = [...new Set(g.relations.map(r => r.type))].sort((a, b) => rank(a) - rank(b));
  const ico = inner => unsafe(`<svg width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true">${inner}</svg>`);
  return html`<div class="eg-legend">
    <span>${ico('<rect class="eg-mk" x="-4" y="-4" width="8" height="8"/>')}candidate</span>
    <span>${ico('<path class="eg-mk" d="M0 -5L5 0L0 5L-5 0Z"/>')}study</span>
    ${g.selected ? html`<span><svg width="18" height="12" aria-hidden="true"><path class="eg-ln eg-heavy" d="M1 6H17"/></svg>parent chain of the selected experiment</span>` : ""}
    <span class="eg-sep">score vs its own control:</span>
    <span>${ico(egDot({control: "better", status: "accepted"}))}better</span>
    <span>${ico(egDot({control: "indistinguishable", status: "accepted"}))}no clear difference</span>
    <span>${ico(egDot({control: "worse", status: "accepted"}))}worse</span>
    <span>${ico(egDot({control: "better"}))}hollow: not reviewed</span>
    ${g.experiments.some(e => e.status === "not_accepted" && e.kind !== "study") ? html`<span>✗ score not accepted by review</span>` : ""}
    <span><svg width="10" height="12" aria-hidden="true"><path class="eg-base" d="M5 0V12"/></svg>baseline · higher is better</span>
    ${times ? html`<span class="eg-sep"><svg width="22" height="8" aria-hidden="true"><rect class="eg-bar" x="0" y="1" width="14" height="6" rx="3"/><rect class="eg-rev" x="17" y="1.5" width="5" height="5" rx="1"/></svg>time (h:mm since the run started): dispatch to end, then a later review; click a row to mark its dispatch time and fade what was not finished by then</span>` : ""}
  </div>${m.families.length ? html`<div class="eg-legend eg-rel-key"><span>Families:</span>${m.families.map((f, i) => html`<span><i class="eg-sw" style="background:var(${i < 8 ? `--cat-${i + 1}` : "--ink-3"})"></i>${f}</span>`)}</div>` : ""}${types.length ? html`<div class="eg-legend eg-rel-key"><span class="eg-sep0">Chips: links written at closeout from the planner's records (the tree is the parent recorded by the run).</span>
    ${types.map(t => html`<span><span class="eg-chip">${EG_KEY[t] || `${t} N`}</span>${T.relation[t]?.[1] || ""}</span>`)}</div>` : ""}`;
}

const egClock = s => `${Math.floor(s / 3600)}:${String(Math.floor(s % 3600 / 60)).padStart(2, "0")}`;
// Times relative to the run start; ticks at round steps, at most about four labels.
function egTime(times) {
  if (!times) return null;
  const span = Math.max(60, times.end - times.start), at = t => (t - times.start) / span * 100;
  const step = [5, 10, 15, 20, 30, 60, 120, 180, 240, 360, 720, 1440, 2880].map(x => x * 60).find(x => span / x <= 4) || span;
  const ticks = [];
  for (let t = 0; t <= span; t += step) ticks.push(t);
  return {span, at, ticks, rel: t => t - times.start, of: n => times.experiments[n]};
}
function egTimeCell(n, a) {
  const parts = a.ticks.map(t => `<line class="eg-grid" x1="${t / a.span * 100}%" x2="${t / a.span * 100}%" y1="0" y2="${EG_ROW}"/>`);
  const x = n ? a.of(n) : null;
  if (x) {
    const p0 = a.at(x.start), p1 = x.end == null ? 100 : a.at(x.end);
    parts.push(`<rect class="eg-bar${x.end == null ? " eg-live" : ""}" x="${p0}%" y="${EG_ROW / 2 - 3}" width="${Math.max(.6, p1 - p0)}%" height="6" rx="3"/>`);
    for (const [r0, r1] of x.reviews) parts.push(`<rect class="eg-rev" x="${a.at(r0)}%" y="${EG_ROW / 2 - 2.5}" width="${Math.max(.8, a.at(r1) - a.at(r0))}%" height="5" rx="1"/>`);
  }
  return unsafe(`<svg width="100%" height="${EG_ROW}" aria-hidden="true">${parts.join("")}</svg>`);
}

function egDetail(e, m, g, a, down, treeW) {
  const kids = m.kids.get(e.number), go = n => html`<button class="eg-link" data-gsel="${n}">${n}</button>`;
  const rel = m.pairs.filter(p => p.from === e.number || p.to === e.number), x = a?.of(e.number);
  // The tree lines that pass the selected row continue beside the panel.
  const lines = down.map(([x, h]) => `<line class="eg-ln${h ? " eg-heavy" : ""}" x1="${x}" x2="${x}" y1="0" y2="100%"/>`).join("");
  return html`<div class="eg-detail" data-key="d${e.number}"><svg class="eg-cont" width="${treeW}" height="100%" aria-hidden="true">${unsafe(lines)}</svg><div class="eg-box">
    <dl class="kv">
      <dt>Experiment</dt><dd>${e.number} · ${T.kind[e.kind]}${e.family ? ` · ${e.family}` : ""}${e.status ? ` · ${T.review_status[e.status]}` : ""}</dd>
      <dt>Parent</dt><dd>${e.parent ? go(e.parent) : "baseline"}${kids.length ? html` · children ${kids.map((k, i) => html`${i ? ", " : ""}${go(k)}`)}` : ""}</dd>
      ${x ? html`<dt>Time</dt><dd>dispatched ${egClock(a.rel(x.start))}, ${x.end == null ? "still running" : `ended ${egClock(a.rel(x.end))}`}${x.reviews.map(r => `, reviewed ${egClock(a.rel(r[0]))}`).join("")} (h:mm since the run started)</dd>` : ""}
      ${e.kind === "study" ? html`<dt>Conclusion</dt><dd>${e.conclusion ? T.conclusion[e.conclusion] : "—"}</dd>` : ""}
      ${e.kind !== "study" || e.score != null || e.control || e.control_gain != null
        ? html`<dt>${e.kind === "study" ? "Study evaluation" : "Score"}</dt><dd>${egScore(e.score)}${e.control ? ` · ${EG_VS[e.control]}` : ""}${e.control_gain != null ? ` (${egSigned(e.control_gain)} percentage points)` : ""}</dd>` : ""}
      ${e.method ? html`<dt>Method</dt><dd>${e.method}</dd>` : ""}
      ${e.versus ? html`<dt>Compared with</dt><dd>${e.versus}</dd>` : ""}
      ${rel.length ? html`<dt>Relations</dt><dd>${rel.map(p => html`<div>${go(p.from)} → ${go(p.to)} · ${T.relation[p.type]?.[1] || p.type}${p.note ? html` <span class="dim">— ${p.note}</span>` : ""}</div>`)}</dd>` : ""}
    </dl>
    ${SNAP ? "" : html`<div class="chips" style="margin-bottom:0"><button class="btn" data-exp="${e.number}">Experiment details</button></div>`}
  </div></div>`;
}

// A malformed file arrives as {error}, which the tab shows like any load failure.
function GraphView(d, st) {
  if (!d.graph) return html`<div class="empty">${d.ended ? "No relationship graph has been written for this run." : "Run in progress: the relationship graph is written when the run is audited."}</div>`;
  const g = d.graph, m = egModel(g), sel = m.by.has(st.sel) ? st.sel : null, pinned = sel ? m.related.get(sel) : new Set();
  const tm = egTime(d.times), cut = sel && tm?.of(sel) ? tm.of(sel).start : null, treeW = Math.max(egCx(m.depth) + 40, 76), a = m.axis;
  const head = html`<div class="eg-head"><div>Experiment</div><div class="eg-fam-h">${m.families.length ? "Family" : ""}</div><div>Method <span class="dim">· compared with</span></div>
    ${tm ? html`<div class="eg-ticks">${tm.ticks.map(t => html`<span style="left:${t / tm.span * 100}%">${egClock(t)}</span>`)}</div>` : ""}
    <div class="eg-ticks">${a ? a.ticks.map(t => html`<span style="left:${a.x(t)}%">${a.label(t)}</span>`) : ""}</div></div>`;
  const rows = m.rows.map(r => {
    const e = r.e, n = r.n, fam = e?.family ? m.families.indexOf(e.family) : -1, x = n && tm ? tm.of(n) : null;
    const tree = egTree(r, m, treeW), later = n && cut != null && !pinned.has(n) && x && (x.end == null || x.end > cut);
    const cls = ["eg-row", m.chain.has(n) ? "chain" : "", pinned.has(n) ? "pin" : "", n === sel ? "open" : "", later ? "later" : ""].join(" ");
    const badges = [n && n === g.selected ? html`<span class="badge sm t-run">Selected</span>` : "", n && n === g.best ? html`<span class="badge sm t-ok">Best score</span>` : ""];
    const attrs = n ? `data-gsel="${n}" tabindex="0" data-rel="${[...m.related.get(n)].join(" ")}"${x ? ` data-t0="${tm.rel(x.start)}" data-t1="${x.end == null ? "" : tm.rel(x.end)}"` : ""}` : "";
    const row = html`<div class="${cls}" data-key="r${n}" ${unsafe(attrs)}>
      <div class="eg-c-tree">${tree.svg}</div>
      <div class="eg-c-fam" title="${e?.family || ""}">${fam >= 0 ? html`<i class="eg-sw" style="background:var(${fam < 8 ? `--cat-${fam + 1}` : "--ink-3"})"></i><span class="eg-fam-name">${e.family}</span>` : ""}</div>
      <div class="eg-c-main">${n ? html`${badges}<span class="eg-method">${e.method || ""}</span>${egChips(n, m)}${e.versus ? html`<span class="eg-vs">${e.versus}</span>` : ""}` : html`<span class="dim">${plural(m.kids.get(0).length, "experiment")} start here</span>`}</div>
      ${tm ? html`<div class="eg-c-time">${egTimeCell(n, tm)}</div>` : ""}
      <div class="eg-c-axis">${egAxisCell(r, m, g)}</div>
    </div>`;
    return n === sel ? html`${row}${egDetail(e, m, g, tm, tree.down, treeW)}` : row;
  });
  return html`<p class="eg-sum">${egSummary(g)}</p>
    ${d.warnings.length ? html`<p class="viewnote">File warnings: ${d.warnings.join("; ")}</p>` : ""}
    <div class="eg-tree ${tm ? "timed" : ""}" style="--eg-tree:${treeW}px" ${tm ? unsafe(`data-tspan="${tm.span}"`) : ""}>${head}${rows}<div class="eg-cursor off"></div></div>
    ${egLegend(g, m, tm)}
    ${g.note ? html`<p class="foot">Note: ${g.note}</p>` : ""}`;
}

// The comparison text fills what the method and chips leave; a sliver would show only "…", so it is hidden.
function egFit() {
  const list = root.querySelectorAll(".eg-tree .eg-vs");
  for (const el of list) el.classList.remove("eg-gone");
  const narrow = [...list].filter(el => el.clientWidth < 64);
  for (const el of narrow) el.classList.add("eg-gone");
  egShow(egHover);
}

// Hover is light: the row's own background (CSS) and, after a short pause so a sweep across the table
// changes nothing else, its dispatch line and its related rows. A pinned row (click, Enter or Space;
// Esc, a second click or a click outside unpins) keeps the line, and the dimming is drawn with the page.
const EG_DELAY = 100;
let egHover = null, egTimer = 0;
function egShow(row) {
  const box = root.querySelector(".eg-tree");
  if (!box) return;
  const pinned = A.gr.sel != null ? box.querySelector(`.eg-row[data-gsel="${A.gr.sel}"]`) : null;
  const active = pinned || (row?.isConnected ? row : null);
  const want = new Set(!pinned && active ? active.dataset.rel.split(" ") : []);
  for (const r of box.querySelectorAll(".eg-row[data-gsel]")) r.classList.toggle("hl", r !== active && want.has(r.dataset.gsel));
  const cursor = box.querySelector(".eg-cursor"), cell = active?.querySelector(".eg-c-time"), t = active?.dataset.t0;
  if (!cursor) return;
  const on = t != null && !!cell;
  cursor.classList.toggle("off", !on);
  if (on) cursor.style.left = `${cell.offsetLeft + Number(t) / Number(box.dataset.tspan) * cell.clientWidth}px`;
}
function egHoverTo(row) {
  if (row === egHover) return;
  egHover = row;
  clearTimeout(egTimer);
  if (A.gr.sel == null) egTimer = setTimeout(() => egShow(egHover), EG_DELAY);
}
document.addEventListener("mouseover", e => { if (e.target.closest?.(".eg-tree")) egHoverTo(e.target.closest(".eg-row[data-gsel]")); });
document.addEventListener("mouseleave", e => { if (e.target.classList?.contains("eg-tree")) egHoverTo(null); }, true);
document.addEventListener("focusin", e => { const row = e.target.closest?.(".eg-tree .eg-row[data-gsel]"); if (row) egHoverTo(row); });
document.addEventListener("keydown", e => {
  if ((e.key === "Enter" || e.key === " ") && e.target.matches?.(".eg-row[data-gsel]")) { e.preventDefault(); e.target.click(); }
  else if (e.key === "Escape" && !A.route.exp && A.route.tab === "graph" && A.gr.sel != null) { A.gr.sel = null; draw(); }
});
