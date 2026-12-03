// Graph view: the experiment relationship graph written at closeout. Text from the file is shown as written.
const egKind = e => T.kind[e.kind] || e.kind;
const egOutcome = e => e.kind === "study" ? (e.conclusion ? T.conclusion[e.conclusion] : "—")
  : [e.score == null ? "no score" : egScore(e.score), e.control ? `${T.control[e.control]}${e.control_gain == null ? "" : " " + egSigned(e.control_gain)}` : ""].filter(Boolean).join(" · ");
const egMark = name => unsafe(`<svg width="10" height="10" viewBox="0 0 10 10" class="eg-ico" aria-hidden="true">${egIcon(name, 0, 0.5)}</svg>`);

function egLead(g) {
  const ex = g.experiments, studies = ex.filter(e => e.kind === "study").length, at = n => ex.find(e => e.number === n);
  const bits = [`${plural(ex.length, "experiment")}: ${plural(ex.length - studies, "candidate")} and ${studies} ${studies === 1 ? "study" : "studies"}.`];
  if (g.baseline_score != null) bits.push(`Baseline ${egScore(g.baseline_score)}.`);
  const sel = at(g.selected), best = at(g.best);
  if (sel) bits.push(`Selected experiment ${sel.number}${sel.score != null ? ` at ${egScore(sel.score)}` : ""}.`);
  if (best && best !== sel) bits.push(`Best score: experiment ${best.number} at ${egScore(best.score)}.`);
  const direct = ex.filter(e => !e.parent).length;
  bits.push(`${plural(direct, "experiment")} start${direct === 1 ? "s" : ""} directly from the baseline.`);
  return bits.join(" ");
}

function egLegend(g) {
  const line = (cls, dash) => html`<svg width="26" height="8" aria-hidden="true"><path class="${cls}" d="M1 4 H25"${dash ? unsafe(` stroke-dasharray="${dash}"`) : ""}/></svg>`;
  const types = [...new Set(g.relations.map(r => r.type))];
  return html`<div class="eg-legend">
    <span><svg width="12" height="12" aria-hidden="true"><rect class="eg-lg-cand" x="1" y="1" width="10" height="10" rx="1"/></svg>Candidate (scored by the evaluator)</span>
    <span><svg width="12" height="12" aria-hidden="true"><circle class="eg-lg-study" cx="6" cy="6" r="5"/></svg>Study (answers a question, no score)</span>
    <span>${line("eg-lg-formal")}Parent</span>
    ${g.selected ? html`<span>${line("eg-lg-chain")}Parent chain of the selected experiment</span>` : ""}
    ${types.map(t => html`<span>${line(`eg-lg-rel ${EG_REL.includes(t) ? `eg-r-${t}` : "eg-r-other"}`, EG_DASH[t] || "4 3")}${T.relation[t] || t}</span>`)}
    <span>${egMark("better")} ${egMark("indistinguishable")} ${egMark("worse")} vs its own control (gain in percentage points)</span>
    <span>${egMark("supported")} ${egMark("refuted")} ${egMark("inconclusive")} study conclusion</span>
    <span class="dim">↳ what it was compared with or started from</span>
  </div>`;
}

function egPanel(g, n) {
  const e = g.experiments.find(x => x.number === n);
  if (!e) return html`<p class="dim">Click an experiment to see its full text and relations; click it again to clear.</p>`;
  const kids = g.experiments.filter(x => x.parent === n).map(x => x.number);
  const rel = g.relations.flatMap(r => r.to.map(to => ({...r, to}))).filter(r => r.from === n || r.to === n);
  const go = m => html`<button class="eg-link" data-gsel="${m}">${m}</button>`;
  return html`<div class="sheet-h"><h2>Experiment ${e.number}</h2>${e.number === g.selected ? html`<span class="badge sm t-run">Selected</span>` : ""}${e.number === g.best ? html`<span class="badge sm t-ok">Best score</span>` : ""}</div>
    <dl class="kv">
      <dt>Kind</dt><dd>${egKind(e)}</dd>
      ${e.family ? html`<dt>Family</dt><dd>${e.family}</dd>` : ""}
      <dt>Parent</dt><dd>${e.parent ? go(e.parent) : "baseline"}</dd>
      ${e.status ? html`<dt>Status</dt><dd>${T.review_status[e.status]}</dd>` : ""}
      ${e.kind === "study" ? html`<dt>Conclusion</dt><dd>${e.conclusion ? html`${egMark(e.conclusion)} ${T.conclusion[e.conclusion]}` : "—"}</dd>`
        : html`<dt>Score</dt><dd>${egScore(e.score)}</dd><dt>vs control</dt><dd>${e.control ? html`${egMark(e.control)} ${T.control[e.control]}${e.control_gain == null ? "" : ` ${egSigned(e.control_gain)}`}` : "—"}</dd>`}
      ${kids.length ? html`<dt>Children</dt><dd>${kids.map((m, i) => html`${i ? ", " : ""}${go(m)}`)}</dd>` : ""}
    </dl>
    ${e.method ? html`<h3>Method</h3><div class="prose">${e.method}</div>` : ""}
    ${e.versus ? html`<h3>Compared with / started from</h3><div class="prose">${e.versus}</div>` : ""}
    ${rel.length ? html`<h3>Other relations</h3><ul class="eg-rels">${rel.map(r => html`<li>${go(r.from)} → ${go(r.to)} · ${T.relation[r.type] || r.type}${r.note ? html`<div class="dim">${r.note}</div>` : ""}</li>`)}</ul>` : ""}
    ${SNAP ? "" : html`<div class="chips"><button class="btn" data-exp="${e.number}">Experiment details</button></div>`}`;
}

function egTable(g) {
  const fam = g.experiments.some(e => e.family);
  const rel = n => g.relations.flatMap(r => r.to.map(to => ({...r, to}))).filter(r => r.to === n).map(r => `${r.from} (${T.relation[r.type] || r.type})`).join(", ");
  return html`<div class="tablewrap"><table class="eg-table"><thead><tr><th>Exp.</th><th>Kind</th><th class="r">Parent</th>${fam ? html`<th>Family</th>` : ""}<th>Method</th><th>Compared with / started from</th><th>Outcome</th><th>Status</th><th>Other relations in</th></tr></thead>
    <tbody>${g.experiments.map(e => html`<tr class="link ${e.number === g.selected ? "sel" : ""}" data-key="g${e.number}" data-gsel="${e.number}"><td class="num">${e.number}</td><td>${egKind(e)}</td><td class="r num">${e.parent || "baseline"}</td>${fam ? html`<td>${e.family || "—"}</td>` : ""}<td class="eg-text">${e.method || "—"}</td><td class="eg-text dim">${e.versus || "—"}</td><td class="nowrap">${e.kind === "study" ? (e.conclusion ? egMark(e.conclusion) : "") : e.control ? egMark(e.control) : ""} ${egOutcome(e)}</td><td class="dim">${e.status ? T.review_status[e.status] : "—"}</td><td class="dim">${rel(e.number) || "—"}</td></tr>`)}</tbody></table></div>`;
}

// A malformed file arrives as {error}, which the tab shows like any load failure.
function GraphView(d, st) {
  if (!d.graph) return html`<div class="empty">${d.ended ? "No relationship graph has been written for this run." : "Run in progress: the relationship graph is written when the run is audited."}</div>`;
  const g = d.graph;
  return html`<p class="eg-lead">${egLead(g)}</p>
    ${g.note ? html`<p class="viewnote">Closeout note: ${g.note}</p>` : ""}
    ${d.warnings.length ? html`<p class="viewnote">File warnings: ${d.warnings.join("; ")}</p>` : ""}
    ${egLegend(g)}
    <div class="eg-grid">
      <div class="eg-scroll" id="egScroll" data-keep></div>
      <aside class="eg-side">${egPanel(g, st.sel)}</aside>
    </div>
    <p class="foot">Columns are method families in order of first use; rows follow experiment numbers, so reading down follows the run. Solid lines join a parent to its children; dashed lines are the other relations recorded at closeout.</p>
    <h2>All experiments</h2>${egTable(g)}`;
}

// The graph is laid out once per loaded file; selection only changes classes.
let egDrawn = null;
function egMeasure() {
  const ctx = document.createElement("canvas").getContext("2d"), family = getComputedStyle(document.body).fontFamily, cache = new Map();
  return (text, size, weight = 400) => {
    const key = `${size}|${weight}|${text}`;
    let w = cache.get(key);
    if (w == null) { ctx.font = `${weight} ${size}px ${family}`; w = ctx.measureText(text).width; cache.set(key, w); }
    return w;
  };
}
function drawGraph(d, sel) {
  const box = root.querySelector("#egScroll");
  if (!box || !d?.graph) return;
  if (egDrawn !== d || !box.firstChild) {
    egDrawn = d;
    const L = lineageLayout(d.graph, egMeasure());
    box.innerHTML = `<div class="eg-lanes" style="width:${L.width}px">${L.lanes.map((name, i) => `<span style="left:${L.cardX[i]}px;width:${EG.W}px">${esc(name || (L.lanes.length > 1 ? "(no family)" : ""))}</span>`).join("")}</div>${lineageMarkup(L, d.graph)}`;
    box.layout = L;
  }
  const svg = box.querySelector("svg"), on = new Set(sel != null ? [sel] : []);
  if (sel != null) for (const el of svg.querySelectorAll(".eg-edge")) {
    const [a, b] = el.dataset.ends.split(" ").map(Number);
    const hit = a === sel || b === sel;
    el.classList.toggle("on", hit);
    if (hit) { on.add(a); on.add(b); }
  }
  svg.classList.toggle("focus", sel != null);
  for (const el of svg.querySelectorAll(".eg-card")) el.classList.toggle("on", on.has(Number(el.dataset.gsel)));
}
function scrollGraphTo(n) {
  const box = root.querySelector("#egScroll"), c = box?.layout?.cards.find(x => x.e.number === n);
  if (!c) return;
  box.scrollTo({left: Math.max(0, c.x - 60), top: Math.max(0, c.y - 80), behavior: "smooth"});
  if (box.getBoundingClientRect().top < 0 || box.getBoundingClientRect().top > innerHeight / 2) box.scrollIntoView({block: "start", behavior: "smooth"});
}
