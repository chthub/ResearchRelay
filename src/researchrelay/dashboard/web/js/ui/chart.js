// Overview combined chart: scores above, timeline below, sharing ganttScale's time axis.
// A point's x is when its score appeared (scoring finished); the step line is the best score up to then.
function ComboChart(s, t) {
  if (!t) return html`<div class="empty">Loading…</div>`;
  if (t.error) return Empty("Could not load", t.error);
  const g = ganttScale(t);
  if (!g) return Empty("Not started yet", "Once the first role starts working, scores and experiments are drawn here over time.");
  const {rows, axis, legend, notes} = ganttParts(t, g);
  return html`<div class="combo"><div class="sec-h"><h2>Scores and timeline</h2><span class="aside">shared time axis; higher scores are better</span></div>
    <div class="lgd"><span><i class="ln"></i>Best so far</span><span><i class="pt"></i>One experiment</span><span><i class="ds"></i>Baseline</span>${legend}${notes}</div>
    <div class="gantt compact" id="comboBody"><div class="g-score" id="scorePanel" data-keep></div><div class="g-rows">${rows}</div>${axis}<div class="g-cross" data-keep hidden></div></div></div>`;
}
function renderScorePanel(el, s, t) {
  const g = ganttScale(t), body = el.parentElement, track = body.querySelector(".g-track");
  if (!g || !track) return;
  const base = s.result.baseline, top = s.result.best;
  const goal = s.result.target?.score, target = Number.isFinite(goal) ? goal : null;
  const scores = Object.fromEntries(s.experiments.map(e => [e.n, e]));
  const pts = t.experiments.filter(e => e.score != null && e.score_at).map(e => ({...e, selected: scores[e.n]?.selected})).sort((a, b) => a.score_at - b.score_at);
  const L = track.getBoundingClientRect().left - body.getBoundingClientRect().left, TW = track.clientWidth, W = L + TW;
  const H = W < 500 ? 160 : 190, TOP = 18, B = 8;
  const axis = body.querySelector(".g-axis-row");
  if (axis) axis.style.gridTemplateColumns = `${L}px ${TW}px`;
  const X = v => L + g.frac(v) * TW;
  const ys = pts.map(e => e.score).concat(base ?? []);
  if (!ys.length) { el.style.height = "64px"; el.innerHTML = `<div class="dim" style="padding:20px 0 0 ${L}px">No scores yet. Scores appear here once the first experiment is evaluated.</div>`; return; }
  el.style.height = H + "px";
  let lo = Math.min(...ys), hi = Math.max(...ys);
  const near = target != null && target - hi <= (hi - lo) * .6;
  if (near) hi = Math.max(hi, target);
  const pad = (hi - lo) * .12 || .5;
  const Y = v => TOP + (hi + pad - v) / (hi - lo + 2 * pad) * (H - TOP - B);
  const step = (hi - lo + 2 * pad) / 4, unit = [.1, .2, .5, 1, 2, 5, 10, 20].find(u => u >= step) || 50;
  const ticks = []; for (let v = Math.ceil((lo - pad) / unit) * unit; v <= hi + pad; v += unit) ticks.push(v);
  const right = L + TW;
  const end = X(t.ended ? g.hi : g.now);
  let best = -Infinity, path = "";
  pts.forEach((e, i) => { best = Math.max(best, e.score); path += i ? `H${X(e.score_at).toFixed(1)}V${Y(best).toFixed(1)}` : `M${X(e.score_at).toFixed(1)} ${Y(best).toFixed(1)}`; });
  if (pts.length) path += `H${end.toFixed(1)}`;
  const gaps = g.scale.gaps.map(p => `<rect x="${X(p.start)}" y="0" width="${Math.max(2, X(p.end) - X(p.start))}" height="${H}" fill="var(--sunken)"/>`).join("");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Score over time: ${top ? `best ${fmtScore(top.score)}` : "no scores yet"}${base == null ? "" : `, baseline ${fmtScore(base)}`}">
    ${gaps}
    ${[.25, .5, .75].map(f => `<line x1="${L + f * GANTT_WIDTH * TW}" x2="${L + f * GANTT_WIDTH * TW}" y1="0" y2="${H}" stroke="var(--line)"/>`).join("")}
    ${ticks.map(v => `<line x1="${L}" x2="${right}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(unit < 1 ? 1 : 0)}</text>`).join("")}
    ${base == null ? "" : `<line x1="${L}" x2="${right}" y1="${Y(base)}" y2="${Y(base)}" stroke="var(--ink-3)" stroke-width="1.5" stroke-dasharray="5 4"/><text x="${right}" y="${Y(base) + 15}" text-anchor="end">baseline ${fmtScore(base)}</text>`}
    ${near ? `<line x1="${L}" x2="${right}" y1="${Y(target)}" y2="${Y(target)}" stroke="var(--ok)" stroke-width="1.5" stroke-dasharray="2 4"/><text x="${right}" y="${Y(target) - 5}" text-anchor="end">target ${target}</text>` : target != null ? `<text x="${right}" y="12" text-anchor="end">target ${target} ↑</text>` : ""}
    ${t.ended ? "" : `<line x1="${X(g.now)}" x2="${X(g.now)}" y1="0" y2="${H}" stroke="var(--run)" stroke-width="2"/>`}
    ${pts.length ? `<path d="${path}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round"/>` : ""}
    ${pts.map(e => `<circle data-exp="${e.n}" cx="${X(e.score_at)}" cy="${Y(e.score)}" r="${e.selected ? 5 : 3.5}" fill="${e.selected ? "var(--accent)" : "var(--ink-3)"}" stroke="var(--paper)" stroke-width="2" style="cursor:pointer"/>`).join("")}
    ${top && pts.length ? `<text class="strong" x="${right}" y="${Y(top.score) - 6}" text-anchor="end">best ${fmtScore(top.score)}</text>` : ""}
  </svg>`;
  const tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true; el.append(tip);
  const cross = body.querySelector(".g-cross");
  let lit = null;
  const clear = () => { tip.hidden = true; if (cross) cross.hidden = true; lit?.classList.remove("hl"); lit = null; };
  body.onmousemove = ev => {
    if (!pts.length) return;
    const px = ev.clientX - body.getBoundingClientRect().left + body.scrollLeft;
    const e = pts.reduce((a, b) => Math.abs(X(a.score_at) - px) < Math.abs(X(b.score_at) - px) ? a : b);
    if (Math.abs(X(e.score_at) - px) > 16) { clear(); return; }
    tip.hidden = false; tip.style.left = X(e.score_at) + "px"; tip.style.top = Y(e.score) + "px";
    tip.textContent = `${expLabel(e.n, e.kind)} · ${fmtScore(e.score)} · ${fmtGain(e.gain)} vs baseline · ${fmtClock(e.score_at)}`;
    if (cross) { cross.hidden = false; cross.style.left = X(e.score_at) + "px"; }
    lit?.classList.remove("hl"); lit = body.querySelector(`[data-row="e${e.n}"]`); lit?.classList.add("hl");
  };
  body.onmouseleave = clear;
}
