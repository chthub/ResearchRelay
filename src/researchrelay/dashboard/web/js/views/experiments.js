const EXP_FILTERS = [["all", "All", () => true], ["active", "In progress", e => e.state === "active" || e.state === "waiting"], ["up", "Above baseline", e => e.gain >= .005], ["down", "Below baseline", e => e.gain <= -.005], ["unfinished", "Unfinished", e => e.state === "unfinished"]];
function ExperimentsView(s, filter) {
  const rule = EXP_FILTERS.find(f => f[0] === filter) || EXP_FILTERS[0];
  const notes = s.profile.notes.filter(n => n.where === "experiments");
  return html`<div class="chips">${EXP_FILTERS.map(([id, name, test]) => html`<button class="btn ${id === rule[0] ? "on" : ""}" data-filter="${id}">${name} ${s.experiments.filter(test).length}</button>`)}</div>
    ${notes.map(n => html`<p class="viewnote">${n.text}</p>`)}
    ${s.experiments.length ? ExperimentTable(s, sortExperiments(s.experiments.filter(rule[2])), {full: true}) : Empty("No experiments yet", "Each experiment is listed here once the planner submits it.")}`;
}
function ExperimentDrawer(d, row) {
  const ev = d.evaluation || {}, rv = d.review || {};
  return html`<div class="scrim" data-close></div><aside class="sheet" aria-label="Experiment details">
    <div class="sheet-h"><h2>Experiment ${d.n}</h2>${row?.selected ? html`<span class="badge sm t-run">Selected</span>` : ""}<button class="btn" data-close>Close</button></div>
    <dl class="kv">
      <dt>Score</dt><dd>${fmtScore(row?.score)}</dd>
      <dt>vs baseline</dt><dd><span class="${gainTone(row?.gain)}">${fmtGain(row?.gain)}</span></dd>
      <dt>Stage</dt><dd>${row ? stageLabel(row) : "—"}</dd>
      <dt>Review</dt><dd>${T.verdict[rv.verdict] || rv.verdict || "not recorded yet"}</dd>
      <dt>Repairs</dt><dd>${d.repairs}${d.retries_exhausted ? " (limit reached)" : ""}</dd>
      <dt>Duration</dt><dd>${fmtDur(row?.duration_s)}</dd>
    </dl>
    <h3>Method</h3><div class="prose">${d.question || "(no description)"}</div>
    ${d.issue ? html`<h3>Open issue</h3><div class="prose">${d.issue}</div>` : ""}
    ${rv.feedback ? html`<h3>Review feedback</h3><div class="prose">${rv.feedback}</div>` : ""}
    ${ev.feedback ? html`<h3>Evaluation notes</h3><div class="prose">${ev.feedback}</div>` : ""}
    ${d.members.length ? html`<h3>Sessions</h3><div class="chips" style="margin-top:0">${d.members.map(m => html`<button class="btn" data-inst="${m.id}">${T.roles[m.role] || m.role} · ${m.calls} replies</button>`)}</div>` : ""}
    ${d.execution ? html`<p class="viewnote">Legacy scheduler record: ${d.execution}</p>` : ""}
    <h3>Raw evaluation fields</h3><details><summary>Show</summary><pre class="code">${JSON.stringify({evaluation: ev, metrics: d.metrics}, null, 2)}</pre></details>
  </aside>`;
}
