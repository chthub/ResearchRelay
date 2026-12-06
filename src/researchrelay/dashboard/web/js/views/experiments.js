const EXP_FILTERS = [["all", "All", () => true], ["active", "In progress", e => e.state === "active" || e.state === "waiting"], ["up", "Above baseline", e => e.baseline_relation === 1], ["down", "Below baseline", e => e.baseline_relation === -1], ["unfinished", "Unfinished", e => e.state === "unfinished"]];
function ExperimentsView(s, filter) {
  const rule = EXP_FILTERS.find(f => f[0] === filter) || EXP_FILTERS[0];
  const notes = s.profile.notes.filter(n => n.where === "experiments");
  return html`<div class="chips">${EXP_FILTERS.map(([id, name, test]) => html`<button class="btn ${id === rule[0] ? "on" : ""}" data-filter="${id}">${name} ${s.experiments.filter(test).length}</button>`)}</div>
    ${notes.map(n => html`<p class="viewnote">${n.text}</p>`)}
    ${s.experiments.length ? ExperimentTable(s, sortExperiments(s.experiments.filter(rule[2])), {full: true}) : Empty("No experiments yet", "Each experiment is listed here once the planner submits it.")}`;
}
function GpuJobTable(jobs) {
  const ask = j => [j.gpus != null ? plural(j.gpus, "GPU") : "", j.minutes != null ? `${j.minutes} min` : ""].filter(Boolean).join(" · ") || "—";
  return html`<div class="tablewrap" style="margin-top:0"><table><thead><tr><th>Job</th><th>Submitted</th><th>State</th><th class="r">Queued</th><th class="r">Ran</th><th>Requested</th><th class="r">Exit code</th></tr></thead>
    <tbody>${jobs.map(j => { const [label, tone] = T.gpu_state[j.state] || [j.state, "idle"]; return html`<tr data-key="${j.id}"><td class="mono" title="${j.id}">${j.id.slice(0, 8)}</td><td class="nowrap num">${fmtClock(j.submitted)}</td><td><span class="badge sm t-${tone}" title="${j.message || ""}">${label}</span></td><td class="r" title="${j.partial_until !== undefined ? "Partial duration" : ""}">${fmtSpan(j.queued_s)}</td><td class="r" title="${j.partial_until !== undefined ? "Partial duration" : ""}">${fmtSpan(j.run_s)}</td><td class="nowrap">${ask(j)}</td><td class="r">${j.exit_code ?? "—"}</td></tr>`; })}</tbody></table></div>`;
}
function ExperimentDrawer(d, row) {
  const ev = d.evaluation || {}, rv = d.review || {}, study = d.kind === "study";
  const metrics = Object.entries(d.reported_metrics || {}), evaluated = typeof ev.valid === "boolean";
  const displayEvaluation = study ? {valid: ev.valid, score: ev.score} : ev;
  return html`<div class="scrim" data-close></div><aside class="sheet" aria-label="Experiment details">
    <div class="sheet-h"><h2>${expLabel(d.n, d.kind)}</h2>${row?.selected ? html`<span class="badge sm t-run">Selected</span>` : ""}<button class="btn" data-close>Close</button></div>
    <dl class="kv">
      <dt>Kind</dt><dd>${T.kind[d.kind] || d.kind}</dd>
      ${study ? (evaluated ? html`<dt>Locked study evaluation</dt><dd>${ev.valid ? "Valid" : "Invalid"}</dd>` : "") : html`<dt>Score</dt><dd>${fmtScore(row?.score)}</dd>
      <dt>vs baseline</dt><dd><span class="${gainTone(row?.gain)}">${fmtGain(row?.gain)}</span></dd>`}
      ${d.review_status ? html`<dt>Status</dt><dd>${T.review_status[d.review_status]}</dd>` : ""}
      <dt>Stage</dt><dd>${row ? stageLabel(row) : "—"}</dd>
      <dt>Review</dt><dd>${T.verdict[rv.verdict] || rv.verdict || "not recorded yet"}</dd>
      <dt>Repairs</dt><dd>${d.repairs}${d.retries_exhausted ? " (limit reached)" : ""}</dd>
      <dt>Duration</dt><dd>${fmtDur(row?.duration_s)}</dd>
      ${row?.gpu ? html`<dt>GPU time</dt><dd>${GpuCell(row.gpu)}</dd>` : ""}
    </dl>
    <h3>${study ? "Assignment" : "Method"}</h3><div class="prose">${d.question || "(no description)"}</div>
    ${study ? html`<h3>Research question</h3><div class="prose">${d.study_question || "—"}</div>
      ${d.conclusion ? html`<h3>${evaluated ? "Worker conclusion (written before the locked evaluation)" : "Conclusion"}: ${d.conclusion}</h3><div class="prose">${d.statement}</div>` : ""}` : ""}
    ${metrics.length ? html`<h3>${study ? "Task-reported evidence (including any matched-control comparison)" : "Reported metrics"}</h3><dl class="kv">${metrics.map(([key, value]) =>
      html`<dt>${key}</dt><dd>${typeof value === "number" ? Number(value.toPrecision(4)) : String(value ?? "—")}</dd>`)}
    </dl>` : ""}
    ${d.issue ? html`<h3>Open issue</h3><div class="prose">${d.issue}</div>` : ""}
    ${rv.feedback ? html`<h3>Review feedback</h3><div class="prose">${rv.feedback}</div>` : ""}
    ${!study && ev.feedback ? html`<h3>Evaluation notes</h3><div class="prose">${ev.feedback}</div>` : ""}
    ${d.gpu_jobs?.length ? html`<h3>GPU jobs</h3>${GpuJobTable(d.gpu_jobs)}<p class="viewnote">Queued is the wait from submission until the job started; ran is the time the job held its GPUs.</p>` : ""}
    ${d.members.length ? html`<h3>Sessions</h3><div class="chips" style="margin-top:0">${d.members.map(m => html`<button class="btn" data-inst="${m.id}">${T.roles[m.role] || m.role} · ${m.calls} replies</button>`)}</div>` : ""}
    ${d.execution ? html`<p class="viewnote">Legacy scheduler record: ${d.execution}</p>` : ""}
    ${study && !evaluated ? "" : html`<h3>${study ? "Evaluation data" : "Raw evaluation fields"}</h3><details><summary>Show</summary><pre class="code">${JSON.stringify({evaluation: displayEvaluation, metrics: d.metrics}, null, 2)}</pre></details>`}
  </aside>`;
}
