function runHeadline(s) {
  const h = s.health, b = s.budget.experiments, r = s.result;
  const selected = r.selected != null && r.selected !== 0 ? s.experiments.find(e => e.n === r.selected) : null;
  switch (h.state) {
    case "running": return b.active ? `${plural(b.active, "experiment")} in progress, last activity ${fmtAgo(h.last_activity_age_s)}` : `${T.phase[s.phase] || "Running"}, last activity ${fmtAgo(h.last_activity_age_s)}`;
    case "stalled": return h.reason === "job_ended" ? `Job ended (${h.text}), but the run wrote no result` : `No activity for ${fmtDur(h.last_activity_age_s)}`;
    case "abandoned": return "No result file and no job running";
    case "queued": return "Waiting for the job to start";
    case "interrupted": return r.delivered ? "Run stopped early" : "Run stopped early, nothing delivered";
    case "failed": return "Run failed";
  }
  if (selected) return `Delivered experiment ${selected.n}, score ${fmtScore(selected.score)}, ${fmtGain(selected.gain)} vs baseline`;
  return r.selected === 0 ? "Delivered the fixed baseline" : "Run finished";
}
function runDetail(s) {
  const h = s.health, b = s.budget.experiments, r = s.result, c = s.budget.model_calls, left = s.clock.limit_s && s.clock.elapsed_s != null ? s.clock.limit_s - s.clock.elapsed_s : null;
  const bits = [];
  if (h.state === "interrupted" || h.state === "failed") {
    if (h.text) bits.push(`Reason: ${h.text}`);
    if (b.unfinished) bits.push(`${plural(b.unfinished, "experiment")} unfinished`);
    bits.push(`${s.experiments.filter(e => e.score != null).length} scored`, `${fmtNum(c.used)} / ${fmtNum(c.limit)} model calls used`);
  } else if (LIVE_STATES.has(h.state)) {
    bits.push(`${b.done} done`);
    if (r.best) bits.push(`best ${fmtScore(r.best.score)}, ${fmtGain(r.best.gain)} vs baseline`);
    if (left != null) bits.push(left > 0 ? `${fmtDur(left)} left` : "past the time limit");
    if (s.job.state) bits.push(`job ${s.job.id} ${s.job.state}`);
  } else {
    const above = s.attention.find(a => a.code === "above_baseline")?.value;
    bits.push(`${plural(s.experiments.length, "experiment")} completed${above == null ? "" : `, ${above} above baseline`}`);
    if (r.goal_met != null) bits.push(`finish review: goal ${r.goal_met ? "met" : "not met"}`);
  }
  const text = bits.join("; ");
  return text.charAt(0).toUpperCase() + text.slice(1) + ".";
}
// Overview data names experiments by number; their kind comes from the run's experiment rows.
const kindIn = s => n => s.experiments.find(e => e.n === n)?.kind;
const expName = (s, n) => expLabel(n, kindIn(s)(n));
function attentionItem(a, s) {
  const list = v => expList(v, kindIn(s));
  switch (a.code) {
    case "call_share": return {tone: a.tone, glyph: a.tone === "bad" ? "stop" : "alert", title: `${expName(s, a.n)} used ${fmtNum(a.value)} model calls, ${pct(a.value, a.of)} of the run`, sub: `out of ${fmtNum(a.of)} calls`};
    case "no_activity": return {tone: a.tone, glyph: "alert", title: `No activity for ${fmtDur(s.health.last_activity_age_s)}`, sub: `the longest normal gap is about 12 minutes`};
    case "job_ended": return {tone: a.tone, glyph: "alert", title: `Job ended (${s.health.text})`, sub: "the run wrote no result file"};
    case "unfinished": return {tone: a.tone, glyph: "alert", title: `${list(a.items)} unfinished`, sub: "not through the pipeline when the run ended"};
    case "no_selection": return {tone: a.tone, glyph: "alert", title: "No candidate selected and nothing delivered", sub: "the best score did not go through delivery"};
    case "goal_missed": return {tone: a.tone, glyph: "alert", title: "Task goal not met", sub: a.target ? `target ${a.target.score}, best ${fmtScore(s.result.best?.score)}` : "finish review verdict"};
    case "issues": return {tone: a.tone, glyph: "alert", title: `Open issues in ${list(a.items)}`, sub: "click a row to read the review"};
    case "above_baseline": return {tone: a.tone, title: `${a.value} / ${a.of} experiments above baseline`, sub: "out of scored experiments"};
    case "failed_requests": return {tone: a.tone, title: `${a.value} / ${fmtNum(a.of)} model requests failed`, sub: "details under Usage"};
  }
  return {tone: a.tone, title: a.code};
}
function recentItem(e, now, s) {
  const name = T.events[e.kind] || e.kind;
  return {tone: "idle", title: e.n != null && e.n !== 0 ? `${expName(s, e.n)} · ${name}` : name, sub: e.at ? fmtAgo(now - e.at) : ""};
}
function gpuStat(u) {
  const bits = [plural(u.jobs, "job"), u.running ? `${u.running} running` : "", u.queued ? `${u.queued} waiting` : "", `${fmtSpan(u.queued_s)} queued`];
  const ends = [u.failed ? html`<span class="bad">${u.failed} failed</span>` : "", u.cancelled ? `${u.cancelled} cancelled` : ""].filter(Boolean);
  return {k: "GPU time", v: fmtSpan(u.gpu_s), s: html`${bits.filter(Boolean).join(" · ")}${ends.map(x => html` · ${x}`)}`};
}
function statsOf(s) {
  const r = s.result, b = s.budget, live = LIVE_STATES.has(s.health.state), e = b.experiments, c = b.model_calls, target = r.target?.score;
  const best = r.best, gap = target != null && best ? target - best.score : null;
  const goalText = r.goal_met == null ? (live ? "Pending" : "—") : r.goal_met ? "Met" : "Not met";
  return [
    {k: live ? "Best so far" : "Best score", v: fmtScore(best?.score), s: best ? `${expName(s, best.n)}${r.selected === best.n ? " · selected for delivery" : ""}` : "waiting for the first score", big: true},
    {k: "vs baseline", v: html`<span class="${gainTone(best?.gain)}">${fmtGain(best?.gain)}</span>`, s: `baseline ${fmtScore(r.baseline)}`},
    {k: "Task goal", v: goalText, s: [target != null ? (gap > 0 ? `target ${target}, ${fmtScore(gap)} short` : `target ${target}`) : "", r.delivered ? "delivered" : live ? "" : "not delivered"].filter(Boolean).join(" · ")},
    {k: "Experiments", v: html`${e.done}<small> done / ${e.limit ?? "—"} slots</small>`, s: e.active ? `${e.active} in progress` : e.unfinished ? `${e.unfinished} unfinished` : e.waiting ? `${e.waiting} waiting` : "", meter: e.limit ? e.done / e.limit : null},
    {k: "Model calls", v: html`${fmtNum(c.used)}<small> / ${fmtNum(c.limit)}</small>`, s: s.cost.usd == null ? "" : `API-equivalent ${fmtUsd(s.cost.usd)}`, meter: c.limit ? c.used / c.limit : null},
    {k: "Elapsed", v: fmtDur(s.clock.elapsed_s), s: s.clock.limit_s ? `limit ${fmtDur(s.clock.limit_s)}` : "", meter: s.clock.limit_s ? s.clock.elapsed_s / s.clock.limit_s : null},
    ...(s.gpu ? [gpuStat(s.gpu)] : []),
  ].map(x => ({...x, live}));
}
function SegmentTable(s) {
  if (!s.segments?.length) return "";
  const labels = {completed: "Completed", interrupted: "Interrupted", incomplete: "Interrupted", failed: "Failed", running: "Running"};
  return html`<section><div class="sec-h"><h2>Resume segments · ${s.segments.length}</h2><span class="aside">status follows the latest segment</span></div>
    <div class="tablewrap"><table class="kvtable"><thead><tr><th>Job</th><th>Source</th><th>Account</th><th>Start</th><th>End</th><th>Outcome</th><th class="r">Model requests</th><th>Raw logs</th></tr></thead><tbody>${s.segments.map(p => html`<tr data-key="${p.name}"><td class="nowrap">${p.job || p.name}${p.latest ? " · latest" : ""}</td><td>${p.source || "original"}</td><td>${p.account || "—"}</td><td class="nowrap">${fmtDay(p.start)}</td><td class="nowrap">${p.end ? fmtDay(p.end) : "—"}</td><td>${labels[p.status] || p.status}${p.dead_branch ? " · dead branch (superseded)" : ""}${p.error ? html`<div class="dim">${p.error}</div>` : ""}</td><td class="r">${fmtNum(p.requests)}</td><td class="nowrap">${SNAP ? "see the live page" : html`<a href="#/run/${encodeURIComponent(p.name)}/events?segment=1">Events</a> · <a href="#/run/${encodeURIComponent(p.name)}/sessions?segment=1">Sessions</a>`}</td></tr>`)}</tbody></table></div></section>`;
}
// Each claim shows the checked fact first and the planner's own wording second, one line each until opened.
// Runs from before the two were kept apart have only the judge's reason, and their "accepted" covers no wording review.
function ContributionList(s) {
  const claims = s.result.contributions;
  if (!claims?.length) return "";
  const legacy = claims.every(c => !("checked" in c));
  const line = (dt, dd, cls = "") => html`<dt>${dt}</dt><dd class="${cls}">${dd}</dd>`;
  const claim = (c, i) => {
    const old = !("checked" in c), fact = old ? c.reason : c.checked;
    const [label, tone, why] = (old ? T.contribution_legacy : T.contribution)[c.status] || [c.status.replaceAll("_", " "), "idle"];
    const kind = c.kind.replaceAll("_", " ");
    // Newer records name the scoring run behind each number, so a figure from before a repair is not read as the delivered one.
    const runs = c.checked_attempts || {}, has = Object.keys(runs).length > 0;
    const who = n => expName(s, n) + (runs[n] != null ? ` (${fmtAttempt(runs[n])})` : "");
    return html`<details class="contrib" data-key="c${i}"><summary>
      <div class="hd"><span class="badge sm t-${tone}" title="${why || ""}">${label}</span><b>${kind.charAt(0).toUpperCase() + kind.slice(1)}</b><span class="dim"${has ? html` title="${T.checked_from}"` : ""}>${who(c.experiment)}${c.versus != null ? ` vs ${who(c.versus)}` : ""}</span></div>
      <dl>${old ? (fact ? line("Reason", fact) : "") : line("Checked fact", fact || "—", "fact")}${line("Planner’s wording", c.statement)}</dl></summary>
      ${c.feedback ? html`<dl>${line("Reviewer note", c.feedback)}</dl>` : ""}</details>`;
  };
  return html`<section class="contrib-sec">
      <div class="sec-h"><h2>Contributions · ${claims.length}</h2><span class="aside">${legacy ? "recorded before checked facts were kept apart from the planner’s wording; the wording was not reviewed on its own" : "checked fact first, the planner’s wording below; click a claim to read it in full"}</span></div>
      <div class="contribs">${claims.map(claim)}</div>
    </section>`;
}
function OverviewView(s, t) {
  const active = s.experiments.filter(e => e.state === "active");
  const issues = s.attention.map(a => attentionItem(a, s));
  const live = LIVE_STATES.has(s.health.state);
  const now = Date.now() / 1000;
  const side = live ? html`<div class="sec-h"><h2>In progress</h2>${s.budget.max_workers ? html`<span class="aside">${active.length} / ${s.budget.max_workers} worker slots</span>` : ""}</div>
      <div class="list">${active.length ? active.map(e => Item({tone: "run", glyph: "live", title: `${expLabel(e.n, e.kind)} · ${stageLabel(e)}`, sub: `${fmtDur(e.duration_s)} so far · ${e.title}`})) : Item({tone: "idle", title: T.phase[s.phase] || "No experiment in progress"})}</div>
      ${issues.length ? html`<div class="sublabel">Needs attention</div><div class="list">${issues.map(Item)}</div>` : ""}
      ${s.recent.length ? html`<div class="sublabel">Recent activity</div><div class="list">${s.recent.slice(0, 3).map(e => Item(recentItem(e, now, s)))}</div>` : ""}`
    : html`<div class="sec-h"><h2>${s.health.state === "interrupted" || s.health.state === "failed" ? "Needs attention" : "Key results"}</h2></div><div class="list">${issues.length ? issues.map(Item) : Item({tone: "ok", title: "Nothing needs attention"})}</div>`;
  return html`<div class="grid">
      <section style="min-width:0">${ComboChart(s, t)}</section>
      <section>${side}</section>
    </div>
    ${ContributionList(s)}
    ${SegmentTable(s)}
    ${s.experiments.length ? ExperimentTable(s, sortExperiments(s.experiments)) : Empty("No experiments yet", "Each experiment is listed here once the planner submits it.")}
    <p class="foot">Order: in-progress first, then by score, highest first. The vs-baseline bar is scaled to this run’s largest difference; teal is above baseline, orange below; red is reserved for run failures. Click a row for experiment details.</p>`;
}
