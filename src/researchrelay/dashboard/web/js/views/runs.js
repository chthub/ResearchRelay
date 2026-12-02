const LIVE_STATES = new Set(["running", "stalled", "queued"]);
function headlineCard(r) {
  const h = r.health;
  if (h.state === "running") return r.active ? `${plural(r.active, "experiment")} in progress, last activity ${fmtAgo(h.last_activity_age_s)}` : `Running, last activity ${fmtAgo(h.last_activity_age_s)}`;
  if (h.state === "stalled") return h.reason === "job_ended" ? `Job ended (${h.text}) without writing a result` : `No activity for ${fmtDur(h.last_activity_age_s)}`;
  if (h.state === "interrupted" || h.state === "failed") return r.delivered ? "Run stopped" : "Run stopped early, nothing delivered";
  if (h.state === "abandoned") return "No result file and no job running";
  if (h.state === "queued") return "Waiting for the job to start";
  if (r.selected != null && r.selected !== 0) return `Delivered experiment ${r.selected}`;
  return r.selected === 0 ? "Delivered the fixed baseline" : "Run finished";
}
function RunsView(cards, error) {
  const valid = cards.filter(r => !r.error);
  const problems = cards.filter(r => r.error);
  const bad = valid.filter(r => ["interrupted", "failed", "stalled"].includes(r.health.state) && LIVE_STATES.has(r.health.state)).length;
  const live = valid.filter(r => LIVE_STATES.has(r.health.state));
  const rest = valid.filter(r => !LIVE_STATES.has(r.health.state));
  const row = r => r.error ? html`<tr data-key="error:${r.path}"><td>Unavailable</td><td>${r.name}</td><td colspan="7">${r.error}</td></tr>` : html`<tr class="link" data-key="${r.name}" data-run="${r.name}"><td class="nowrap">${Badge(r.health, r.goal_met, true)}</td><td class="nowrap"><a class="run-link" href="#/run/${r.name}">${r.name}</a></td><td class="m hide-s"><span class="title mid">${headlineCard(r)}</span></td><td class="r"><b style="font-weight:600">${fmtScore(r.best)}</b></td><td class="r"><span class="${gainTone(r.gain)}">${fmtGain(r.gain)}</span></td><td class="nowrap hide-s"><span class="prog"><span class="bar"><i style="width:${r.limit ? r.done / r.limit * 100 : 0}%"></i></span><span class="num dim">${r.done} / ${r.limit ?? "—"}</span></span></td><td class="r hide-s">${fmtNum(r.calls)}</td><td class="r hide-s">${fmtUsd(r.usd)}</td><td class="r hide-s dim">${fmtDur(r.elapsed_s)}</td></tr>`;
  const group = (name, list) => list.length ? html`<tr class="grouprow" data-key="g${name}"><td colspan="9">${name} · ${list.length}</td></tr>${list.map(row)}` : "";
  const head = live.length ? `${plural(live.length, "run")} running${bad ? `, ${bad} possibly stalled` : ""}` : "No runs are running";
  return html`${TopBar(html``, SNAP ? "Snapshot, not refreshed" : html`<i class="glyph live" style="color:var(--run)"></i>Live`)}
  <main class="shell">
    <section class="hero"><h1>${head}</h1><p>Click a run name for details. Higher scores are better; “vs baseline” is relative to that run’s own baseline.</p>${error ? html`<div class="errbar">Refresh failed: ${error}</div>` : ""}</section>
    ${cards.length ? html`<div class="tablewrap" style="margin-top:0"><table><thead><tr><th>Status</th><th>Run</th><th class="hide-s">Now</th><th class="r">Best score</th><th class="r">vs baseline</th><th class="hide-s">Experiments</th><th class="r hide-s">Model calls</th><th class="r hide-s">API-equivalent</th><th class="r hide-s">Elapsed</th></tr></thead><tbody>${group("Running", live)}${group("Finished", rest)}${group("Duplicate run names", problems)}</tbody></table></div>` : Empty("No runs to show yet", "Start a run, or point --runs-dir at the directory holding runs. They appear here automatically.")}
  </main>`;
}
