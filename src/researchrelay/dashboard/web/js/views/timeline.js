function TimelineView(t) {
  const rows = Object.entries(t.stages || {}).filter(([, v]) => v);
  return html`<h2>Experiment timeline</h2>${Gantt(t)}
    <h2>Time per stage</h2>
    ${rows.length ? html`<div class="tablewrap" style="margin-top:0"><table><thead><tr><th>Stage</th><th class="r">Summed</th><th class="r">Wall clock</th><th class="r">Peak concurrency</th><th class="r">Intervals</th></tr></thead><tbody>${rows.map(([k, v]) => html`<tr><td>${T.time_stage[k] || k}</td><td class="r">${fmtDur(v.instance_seconds)}</td><td class="r">${fmtDur(v.union_wall_seconds)}</td><td class="r">${v.peak_concurrency ?? "—"}</td><td class="r">${v.intervals ?? "—"}</td></tr>`)}</tbody></table></div><p class="viewnote">Summed counts parallel intervals separately; wall clock counts overlapping time once.</p>` : html`<p class="viewnote">This run has no timed stage events.</p>`}`;
}
