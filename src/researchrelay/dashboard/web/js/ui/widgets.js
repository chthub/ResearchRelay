const healthOf = (h, goalMet) => {
  const [label, tone, glyph] = T.health[h.state] || [h.state, "idle", "done"];
  return {label: h.state === "completed" && goalMet ? "Finished · goal met" : label, tone, glyph};
};
const Badge = (h, goalMet, small) => {
  const v = healthOf(h, goalMet), [head, tail] = v.label.split(" · ");
  return html`<span class="badge ${small ? "sm" : ""} t-${v.tone}"><i class="glyph ${v.glyph}"></i>${head}${tail ? html`<span class="${small ? "hide-s" : ""}"> · ${tail}</span>` : ""}</span>`;
};
const Stat = ({k, v, s, big, meter, live}) => html`<div class="stat"><div class="k">${k}</div><div class="v ${big ? "big" : ""}">${v}</div><div class="s">${s}</div>${meter != null ? html`<div class="meter ${meter > .85 && live ? "hi" : ""}"><i style="width:${Math.min(100, meter * 100)}%"></i></div>` : ""}</div>`;
const GainBar = (g, span) => g == null ? html`<span class="gbar"></span>` : html`<span class="gbar"><i class="${g >= 0 ? "up" : "down"}" style="width:${Math.min(50, Math.abs(g) / span * 50)}%"></i></span>`;
const Item = i => html`<div class="item t-${i.tone}"><span class="ic"><i class="glyph ${i.glyph || "done"}"></i></span><div><b>${i.title}</b>${i.sub ? html`<div class="sub" title="${i.sub}">${i.sub}</div>` : ""}</div></div>`;
function StageSteps(e) {
  if (e.review_status === "cancelled") return "";
  const order = e.kind === "study" ? ["worker", "review"] : ["worker", "eval", "review"], cur = order.indexOf(e.stage);
  const cells = order.map((s, i) => e.state === "done" ? (s === "review" && e.review_status === "scored" ? "" : "d") : e.state === "unfinished" ? (i < Math.max(cur, 0) ? "d" : i === Math.max(cur, 0) ? "x" : "") : cur < 0 ? "" : i < cur ? "d" : i === cur ? "a" : "");
  return html`<span class="ss" aria-hidden="true">${cells.map(c => html`<i class="${c}"></i>`)}</span>`;
}
const stageLabel = e => e.state === "done" ? (T.review_status[e.review_status] || (e.stage_code === "rejected" ? "Rejected" : e.stage_code === "design_rejected" ? "Design returned" : "Done")) : e.state === "unfinished" ? "Unfinished" : T.stage[e.stage] || T.stage_code[e.stage_code] || "Waiting";
const GpuCell = u => !u ? "—" : html`${fmtSpan(u.gpu_s)} · ${plural(u.jobs, "job")}${u.failed ? html` · <span class="bad">${u.failed} failed</span>` : ""}`;
function ExperimentTable(s, rows, {full} = {}) {
  const span = Math.max(.5, ...s.experiments.map(e => Math.abs(e.gain ?? 0)));
  const columns = s.profile.columns;
  const cell = (c, v) => v == null ? "—" : c.format === "bool" ? (v ? "yes" : "no") : String(v);
  return html`<div class="tablewrap"><table>
    <thead><tr><th>Exp.</th>${full ? html`<th>Kind</th>` : ""}<th>Method</th><th class="hide-s">Stage</th><th class="r">${s.profile.score_label || "Score"}</th><th>vs baseline</th>${columns.map(c => html`<th class="hide-s">${c.label}</th>`)}${full ? html`<th class="r hide-s">Repairs</th>` : ""}${s.gpu ? html`<th class="r hide-s">GPU time</th>` : ""}<th class="r hide-s">Duration</th></tr></thead>
    <tbody>${rows.map(e => html`<tr class="link ${e.selected ? "sel" : ""} ${e.state === "active" ? "act" : ""}" data-key="e${e.n}" data-exp="${e.n}"><td class="num nowrap">${e.n}</td>${full ? html`<td>${T.kind[e.kind] || e.kind}</td>` : ""}<td class="m"><span class="title" title="${e.title}">${e.selected ? html`<span class="badge sm t-run" style="margin-right:8px">Selected</span>` : ""}${full && e.has_contribution ? html`<span class="badge sm t-ok" style="margin-right:8px">Contribution</span>` : ""}${e.title || "(no description)"}</span></td><td class="hide-s nowrap">${StageSteps(e)} <span class="dim">${stageLabel(e)}</span></td><td class="r">${fmtScore(e.score)}</td><td class="nowrap num">${GainBar(e.gain, span)}<span class="${gainTone(e.gain)}">${fmtGain(e.gain)}</span></td>${columns.map((c, i) => html`<td class="hide-s nowrap mid">${cell(c, e.extra[i])}</td>`)}${full ? html`<td class="r hide-s dim">${e.repairs || "—"}</td>` : ""}${s.gpu ? html`<td class="r hide-s dim">${GpuCell(e.gpu)}</td>` : ""}<td class="r hide-s dim">${fmtDur(e.duration_s)}</td></tr>`)}</tbody>
  </table></div>`;
}
const sortExperiments = rows => { const order = {active: 0, waiting: 1, unfinished: 2, done: 3}; return rows.slice().sort((a, b) => order[a.state] - order[b.state] || (b.score ?? -1e9) - (a.score ?? -1e9) || a.n - b.n); };
const Empty = (title, text) => html`<div class="empty"><b>${title}</b>${text}</div>`;
