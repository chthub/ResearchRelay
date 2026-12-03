function timelineScale(lo, hi, pauses = []) {
  const span = Math.max(1, hi - lo), gaps = [];
  for (const pause of pauses.slice().sort((a, b) => a.start - b.start)) {
    const start = Math.max(lo, pause.start), end = Math.min(hi, pause.end);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end - start <= Math.max(60, span * .03)) continue;
    const last = gaps[gaps.length - 1];
    if (last && start <= last.end) last.end = Math.max(last.end, end);
    else gaps.push({start, end});
  }
  const active = span - gaps.reduce((sum, gap) => sum + gap.end - gap.start, 0);
  if (!gaps.length || active <= 0) return {
    gaps: [], position: time => (time - lo) / span * 100, time: fraction => lo + fraction * span,
  };
  // Each interruption gets a narrow, explicitly marked band; work stays proportional.
  const share = Math.min(.03, .12 / gaps.length), visibleSpan = active / (1 - share * gaps.length);
  const band = visibleSpan * share;
  return {
    gaps,
    position(time) {
      let offset = time - lo;
      for (const gap of gaps) {
        const duration = gap.end - gap.start;
        offset -= Math.max(0, Math.min(time - gap.start, duration)) / duration * (duration - band);
      }
      return offset / visibleSpan * 100;
    },
    time(fraction) {
      const target = fraction * visibleSpan;
      let wall = lo, visual = 0;
      for (const gap of gaps) {
        const work = gap.start - wall;
        if (target <= visual + work) return wall + target - visual;
        visual += work;
        if (target < visual + band) return null; // No clock ticks inside a folded interval.
        visual += band;
        wall = gap.end;
      }
      return wall + target - visual;
    },
  };
}

const ROLE_ORDER = ["planner", "worker", "experiment_reviewer", "finish_reviewer"];
const roleColor = role => ({planner: "var(--role-planner)", worker: "var(--role-worker)", experiment_reviewer: "var(--role-reviewer)", finish_reviewer: "var(--role-finish)"}[role] || "var(--ink-3)");
// Leave room on the right for gain labels, placed after the blocks so they never cover the result review.
const GANTT_WIDTH = .91;

// The score panel and the timeline share this scale, so the same moment sits at the same x on both.
function ganttScale(t) {
  const inst = t.instances.filter(i => i.first).sort((a, b) => a.first - b.first);
  if (!inst.length) return null;
  const now = t.server_time, live = i => i.active && !t.ended;
  const lo = Math.min(...inst.map(i => i.first));
  const ends = inst.map(i => live(i) ? now : i.last || i.first);
  const hi = t.ended ? Math.max(...ends) : Math.max(now, ...ends);
  const scale = timelineScale(lo, hi, t.pauses || []);
  return {inst, now, live, lo, hi, scale, frac: v => scale.position(v) / 100 * GANTT_WIDTH};
}
// GPU jobs sit under an experiment's role blocks: a dashed line while queued, a block while running,
// and a diamond at the end of a job that failed or was stopped. Jobs that overlap get their own line.
const GPU_LINES = 3;
const gpuTone = state => { const tone = (T.gpu_state[state] || [])[1]; return tone === "bad" || tone === "warn" ? tone : null; };
const gpuAsk = j => [j.gpus != null ? plural(j.gpus, "GPU") : "", j.minutes != null ? `${j.minutes} min requested` : ""].filter(Boolean).join(", ");
function gpuParts(jobs, g, ended, x, kindOf = {}) {
  const clamp = v => Math.min(g.hi, Math.max(g.lo, v)), free = [];
  const marks = jobs.filter(j => j.submitted != null).map(j => {
    const partial = j.partial_until !== undefined, active = ["queued", "running", "unknown"].includes(j.state);
    const end = partial ? j.partial_until : active ? (ended ? g.hi : g.now) : j.ended;
    const a = clamp(j.submitted), b = clamp(Math.max(j.submitted, end ?? j.started ?? j.submitted));
    const r = j.started != null && j.state !== "queued" ? Math.min(b, clamp(Math.max(j.submitted, j.started))) : null;
    let line = free.findIndex(end => end <= a);
    if (line < 0) line = free.length < GPU_LINES ? free.length : free.indexOf(Math.min(...free));
    free[line] = b;
    const [label] = T.gpu_state[j.state] || [j.state], tone = gpuTone(j.state), live = active && !ended && !partial;
    const tip = `GPU job ${j.id.slice(0, 8)} · ${expLabel(j.experiment, kindOf[j.experiment])} · ${label}${partial ? " (partial duration)" : ""}${j.exit_code ? ` (exit code ${j.exit_code})` : ""}\nQueued ${fmtClock(j.submitted)} → ${r != null ? fmtClock(r) : live ? "still waiting" : fmtClock(b)} (${fmtSpan(j.queued_s)})${r != null ? `\nRan ${fmtClock(r)} → ${live ? "in progress" : fmtClock(b)} (${fmtSpan(j.run_s)})` : ""}\n${gpuAsk(j)}; click for the experiment's jobs`;
    const at = `--l:${line};left:${x(a)}`, attrs = unsafe(`data-exp="${Number(j.experiment)}"`);
    return html`<div class="g-gpu q" ${attrs} title="${tip}" style="${unsafe(at)};width:calc(${x(r ?? b)} - ${x(a)})"></div>${r != null ? html`<div class="g-gpu r ${tone ? `t-${tone}` : ""} ${live ? "live" : ""}" ${attrs} title="${tip}" style="--l:${line};left:${x(r)};width:calc(${x(b)} - ${x(r)})"></div>` : ""}${tone ? html`<i class="g-gpu x t-${tone}" ${attrs} title="${tip}" style="--l:${line};left:${x(b)}"></i>` : ""}`;
  });
  return {marks, lines: free.length};
}
function ganttParts(t, g) {
  const {inst, now, live, hi, scale} = g;
  const x = v => (g.frac(v) * 100).toFixed(3) + "%";
  const grid = [.25, .5, .75].map(f => html`<div class="g-grid" style="left:${f * GANTT_WIDTH * 100}%"></div>`);
  const pauses = scale.gaps.map(g => html`<div class="g-pause" style="left:${x(g.start)};width:calc(${x(g.end)} - ${x(g.start)})"></div>`);
  const nowLine = t.ended ? "" : html`<div class="g-now" style="left:${x(now)}" title="Now"></div>`;
  const byId = Object.fromEntries(inst.map(i => [i.id, i]));
  const jobs = t.gpu_jobs || [];
  const expOf = {}, kindOf = Object.fromEntries(t.experiments.map(e => [e.n, e.kind]));
  for (const e of t.experiments) for (const id of e.members) if (byId[id]) expOf[id] = e;
  const groups = new Map();
  for (const i of inst) {
    const e = i.role === "planner" || i.role === "finish_reviewer" ? null : expOf[i.id];
    const key = e ? `e${e.n}` : i.id;
    if (!groups.has(key)) groups.set(key, {e, members: []});
    groups.get(key).members.push(i);
  }
  const rows = [...groups.values()].map(({e, members}) => {
    const first = Math.min(...members.map(i => i.first));
    const end = Math.max(...members.map(i => live(i) ? now : i.last || i.first));
    const seen = new Set();
    const bars = members.flatMap(i => {
      const alive = live(i), turns = i.turns?.length ? i.turns : [[i.first, i.last || i.first, false]];
      const open = alive && turns.at(-1)[2];
      return turns.map((turn, k) => {
        const key = `${i.role}:${turn[0]}:${turn[1]}`;
        if (seen.has(key)) return "";
        seen.add(key);
        const isOpen = open && k === turns.length - 1, b = isOpen ? now : turn[1];
        const wait = i.waits && String(k) in i.waits ? `\n${T.planner_wait}${i.waits[k] ? `: ${clip(i.waits[k], 160)}` : ""}` : "";
        const tip = `${T.roles[i.role] || i.role}${e ? ` · ${expLabel(e.n, e.kind)}` : ""}\nTurn ${k + 1}: ${fmtClock(turn[0])} → ${isOpen ? "in progress" : fmtClock(b)} (${fmtDur(b - turn[0])})${wait}\n${i.calls} model replies; click to open the session`;
        return html`<div class="g-bar ${isOpen ? "live" : ""}" data-inst="${i.id}" title="${tip}" style="--c:${unsafe(roleColor(i.role))};left:${x(turn[0])};width:calc(${x(b)} - ${x(turn[0])})"></div>`;
      });
    });
    const color = e ? "var(--ink-3)" : roleColor(members[0].role);
    const roles = [...new Set(members.map(i => i.role))];
    const label = e ? expLabel(e.n, e.kind) : T.roles[members[0].role] || members[0].role;
    const finished = e && !members.some(live);
    const gain = !e || e.kind === "study" ? "" : e.gain != null
      ? html`<div class="g-gain ${gainTone(e.gain)}" style="left:${x(end)}" title="${expLabel(e.n, e.kind)} vs baseline">${fmtGain(e.gain)}</div>`
      : finished ? html`<div class="g-gain pending" style="left:${x(end)}">${e.score != null ? fmtScore(e.score) : "not scored"}</div>` : "";
    const latest = members.reduce((a, b) => (a.last || 0) > (b.last || 0) ? a : b);
    const gpu = gpuParts(e ? jobs.filter(j => j.experiment === e.n) : [], g, t.ended, x, kindOf);
    return html`<div class="g-row g-inst ${gpu.lines ? "has-gpu" : ""}" ${unsafe(e ? `data-row="e${e.n}"` : "")} ${unsafe(gpu.lines ? `style="--gl:${gpu.lines}"` : "")}><div class="g-label" data-inst="${latest.id}">${roles.map(r => html`<span class="sw" style="background:${unsafe(roleColor(r))}"></span>`)}${label}</div>
      <div class="g-track">${grid}${pauses}${nowLine}<div class="g-life" style="--c:${unsafe(color)};left:${x(first)};width:calc(${x(end)} - ${x(first)})"></div>${bars}${gpu.marks}${gain}</div></div>`;
  });
  const axis = [0, .25, .5, .75, 1].map(f => ({f, time: scale.time(f)})).filter(p => p.time != null).map(p => html`<span style="left:${p.f * GANTT_WIDTH * 100}%">${fmtClock(p.time)}</span>`);
  const used = ROLE_ORDER.filter(r => inst.some(i => i.role === r));
  const legend = used.map(r => html`<span><i style="background:${unsafe(roleColor(r))}"></i>${T.roles[r]}</span>`);
  if (jobs.length) {
    legend.push(html`<span><i class="gq"></i>GPU job queued</span><span><i class="gr"></i>GPU job running</span>`);
    for (const tone of ["bad", "warn"]) {
      const states = Object.keys(T.gpu_state).filter(k => gpuTone(k) === tone && jobs.some(j => j.state === k));
      if (states.length) legend.push(html`<span class="t-${tone}"><i class="gx"></i>GPU job ${states.map(k => T.gpu_state[k][0].toLowerCase()).join(" / ")}</span>`);
    }
  }
  const notes = scale.gaps.map(gap => html`<span class="note">Gap of ${fmtDur(gap.end - gap.start)} collapsed: ${fmtClock(gap.start)} → ${fmtClock(gap.end)}. The narrow hatched band is not drawn to scale.</span>`);
  return {rows, axis: html`<div class="g-row g-axis-row"><div></div><div class="g-axis">${axis}</div></div>`, legend, notes};
}
function Gantt(t) {
  const g = ganttScale(t);
  if (!g) return Empty("No sessions yet", "Once the first role starts working, the timeline is drawn here per experiment.");
  const {rows, axis, legend, notes} = ganttParts(t, g);
  return html`<div class="lgd">${legend}<span class="dim">Blocks are working turns, thin lines are gaps, hatching is in progress; labels show the gain vs baseline</span>${notes}</div>
    <div class="gantt">${rows}${axis}</div>`;
}
