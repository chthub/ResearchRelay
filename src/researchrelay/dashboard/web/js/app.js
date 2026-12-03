const root = document.querySelector("#app"), drawer = document.querySelector("#drawer");
const A = {route: {}, cards: [], summary: null, error: null, tabData: null, loadedFor: null, filter: "all", usageScope: "including_sources",
  ev: {before: null, showModel: false, open: new Set(), details: new Map()}, cfg: {picks: {}, paths: null}, gr: {sel: null},
  se: {inst: null, pane: "log", think: true, meta: true, outs: false, follow: true, outline: true, file: null, next: 0, list: [], docFor: null, ol: {items: [], calls: new Map()}}};
document.title = T.product;

const THEMES = ["auto", "light", "dark"];
let theme = "auto";
try { theme = localStorage.getItem("harness-dash-theme") || "auto"; } catch {}
function applyTheme() {
  if (theme === "auto") document.documentElement.removeAttribute("data-theme"); else document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("harness-dash-theme", theme); } catch {}
}
applyTheme();
function TopBar(crumbs, fresh) {
  return html`<header class="topbar"><div class="shell"><nav class="crumb"><a href="#/"><b>${T.product}</b></a>${crumbs}</nav><span class="fresh">${fresh}</span><button class="iconbtn" data-theme-btn aria-label="Toggle theme" title="Switch between light, dark and system theme"><svg width="14" height="14" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M8 2a6 6 0 0 1 0 12z" fill="currentColor"/></svg></button></div></header>`;
}
function parseRoute() {
  const [path, q] = location.hash.slice(1).split("?");
  const bits = path.split("/").filter(Boolean).map(decodeURIComponent), p = new URLSearchParams(q || "");
  return bits[0] === "run" ? {run: bits[1], segment: p.get("segment") === "1", tab: T.tabs[bits[2]] ? bits[2] : "overview", exp: p.get("n"), inst: p.get("inst")} : {};
}
const go = (tab, extra = "") => { location.hash = `#/run/${encodeURIComponent(A.route.run)}/${tab}${extra}${A.route.segment ? (extra ? "&segment=1" : "?segment=1") : ""}`; };

function RunHeader(s) {
  const fresh = SNAP ? "Snapshot, not refreshed" : s.ended ? "Finished · no longer refreshed" : html`<i class="glyph live" style="color:var(--run)"></i>Live · updated ${fmtClock(Date.now() / 1000)}`;
  return html`${TopBar(html`<span>/</span><a href="#/">${T.all_runs}</a><span>/</span><span class="cur">${s.name}</span>`, fresh)}
  <main class="shell">
    <section class="hero"><div class="hero-top">${Badge(s.health, s.result.goal_met)}<h1>${runHeadline(s)}</h1></div><p>${runDetail(s)}</p>${A.error ? html`<div class="errbar">Refresh failed: ${A.error}</div>` : ""}</section>
    <section class="stats ${s.gpu ? "n7" : ""}">${statsOf(s).map(Stat)}</section>
    <nav class="tabs" aria-label="Run views">${Object.entries(T.tabs).filter(([k]) => !SNAP || !["sessions", "events"].includes(k)).map(([k, v]) => html`<a class="${k === A.route.tab ? "on" : ""}" href="#/run/${encodeURIComponent(s.name)}/${k}${A.route.segment ? "?segment=1" : ""}">${v}</a>`)}</nav>
    <div class="view" id="view" data-keep></div>
  </main>`;
}
function tabMarkup(s) {
  const d = A.tabData, tab = A.route.tab;
  if (tab === "overview") return OverviewView(s, d);
  if (tab === "experiments") return ExperimentsView(s, A.filter);
  if (!d) return html`<div class="empty">Loading…</div>`;
  if (d.error) return Empty("Could not load", d.error);
  if (tab === "timeline") return TimelineView(d);
  if (tab === "graph") return GraphView(d, A.gr);
  if (tab === "usage") return UsageView(d, A.usageScope);
  if (tab === "events") return EventsView(d, A.ev);
  if (tab === "config") return ConfigView(d, A.cfg);
  if (tab === "sessions") return SessionsShell(A.se.list, A.se);
  return "";
}
let chartKey = null, watched = null;
// A scrollbar appearing narrows the track without a window resize; the score panel must redraw to stay aligned with the timeline.
const panelWatcher = new ResizeObserver(() => drawScorePanel());
function drawScorePanel() {
  const panel = root.querySelector("#scorePanel"), t = A.tabData, s = A.summary;
  if (!panel || !t?.instances || !s) return;
  if (watched !== panel) { panelWatcher.disconnect(); panelWatcher.observe(panel); watched = panel; }
  const key = `${s.rev}:${t.server_time}:${panel.clientWidth}`;
  if (chartKey !== key || !panel.firstChild) { chartKey = key; renderScorePanel(panel, s, t); }
}
function draw() {
  if (!A.route.run) { morph(root, RunsView(A.cards, A.error)); return; }
  const s = A.summary;
  if (!s || s.name !== A.route.run) { morph(root, html`${TopBar(html`<span>/</span><a href="#/">${T.all_runs}</a>`, "")}<main class="shell">${A.error ? Empty("Cannot open this run", A.error) : html`<div class="empty">Loading…</div>`}</main>`); return; }
  morph(root, RunHeader(s));
  const view = root.querySelector("#view");
  morph(view, tabMarkup(s));
  drawScorePanel();
  if (A.route.tab === "graph") egFit();
}
let tabRequest = 0, pathsRequest = 0;
async function loadPaths() {
  const route = A.route, request = ++pathsRequest;
  try {
    const data = await api(query("/api/run/paths", {run: route.run, ...A.cfg.picks}));
    if (route === A.route && request === pathsRequest) A.cfg.paths = data;
  } catch (err) {
    if (route === A.route && request === pathsRequest) A.error = err.message;
  }
}
async function loadTab(force) {
  const route = A.route, {run, tab} = route, s = A.summary, request = ++tabRequest;
  const q = {run}, current = () => route === A.route && request === tabRequest;
  let data;
  try {
    if (tab === "timeline" || tab === "overview") data = await api(query("/api/run/timeline", q));
    else if (tab === "usage") { if (force || !A.tabData || !s?.ended) data = await api(query("/api/run/usage", q)); }
    else if (tab === "config") data = await api(query("/api/run/config", q));
    else if (tab === "graph") data = await api(query("/api/run/graph", q));
    else if (tab === "events") {
      const p = {...q, hide: A.ev.showModel ? "" : "model_request,phase_snapshot"};
      if (A.ev.before) p.before = A.ev.before;
      data = await api(query("/api/events", p));
    } else if (tab === "sessions") data = await api(query("/api/run/instances", q));
    if (!current() || !data) return;
    A.tabData = data;
    A.error = null;
    if (tab === "config" && (force || !A.cfg.paths)) await loadPaths();
    else if (tab === "sessions") {
      A.se.list = data.instances;
      if (!A.se.inst && A.se.list.length) A.se.inst = (A.se.list.find(i => i.active) || A.se.list[0]).id;
    }
  } catch (err) {
    if (!current()) return;
    A.error = err.message;
    if (!A.tabData) A.tabData = {error: err.message};
  }
}
const log = () => root.querySelector("#log");
let sessionRequest = 0;
async function loadSession(reset) {
  const se = A.se, box = log(), error = root.querySelector("#vSessionError");
  if (!se.inst || !box) return;
  if (reset) { se.next = 0; se.file = null; box.innerHTML = ""; if (error) error.textContent = ""; }
  const route = A.route, {inst, file, next} = se, request = ++sessionRequest;
  const current = () => route === A.route && inst === se.inst && file === se.file && next === se.next && request === sessionRequest && box === log();
  let r;
  try { r = await api(query("/api/session", {run: route.run, inst, from: next, ...(file ? {file} : {})})); }
  catch (err) { if (current() && error) error.textContent = err.message; return; }
  if (!current()) return;
  if (error) error.textContent = "";
  if (!r.files.length || (file && r.file !== file)) {
    if (!file) box.innerHTML = html`<div class="meta">This instance has no session file yet</div>`;
    return;
  }
  if (!file) { box.innerHTML = ""; se.ol = {items: [], calls: new Map()}; }
  se.file = r.file;
  const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  const results = [], parts = [];
  for (const e of r.entries) (e.k === "result" ? results : parts).push(e);
  box.insertAdjacentHTML("beforeend", parts.map(e => String(entryHtml(e))).join(""));
  results.forEach(e => attachResult(box, e, se.outs));
  outlineAdd(se.ol, r.entries);
  const nav = root.querySelector("#outline");
  if (nav && (r.entries.length || !file)) { nav.innerHTML = OutlineHtml(se.ol); anchors = null; }
  se.next = r.next;
  const st = r.stats || {}, stats = root.querySelector("#vStats");
  if (stats) stats.textContent = `Model replies ${st.calls ?? 0} · tokens ${fmtTok(st.tokens)} · errors ${st.errors ?? 0}`;
  if ((reset || atEnd) && se.follow && r.entries.length) box.scrollTop = box.scrollHeight;
  markHere();
}
// The outline marks the last item that starts above the top of the log; anchors are in log order, so a binary search finds it.
let anchors = null;
function markHere() {
  const box = log(), nav = root.querySelector("#outline");
  if (!box || !nav || !A.se.outline) return;
  anchors ||= A.se.ol.items.map((it, n) => ({n, el: box.querySelector(it.sel)})).filter(a => a.el);
  const y = box.scrollTop + 8;
  let lo = 0, hi = anchors.length - 1, at = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (anchors[mid].el.offsetTop <= y) { at = mid; lo = mid + 1; } else hi = mid - 1; }
  if (box.scrollTop + box.clientHeight >= box.scrollHeight - 2) at = anchors.length - 1;  // at the end, the last item is the one in view
  nav.querySelector(".ol.here")?.classList.remove("here");
  const line = at < 0 ? null : nav.querySelector(`[data-go="${anchors[at].n}"]`);
  if (!line) return;
  line.classList.add("here");
  if (line.offsetTop < nav.scrollTop || line.offsetTop + line.offsetHeight > nav.scrollTop + nav.clientHeight) nav.scrollTop = line.offsetTop - nav.clientHeight / 3;
}
let marking = false;
document.addEventListener("scroll", e => { if (e.target.id === "log" && !marking) { marking = true; requestAnimationFrame(() => { marking = false; markHere(); }); } }, true);
async function loadDoc() {
  const se = A.se, doc = root.querySelector("#doc"), route = A.route, {inst, pane} = se;
  if (!doc || !inst || pane === "log") return;
  const key = `${inst}:${pane}`;
  if (se.docFor === key) return;
  const current = () => route === A.route && inst === se.inst && pane === se.pane;
  doc.innerHTML = '<div class="empty">Loading…</div>';
  try {
    const r = await api(query("/api/prompt", {run: route.run, inst}));
    if (current()) { doc.innerHTML = DocPane(r, pane); se.docFor = key; }
  } catch (err) { if (current()) doc.innerHTML = Empty("Could not load", err.message); }
}
let refreshing = null;
async function refresh(force) {
  const route = A.route, session = sessionRequest;
  if (refreshing === route) return;
  refreshing = route;
  try {
    try {
      if (!route.run) {
        const cards = await api("/api/runs");
        if (route !== A.route) return;
        A.cards = cards;
        A.error = null;
      } else {
        const s = await api(query("/api/run/summary", {run: route.run}));
        if (route !== A.route || s.name !== route.run) return;
        A.summary = s;
        A.error = null;
        await loadTab(force);
      }
    } catch (err) { if (route === A.route) A.error = err.message; }
    if (route !== A.route) return;
    draw();
    if (route.tab === "sessions") {
      await loadSession(force && session === sessionRequest);
      if (force && route === A.route) await loadDoc();
    }
  } finally { if (refreshing === route) refreshing = null; }
}
async function route() {
  const before = A.route;
  A.route = parseRoute();
  if (before.run !== A.route.run || before.segment !== A.route.segment) { A.summary = null; A.tabData = null; A.se.inst = null; A.ev = {before: null, showModel: false, open: new Set(), details: new Map()}; A.cfg = {picks: {}, paths: null}; A.gr = {sel: null}; }
  if (before.tab !== A.route.tab) { A.tabData = null; window.scrollTo(0, 0); }
  if (A.route.inst) { A.se.inst = A.route.inst; A.se.pane = "log"; A.se.docFor = null; }
  draw();
  if (!A.route.exp) drawer.innerHTML = "";
  await Promise.all([refresh(true), openDrawer()]);
}
async function openDrawer() {
  const route = A.route, {exp: n, run} = route;
  if (!n || !run) { drawer.innerHTML = ""; return; }
  try {
    const d = await api(query("/api/run/experiment", {run, n}));
    if (route === A.route) drawer.innerHTML = ExperimentDrawer(d, A.summary?.experiments.find(e => String(e.n) === n));
  } catch (err) { if (route === A.route) drawer.innerHTML = html`<div class="scrim" data-close></div><aside class="sheet">${Empty("Could not load", err.message)}</aside>`; }
}
document.addEventListener("click", async e => {
  const t = e.target;
  if (t.closest("[data-theme-btn]")) { theme = THEMES[(THEMES.indexOf(theme) + 1) % 3]; applyTheme(); return; }
  if (t.closest("[data-close]")) { go(A.route.tab); return; }
  const inst = t.closest("[data-inst]");
  if (inst) { e.preventDefault(); if (!SNAP) go("sessions", `?inst=${encodeURIComponent(inst.dataset.inst)}`); return; }
  const row = t.closest("[data-run]");
  if (row && !t.closest("a")) { location.hash = `#/run/${encodeURIComponent(row.dataset.run)}`; return; }
  const exp = t.closest("[data-exp]");
  if (exp) { go(A.route.tab, `?n=${exp.dataset.exp}`); return; }
  const node = t.closest("[data-gsel]");
  if (node) {
    const n = Number(node.dataset.gsel);
    A.gr.sel = A.gr.sel === n && !node.closest(".eg-detail") ? null : n;
    draw();
    return;
  }
  // A click on empty space unpins the Graph view's row; its detail panel and controls do not.
  if (A.route.tab === "graph" && A.gr.sel != null && !t.closest(".eg-detail, a, button, input, select, summary")) { A.gr.sel = null; draw(); return; }
  const filter = t.closest("[data-filter]");
  if (filter) { A.filter = filter.dataset.filter; draw(); return; }
  const scope = t.closest("[data-scope]");
  if (scope) { A.usageScope = scope.dataset.scope; draw(); return; }
  if (t.closest("[data-toggle-model]")) { A.ev.showModel = !A.ev.showModel; A.ev.before = null; await loadTab(true); draw(); return; }
  const older = t.closest("[data-older]");
  if (older) { A.ev.before = older.dataset.older; await loadTab(true); draw(); window.scrollTo(0, 0); return; }
  if (t.closest("[data-newest]")) { A.ev.before = null; await loadTab(true); draw(); return; }
  const ev = t.closest("[data-event]");
  if (ev) {
    const seq = Number(ev.dataset.event), st = A.ev;
    if (st.open.delete(seq)) { draw(); return; }
    st.open.add(seq); draw();
    if (!st.details.has(seq)) { try { const r = await api(query("/api/event", {run: A.route.run, seq})); st.details.set(seq, JSON.stringify(r.event, null, 2)); } catch (err) { st.details.set(seq, err.message); } draw(); }
    return;
  }
  const pick = t.closest("[data-pick]");
  if (pick) { A.se.inst = pick.dataset.pick; A.se.docFor = null; draw(); await loadSession(true); await loadDoc(); return; }
  const pane = t.closest("[data-pane]");
  if (pane) { A.se.pane = pane.dataset.pane; draw(); await loadDoc(); return; }
  if (t.closest("[data-goprompt]")) { A.se.pane = "prompt"; draw(); await loadDoc(); return; }
  const goto = t.closest("[data-go]");
  if (goto) {
    const box = log(), el = box?.querySelector(A.se.ol.items[goto.dataset.go]?.sel);
    if (el) { box.scrollTop = el.offsetTop - 8; markHere(); }
    return;
  }
  const more = t.closest("[data-full]");
  if (more) {
    more.textContent = "Loading…";
    try {
      const r = await api(query("/api/full", {run: A.route.run, inst: A.se.inst, file: A.se.file, i: more.dataset.full, block: more.dataset.block}));
      if (!more.isConnected) return;
      const host = more.parentElement, keep = [...host.querySelectorAll(":scope > .ts, :scope > .hd")].map(n => n.outerHTML).join("");
      host.innerHTML = keep + esc(r.text);
    } catch (err) { more.textContent = "Could not load: " + err.message; }
  }
});
document.addEventListener("change", async e => {
  const opt = e.target.dataset?.opt;
  if (opt) {
    A.se[opt] = e.target.checked;
    if (opt === "outs") setOutputs(log(), e.target.checked);
    draw();
    if (opt === "outline") markHere();
    return;
  }
  if (e.target.matches("[data-path-role]")) {
    A.cfg.picks[e.target.dataset.pathRole] = e.target.value;
    if (SNAP) return;
    await loadPaths();
    draw();
  }
});
document.addEventListener("keydown", e => { if (e.key === "Escape" && A.route.exp) go(A.route.tab); });
addEventListener("hashchange", route);
let resizeTimer;
addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(draw, 150); });
if (!SNAP) setInterval(() => {
  if (document.hidden) return;
  // A finished run no longer changes, so it is not polled.
  if (A.route.run && A.summary?.ended) return;
  refresh(false);
}, 3000);
route();
