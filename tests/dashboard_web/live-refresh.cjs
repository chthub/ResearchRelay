const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const js = path.join(__dirname, "../../src/researchrelay/dashboard/web/js");
const tick = () => new Promise(resolve => setImmediate(resolve));

async function page() {
  const pending = [];
  const box = {
    parts: [], scrollTop: 25, scrollHeight: 200, clientHeight: 100,
    insertAdjacentHTML(_where, html) { if (html) this.parts.push(String(html)); },
    set innerHTML(html) { this.parts = html ? [String(html)] : []; this.result = null; },
    querySelector() { return this.result; },
  };
  function result(open) {
    return {open, set outerHTML(html) { box.result = result(/\bopen\s*>/.test(html)); }};
  }
  const error = {textContent: ""};
  const root = {querySelector: sel => ({"#log": box, "#vSessionError": error})[sel] || null};
  const ctx = vm.createContext({
    document: {querySelector: sel => ({"#app": root, "#drawer": {}})[sel],
      documentElement: {removeAttribute() {}}, addEventListener() {}},
    location: {hash: ""}, URLSearchParams, CSS: {escape: String},
    T: {tabs: {sessions: "Sessions"}, roles: {}, gpu_state: {}, events: {worker_start: "Worker started"},
      host: {request: ["Host request", "Request"]}},
    LIVE_STATES: new Set(), addEventListener() {}, setInterval() {},
    ResizeObserver: class {}, morph() {}, RunsView() {},
    request: url => url === "/api/runs" ? Promise.resolve([]) : new Promise((resolve, reject) => {
      pending.push({url, resolve, reject});
    }),
  });
  const run = code => vm.runInContext(code, ctx);
  for (const file of ["core/format.js", "core/html.js", "core/api.js", "views/sessions.js",
    "views/overview.js", "views/experiments.js", "views/usage.js", "ui/gantt.js"]) {
    run(fs.readFileSync(path.join(js, file), "utf8"));
  }
  run("api = request;");
  run(fs.readFileSync(path.join(js, "app.js"), "utf8"));
  await tick();
  run(`draw = () => {};
    A.route = {run: "live", tab: "sessions"};
    A.se.inst = "worker"; A.se.file = "worker.jsonl"; A.se.next = 7;`);
  return {run, pending, box, result, error};
}

const reply = entries => ({files: ["worker.jsonl"], file: "worker.jsonl", entries, next: 7 + entries.length});

test("overlapping refreshes append once and preserve manually opened results", async () => {
  const {run, pending, box, result} = await page();
  box.result = result(false);
  const first = run("refresh(false)"), second = run("refresh(false)");
  for (const p of pending.splice(0)) p.resolve({name: "live"});
  await tick();
  for (const p of pending.splice(0)) p.resolve({instances: []});
  await tick();
  const responses = pending.splice(0);
  const payload = reply([{k: "user", text: "new message"},
    {k: "result", call: "call-1", text: "output"}]);
  responses.shift().resolve(payload);
  await tick();
  box.result.open = true;
  for (const p of responses) p.resolve(payload);
  await Promise.all([first, second]);
  assert.equal(box.parts.length, 1);
  assert.equal(box.result.open, true);
  assert.equal(run("A.se.next"), 9);
});

test("a failed session fetch leaves history, expanded output, and cursor intact", async () => {
  const {run, pending, box, result, error} = await page();
  box.parts.push("old history");
  const opened = box.result = result(true);
  const failed = run("loadSession(false)");
  pending.shift().reject(new Error("read failed"));
  await failed;
  assert.deepEqual(box.parts, ["old history"]);
  assert.equal(box.result, opened);
  assert.equal(box.scrollTop, 25);
  assert.equal(run("A.se.next"), 7);
  assert.equal(error.textContent, "read failed");
  const retried = run("loadSession(false)");
  const req = pending.shift();
  assert.match(req.url, /[?&]from=7(?:&|$)/);
  req.resolve(reply([{k: "user", text: "new message"}]));
  await retried;
  assert.equal(error.textContent, "");
  assert.equal(box.parts[0], "old history");
  assert.match(box.parts[1], /new message/);
});

test("obsolete route and session responses leave the current view unchanged", async () => {
  const {run, pending, box} = await page();
  const oldTab = run("loadTab(false)"), oldSession = run("loadSession(false)");
  const [tab, session] = pending.splice(0);
  run(`A.route = {run: "live", segment: true, tab: "timeline"}; A.se.next = 0;`);
  const newTab = run("loadTab(false)");
  pending.shift().resolve({instances: [], server_time: 100});
  await newTab;
  tab.resolve({instances: ["obsolete"]});
  session.resolve(reply([{k: "user", text: "obsolete"}]));
  await Promise.all([oldTab, oldSession]);
  assert.equal(run("A.tabData.server_time"), 100);
  assert.equal(run("A.se.next"), 0);
  assert.deepEqual(box.parts, []);
});

test("the overview and filters agree with evaluator-based baseline comparisons", async () => {
  const {run} = await page();
  run(`const rows = [{gain: -.001, baseline_relation: 1}, {gain: -1, baseline_relation: 0}];`);
  assert.equal(run(`rows.filter(EXP_FILTERS.find(([key]) => key === "up")[2]).length`), 1);
  assert.equal(run(`rows.filter(EXP_FILTERS.find(([key]) => key === "down")[2]).length`), 0);
  const text = run(`runDetail({health: {}, budget: {model_calls: {}}, result: {}, clock: {},
    attention: [{code: "above_baseline", value: 1, of: 2}], experiments: rows})`);
  assert.match(text, /2 experiments completed, 1 above baseline/);
});

test("baseline delivery repair activity is not labeled as experiment zero", async () => {
  const {run} = await page();
  assert.equal(run(`recentItem({n: 0, kind: "worker_start"}, 0).title`), "Worker started");
  assert.match(run(`String(usageRows({0: {requests: 1}}, "Experiment"))`), />Baseline<\/td>/);
});

test("an interrupted GPU bar ends at the last observation", async () => {
  const {run} = await page();
  const mark = run(`String(gpuParts([{id: "abc", state: "unknown", experiment: 1,
    submitted: 10, started: 20, partial_until: 30, queued_s: 10, run_s: 10}],
    {lo: 0, hi: 100, now: 100}, true, n => n + "%").marks[0])`);
  assert.match(mark, /calc\(30% - 20%\)/);
  assert.match(mark, /partial/i);
});

test("the score panel only renders finite numeric targets", () => {
  const ctx = vm.createContext({
    document: {createElement: () => ({})},
    GANTT_WIDTH: 1,
    fmtScore: String,
    ganttScale: () => ({frac: () => 0, now: 0, scale: {gaps: []}}),
  });
  vm.runInContext(fs.readFileSync(path.join(js, "ui/chart.js"), "utf8"), ctx);
  const track = {clientWidth: 600, getBoundingClientRect: () => ({left: 20})};
  const body = {
    getBoundingClientRect: () => ({left: 0}),
    querySelector: sel => sel === ".g-track" ? track : null,
  };
  const pane = {parentElement: body, style: {}, append() {}};
  const summary = {result: {baseline: 40, target: {score: "unavailable"}}, experiments: []};
  const timeline = {experiments: []};
  ctx.renderScorePanel(pane, summary, timeline);
  assert.doesNotMatch(pane.innerHTML, /unavailable|target /);
  summary.result.target.score = 50;
  ctx.renderScorePanel(pane, summary, timeline);
  assert.match(pane.innerHTML, /target 50/);
});

test("a failed instance-list refresh leaves the previous tab data available", async () => {
  const {run, pending} = await page();
  run("A.tabData = {instances: [{id: 'worker'}]};");
  const update = run("loadTab(false)");
  pending.shift().reject(new Error("instances unavailable"));
  await update;
  assert.equal(run("A.tabData.instances?.[0].id"), "worker");
});

test("the outline lists host messages and calls, codemode's own calls, and the respond verdict", async () => {
  const {run} = await page();
  run(`T.host = {request: ["Host request", "Request"], question: ["Question from a worker", "Question"], reminder: ["Host reminder", "Reminder"]};
    var ol = {items: [], calls: new Map()};
    outlineAdd(ol, [{k: "user", i: 1, src: "question", hint: "Which seed?"},
      {k: "assistant", blocks: [{t: "call", id: "a", name: "codemode", hint: "await tools.bash"}]},
      {k: "result", call: "a", err: false, calls: [{name: "bash", hint: "ls", err: true}]},
      {k: "assistant", blocks: [{t: "call", id: "b", name: "respond", hint: "answer"}]},
      {k: "result", call: "b", err: true},
      {k: "user", i: 5, src: "reminder", hint: "Your turn ended"},
      {k: "assistant", blocks: [{t: "call", id: "c", name: "respond", hint: "answer"}]},
      {k: "result", call: "c", err: false}]);`);
  const out = run("String(OutlineHtml(ol))");
  const lines = out.match(/<button class="[^"]*"/g).map(s => s.slice(15, -1).replace(/\s+/g, " ").trim());
  assert.deepEqual(lines, ["ol host question", "ol", "ol sub tk-shell err", "ol respond err", "ol host reminder", "ol respond acc"]);
  assert.match(out, /data-go="1"[^>]*><span class="nm">codemode/);
  assert.equal(run(`ol.items[0].sel`), '[data-i="1"]');
  const verdict = run(`String(resultHtml({name: "respond", err: true, text: "Missing field"}, false))`);
  assert.match(verdict, /Not received<\/span>Missing field/);
});
