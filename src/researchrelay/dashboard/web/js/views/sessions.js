function sessionGroups(list) {
  const groups = new Map();
  const add = (key, name, order, i) => { if (!groups.has(key)) groups.set(key, {name, order, items: []}); groups.get(key).items.push(i); };
  for (const i of list) {
    if (i.role === "planner") add("planner", "Planner", -1, i);
    else if (i.role === "finish_reviewer") add("finish", "Finish review", 1e9, i);
    else if (i.experiment != null) add(`e${i.experiment}`, expLabel(i.experiment, i.kind), i.experiment, i);
    else add("other", "Other", 1e9 + 1, i);
  }
  return [...groups.values()].sort((a, b) => a.order - b.order);
}
function SessionsShell(list, st) {
  const pick = list.find(i => i.id === st.inst);
  return html`<div class="sess"><nav class="inst-list" aria-label="Role instances">${sessionGroups(list).map(g => html`<div class="inst-group">${g.name}</div>${g.items.map(i => html`<button class="inst ${i.id === st.inst ? "on" : ""}" data-key="i${i.id}" data-pick="${i.id}"><span class="sw" style="background:${unsafe(roleColor(i.role))}"></span>${T.roles[i.role] || i.role}${i.attempt ? ` · ${i.attempt} ${i.attempt === 1 ? "repair" : "repairs"}` : ""}<span class="tail">${i.active ? "in progress" : `${i.calls} replies`}</span></button>`)}`)}</nav>
    <div class="viewer">
      <div class="vhead"><h2>${pick ? `${T.roles[pick.role] || pick.role}${pick.experiment ? ` · ${expLabel(pick.experiment, pick.kind)}` : ""}` : "Choose a role on the left"}</h2><div class="seg">${[["log", "Session"], ["prompt", "System prompt"], ["tools", "Tool definitions"]].map(([k, v]) => html`<button class="btn ${st.pane === k ? "on" : ""}" data-pane="${k}">${v}</button>`)}</div></div>
      <div class="vtools" style="${st.pane === "log" ? "" : "display:none"}"><label><input type="checkbox" data-opt="outline" ${unsafe(st.outline ? "checked" : "")}>Outline</label><label><input type="checkbox" data-opt="think" ${unsafe(st.think ? "checked" : "")}>Thinking</label><label><input type="checkbox" data-opt="meta" ${unsafe(st.meta ? "checked" : "")}>Metadata</label><label><input type="checkbox" data-opt="outs" ${unsafe(st.outs ? "checked" : "")}>Expand outputs</label><label><input type="checkbox" data-opt="follow" ${unsafe(st.follow ? "checked" : "")}>Follow latest</label><span data-keep id="vStats"></span><span data-keep id="vSessionError" class="error" role="status"></span></div>
      <div class="logwrap ${st.outline ? "" : "no-outline"}" style="${st.pane === "log" ? "" : "display:none"}"><div class="log ${st.think ? "" : "hide-think"} ${st.meta ? "" : "hide-meta"}" id="log" data-keep></div><nav class="outline" id="outline" data-keep aria-label="Session outline"></nav></div>
      <div id="doc" data-keep style="${st.pane === "log" ? "display:none" : ""}"></div>
    </div></div>`;
}
const truncTail = (x, i, block) => x.full ? html`<span class="more" data-full="${i}" data-block="${block ?? ""}">Truncated; ${fmtNum(x.full)} characters in full, click to expand</span>` : "";
function renderArgs(text) {
  let obj; try { obj = JSON.parse(text); } catch { return text; }
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return text;
  return Object.entries(obj).map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v, null, 1)}`).join("\n");
}
// Tool family -> header colour (tokens --tool-*); names outside the map keep the neutral header.
const TOOL_KINDS = new Map([["bash", "shell"], ["read", "read"], ["grep", "read"], ["find", "read"], ["ls", "read"], ["write", "change"], ["edit", "change"], ["run_gpu", "gpu"], ["gpu_status", "gpu"], ["gpu_cancel", "gpu"], ["ask_planner", "ask"]]);
const toolKind = name => name === "respond" ? "respond" : TOOL_KINDS.has(name) ? `tk-${TOOL_KINDS.get(name)}` : "";
const callClass = name => `call ${toolKind(name)}`;
// A planner turn that ends without new experiments while others run: [the planner's sentence, if it wrote one].
const WaitNote = text => html`<div class="waitnote"><b>${T.planner_wait}</b>${text ? html`<p>${text}</p>` : ""}</div>`;
// respond carries what the role hands in, so its fields are shown as text rather than as JSON arguments.
function respondHtml(b, i, bi) {
  let fields = null, wait = false;
  // Empty arguments: Pi could not parse the call, and the rejection below quotes what the model sent.
  if (!b.full) try { const a = JSON.parse(b.text), r = a.response; fields = r && typeof r === "object" && !Array.isArray(r) ? Object.entries(r) : Object.keys(a).length ? null : []; wait = r?.stop === false && Array.isArray(r.experiments) && !r.experiments.length; } catch {}
  // An empty plan (stop false, no experiments) was how the planner waited before it could end a turn with text.
  const body = fields?.length === 0 ? "" : wait ? WaitNote() : fields ? html`<dl class="resp">${fields.map(([k, v]) => html`<dt>${k}</dt><dd class="${typeof v === "string" ? "" : "js"}">${typeof v === "string" ? v : JSON.stringify(v, null, 1)}</dd>`)}</dl>` : html`<div class="args">${b.full ? b.text : renderArgs(b.text)}${truncTail(b, i, bi)}</div>`;
  return html`<div class="call respond" data-call="${b.id}"><div class="h">respond<span class="sub">Response to the host</span></div>${body}<div class="res pending">Waiting for the host…</div></div>`;
}
function entryHtml(e) {
  const ts = e.ts ? html`<span class="ts">${fmtClock(e.ts)}</span>` : "";
  switch (e.k) {
    case "meta": return html`<div class="meta">${ts}${e.text}</div>`;
    case "mcall": return "";
    case "system": return html`<div class="sys" data-goprompt>${ts}System prompt; click to view</div>`;
    case "user": { const src = T.host[e.src] ? e.src : "request"; return html`<div class="user ${src}" data-i="${e.i}"><span class="hd">${ts}${T.host[src][0]}</span>${e.text}${truncTail(e, e.i)}</div>`; }
    case "notice": return html`<div class="notice"><span class="hd">${ts}${e.ctype === "harness_gpu_completion" ? "GPU job notice" : e.ctype || "Notice"}</span>${e.text}${truncTail(e, e.i)}</div>`;
    case "compaction": return html`<div class="compaction"><span class="hd">${ts}Compaction summary</span>${e.text}${truncTail(e, e.i)}</div>`;
    case "custom": return html`<div class="meta">${ts}${e.ctype} ${e.text}${truncTail(e, e.i)}</div>`;
    case "result": return "";
    case "assistant": {
      const parts = e.blocks.map((b, bi) => b.t === "thinking" ? html`<div class="think">${b.text}${truncTail(b, e.i, bi)}</div>` : b.t === "text" ? (e.wait ? html`<div class="call respond wait" data-i="${e.i}"><div class="h">Turn ended with text<span class="sub">The host took it as a wait</span></div>${WaitNote(b.text)}</div>` : html`<div class="say">${b.text}${truncTail(b, e.i, bi)}</div>`) : b.name === "respond" ? respondHtml(b, e.i, bi) : html`<div class="${callClass(b.name)}" data-call="${b.id}"><div class="h">${b.name}</div><div class="args">${b.full ? b.text : renderArgs(b.text)}${truncTail(b, e.i, bi)}</div><div class="res pending">Waiting for result…</div></div>`);
      const t = e.tok || {};
      return html`${parts}${e.error ? html`<div class="error">Model error: ${e.error}</div>` : ""}<div class="foot">${ts}<span>${e.model || ""}</span><span>in ${fmtNum(t.in)} · out ${fmtNum(t.out)}${t.cache ? ` · cached ${fmtNum(t.cache)}` : ""}</span>${e.ms ? html`<span>${(e.ms / 1000).toFixed(1)} s</span>` : ""}</div>`;
    }
  }
  return html`<div class="meta">${ts}${e.k}</div>`;
}
// A tool result is a <details>, collapsed unless "Expand outputs" is on. The summary row names the outcome, previews one line
// (the first line with content; for a failure the last line, where shells put the exit status) and gives the size.
function resultHtml(e, open) {
  // The host's reply to respond. Received only means the host took the response and the turn ended, not that the content
  // was approved (older sessions say "Accepted."); a note beyond that is shown. Not received gives the reason and the role retries.
  if (e.name === "respond") {
    if (e.err) return html`<div class="res verdict rej"><span class="lb">Not received</span>${e.text}${truncTail(e, e.i)}</div>`;
    const note = /^(Received|Accepted)\.?$/.test((e.text || "").trim()) ? "" : e.text;
    return html`<div class="res verdict acc"><span class="lb">Received</span>${note}${truncTail(e, e.i)}</div>`;
  }
  const text = e.text || "";
  if (!text && !e.err) return html`<div class="res none">(empty)</div>`;
  const lines = text.split("\n"), filled = lines.map(l => l.trim()).filter(Boolean);
  const preview = (e.err ? filled.at(-1) : filled.find(l => /[\p{L}\p{N}]/u.test(l)) || filled[0]) || "";
  const size = e.full ? `${fmtNum(e.full)} chars` : lines.length > 1 ? `${fmtNum(lines.length)} lines` : "";
  return html`<details class="res ${e.err ? "err" : ""}" ${unsafe(open ? "open" : "")}><summary><span class="lb">${e.err ? "Failed" : "Output"}</span><span class="pv">${preview}</span>${size ? html`<span class="ln">${size}</span>` : ""}</summary><div class="out">${text || "(empty)"}${truncTail(e, e.i)}</div></details>`;
}
// The log keeps its own nodes (data-keep), so the outputs already shown are opened or closed here; later ones follow the option.
// The first log item in view keeps its place on screen; the browser's scroll anchoring does not hold it through this change.
function setOutputs(log, open) {
  if (!log) return;
  const top = log.getBoundingClientRect().top, anchor = [...log.children].find(c => c.getBoundingClientRect().bottom > top);
  const y = anchor?.getBoundingClientRect().top;
  log.querySelectorAll("details.res").forEach(d => { d.open = open; });
  if (anchor) log.scrollTop += anchor.getBoundingClientRect().top - y;
}
function attachResult(log, e, open) {
  const box = log.querySelector(`[data-call="${CSS.escape(e.call || "")}"] > .res`);
  if (box) box.outerHTML = resultHtml(e, box.open ?? open);
  else log.insertAdjacentHTML("beforeend", html`<div class="${callClass(e.name)}"><div class="h">${e.name}</div>${resultHtml(e, open)}</div>`);
}
// Outline: one line per host message and tool call, with codemode's own calls indented under it; built as entries arrive.
function outlineAdd(ol, entries) {
  for (const e of entries) {
    if (e.k === "user") ol.items.push({kind: T.host[e.src] ? e.src : "request", hint: e.hint || "", sel: `[data-i="${e.i}"]`});
    else if (e.k === "assistant") for (const b of e.blocks) {
      if (e.wait && b.t === "text") { ol.items.push({kind: "wait", hint: b.text.split("\n")[0].slice(0, 80), sel: `[data-i="${e.i}"]`}); continue; }
      if (b.t !== "call") continue;
      const item = {kind: "call", name: b.name, hint: b.hint || "", sel: `[data-call="${CSS.escape(b.id || "")}"]`};
      ol.items.push(item); ol.calls.set(b.id, item);
    } else if (e.k === "result") {
      const item = ol.calls.get(e.call);
      if (item) Object.assign(item, {done: true, err: e.err, subs: e.calls});
    }
  }
}
function OutlineHtml(ol) {
  const line = (n, cls, name, hint) => html`<button class="ol ${cls}" data-go="${n}" title="${name} · ${hint}"><span class="nm">${name}</span><span class="hn">${hint}</span></button>`;
  return html`${ol.items.map((it, n) => it.kind === "wait" ? line(n, "respond", "wait", it.hint) : it.kind !== "call" ? line(n, `host ${it.kind}`, T.host[it.kind][1], it.hint)
    : html`${line(n, `${toolKind(it.name)} ${it.err ? "err" : it.done && it.name === "respond" ? "acc" : ""}`, it.name, it.hint)}${(it.subs || []).map(s => line(n, `sub ${toolKind(s.name)} ${s.err ? "err" : ""}`, s.name, s.hint))}`)}`;
}
function DocPane(r, pane) {
  const first = t => String(t || "").split("\n").find(l => l.trim())?.slice(0, 140) || "";
  if (pane === "tools") return r.tools.length ? html`<p class="viewnote">${r.tools.length} tools, taken from the session record.</p>${r.tools.map(t => html`<details class="sec"><summary><span class="nm">${t.name}</span><span class="ds">${first(t.description)}</span></summary><pre class="code">${t.description || ""}\n\n${JSON.stringify(t.parameters, null, 1)}</pre></details>`)}` : Empty("No tool definitions", "The session has not recorded its tools yet.");
  if (!r.sections.length) return r.prompt_md ? html`<p class="viewnote">The session has not recorded a system prompt yet; below is the role prompt the host wrote.</p><pre class="code">${r.prompt_md}</pre>` : Empty("No system prompt", "The session has not started yet.");
  return html`<p class="viewnote">These are the stored sections. The harness-bridge extension replaces Pi’s preamble before sending the prompt.</p>${r.sections.map(s => html`<details class="sec" ${unsafe(s.name === "addendum" ? "open" : "")}><summary><span class="nm">${s.name}</span><span class="ds">${first(s.text)}</span><span class="ln">${fmtNum(s.text.length)} chars</span></summary><pre class="code">${s.text}</pre></details>`)}`;
}
