function compactionText(c, windowSize) {
  if (!c || !Object.keys(c).length) return "not recorded";
  if (c.enabled === false) return "off";
  const reserve = c.reserveTokens, keep = c.keepRecentTokens;
  return [Number.isFinite(reserve) && Number.isFinite(windowSize) ? `compacts above ${fmtTok(windowSize - reserve)}` : "on", Number.isFinite(keep) ? `keeps the last ~${fmtTok(keep)}` : ""].filter(Boolean).join(", ");
}
function pathTreeLines(paths) {
  const root = {children: new Map()};
  for (const item of paths || []) {
    let node = root;
    for (const part of item.target.split("/").filter(Boolean)) {
      if (!node.children.has(part)) node.children.set(part, {children: new Map()});
      node = node.children.get(part);
    }
    node.item = item;
  }
  const lines = [];
  const walk = (node, prefix) => {
    const kids = [...node.children];
    kids.forEach(([name, child], i) => {
      while (!child.item && child.children.size === 1) { const [p, next] = [...child.children][0]; name += "/" + p; child = next; }
      const last = i === kids.length - 1, it = child.item;
      lines.push(html`<div><span class="b">${prefix + (last ? "└── " : "├── ")}</span>${name}${it ? html` <span class="${it.mode === "rw" ? "rw" : "h"}">${it.mode === "rw" ? "read-write" : "read-only"}</span>${it.source ? html` <span class="h">← ${it.source}</span>` : ""}` : ""}</div>`);
      walk(child, prefix + (last ? "    " : "│   "));
    });
  };
  walk(root, "");
  return lines;
}
function PathBox(title, aside, paths, extra) {
  return html`<section class="pathbox"><header><b>${title}</b><span class="mini">${paths.length} paths${aside ? ` · ${aside}` : ""}</span>${extra || ""}</header>${paths.length ? html`<div class="tree">${pathTreeLines(paths)}</div>` : html`<div class="mini" style="padding:8px 12px">No paths specific to this role</div>`}</section>`;
}
function PathsView(p) {
  if (!p) return html`<div class="empty">Loading…</div>`;
  if (!p.roles.length) return html`<p class="viewnote">No role has started yet.</p>`;
  const reconstructed = p.roles.some(r => r.path_source !== "recorded");
  return html`<p class="viewnote">${reconstructed ? "This run did not save complete mount records; some paths are reconstructed from the configuration." : "From each role's actual launch record."}</p>
    ${p.shared.length ? PathBox("Shared by all roles", "the same files", p.shared) : ""}
    ${p.own?.length ? PathBox("One copy per role", "same path, role-specific contents; <instance> stands for the role's directory", p.own) : ""}
    <div class="pathgrid">${p.roles.map(r => PathBox(`${T.roles[r.role] || r.role} only`, "", r.paths, r.instances.length > 1 ? html`<select class="btn" data-path-role="${r.role}" aria-label="Choose instance">${r.instances.map(i => unsafe(`<option value="${esc(i)}" ${i === r.instance ? "selected" : ""}>${esc(i)}</option>`))}</select>` : ""))}</div>`;
}
function ConfigView(c, st) {
  const roles = Object.keys(c.roles);
  const row = (name, f) => html`<tr><td>${name}</td>${roles.map(r => html`<td>${f(c.roles[r], r)}</td>`)}</tr>`;
  const list = v => v?.length ? v.join(", ") : "none";
  const limits = [["Experiment slots", c.limits.candidates], ["Model call limit", fmtNum(c.limits.model_calls)], ["Time limit", fmtDur(c.limits.seconds)], ["Parallel experiments", c.limits.max_workers], ...(c.limits.planner_mode ? [["Planner mode", c.limits.planner_mode]] : []), ["Max repairs per experiment", c.limits.max_worker_retries], ["Total CPUs", c.limits.cpus], ["Baseline", c.baseline || "none"], ...c.references.map(r => [r.label, r.error ? html`<span class="t-warn" style="color:var(--tone)">${r.error}</span>` : fmtScore(r.value)])];
  return html`<h2>Run</h2><table class="kvtable"><tbody>${limits.map(([k, v]) => html`<tr><td>${k}</td><td>${v ?? "not recorded"}</td></tr>`)}</tbody></table>
    ${roles.length ? html`<h2>Roles</h2><div class="tablewrap" style="margin-top:0"><table class="kvtable"><thead><tr><th>Setting</th>${roles.map(r => html`<th>${T.roles[r] || r}</th>`)}</tr></thead><tbody>
      ${row("Model", v => [v.provider, v.model].filter(Boolean).join("/") || "not recorded")}${row("Model used in sessions", (v, r) => (c.actual[r] || []).join(" / ") || "no sessions yet")}${row("Thinking level", v => v.thinking ?? "not recorded")}${row("Context window", v => fmtTok(v.context_window))}${row("Compaction", v => compactionText(v.compaction, v.context_window))}${row("Tools", v => list(v.tools))}${row("Extensions", v => list(v.extensions))}${row("skills", v => list(v.skills))}${row("Network", v => ({logged_proxy: "logged proxy", isolated: "isolated"})[v.network] || v.network || "not recorded")}
    </tbody></table></div>` : ""}
    <h2>Paths visible to each role</h2>${PathsView(st.paths)}`;
}
