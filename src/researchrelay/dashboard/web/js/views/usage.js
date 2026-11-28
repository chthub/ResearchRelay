function usageRows(groups, name) {
  const rate = r => r.cache_hit_rate == null ? "—" : (r.cache_hit_rate * 100).toFixed(1) + "%";
  return html`<div class="tablewrap" style="margin-top:0"><table><thead><tr><th>${name}</th><th class="r">API-equivalent</th><th class="r">Requests</th><th class="r">Failed</th><th class="r hide-s">Input</th><th class="r hide-s">Output</th><th class="r hide-s">Cache hits</th></tr></thead><tbody>${Object.entries(groups).map(([k, r]) => html`<tr><td class="mono" style="overflow-wrap:anywhere">${T.roles[k] || (/^\d+$/.test(k) ? `Experiment ${k}` : k === "unassigned" ? "Not in an experiment" : k)}</td><td class="r">${fmtUsd(r.cost_usd?.total)}</td><td class="r">${fmtNum(r.requests)}</td><td class="r">${r.failed || "—"}</td><td class="r hide-s">${fmtTok(r.tokens?.input)}</td><td class="r hide-s">${fmtTok(r.tokens?.output)}</td><td class="r hide-s">${rate(r)}</td></tr>`)}</tbody></table></div>`;
}
function UsageView(u, scope) {
  const data = u[scope] || u.current, t = data.totals;
  const covered = t.cost_requests != null && t.requests ? `${fmtNum(t.cost_requests)} / ${fmtNum(t.requests)} requests priced` : "";
  return html`${u.sources ? html`<div class="chips"><button class="btn ${scope === "current" ? "on" : ""}" data-scope="current">Latest segment</button><button class="btn ${scope !== "current" ? "on" : ""}" data-scope="including_sources">Whole resume chain (${u.sources + 1} segments)</button></div>` : ""}
    <section class="stats" style="grid-template-columns:repeat(auto-fit,minmax(150px,1fr))">${[{k: "API-equivalent cost", v: fmtUsd(t.cost_usd?.total), s: covered, big: true}, {k: "Requests", v: fmtNum(t.requests), s: `${fmtNum(t.success)} succeeded, ${fmtNum(t.failed)} failed`}, {k: "Input tokens", v: fmtTok(t.tokens?.input), s: ""}, {k: "Output tokens", v: fmtTok(t.tokens?.output), s: ""}, {k: "Cache hit rate", v: t.cache_hit_rate == null ? "—" : (t.cache_hit_rate * 100).toFixed(1) + "%", s: "cache reads as a share of input"}].map(Stat)}</section>
    <p class="viewnote">API-equivalent cost uses public list prices; it is not what the subscription actually billed.</p>
    <h2>By role</h2>${usageRows(data.by_role, "Role")}
    <h2>By model</h2>${usageRows(data.by_model, "Model")}
    <h2>By experiment</h2>${usageRows(data.by_experiment, "Experiment")}
    <h2>Role instances</h2><div class="tablewrap" style="margin-top:0"><table><thead><tr><th>Instance</th><th class="r">Model replies</th><th class="r hide-s">Context</th><th class="r">Errors</th><th class="hide-s">Tool calls</th></tr></thead><tbody>${u.instances.map(i => html`<tr class="link" data-inst="${i.id}"><td class="mono nowrap">${i.id}</td><td class="r">${fmtNum(i.calls)}</td><td class="r hide-s">${fmtTok(i.context_tokens)}</td><td class="r">${i.errors || "—"}</td><td class="hide-s mini">${Object.entries(i.tools || {}).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([k, v]) => `${k} ${v}`).join("  ")}</td></tr>`)}</tbody></table></div>`;
}
