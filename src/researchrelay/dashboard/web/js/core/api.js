// The live page uses HTTP with ETags to skip unchanged data; a snapshot reads embedded JSON, and views need not tell them apart.
const SNAP = (() => { const el = document.querySelector("#snapshot"); return el ? JSON.parse(el.textContent) : null; })();
const etags = new Map();
function snapshotApi(path) {
  const url = new URL(path, "http://snapshot/"), q = url.searchParams, run = SNAP.detail[q.get("run")];
  if (url.pathname === "/api/runs") return SNAP.runs;
  if (!run) throw new Error("This run is not in the snapshot");
  const map = {"/api/run/summary": run.summary, "/api/run/timeline": run.timeline, "/api/run/config": run.config, "/api/run/usage": run.usage, "/api/run/paths": run.paths, "/api/run/graph": run.graph};
  if (map[url.pathname]) return map[url.pathname];
  if (url.pathname === "/api/run/experiment") return run.experiments[q.get("n")];
  throw new Error("The snapshot does not include this part; open the live page to see it.");
}
async function api(path) {
  if (SNAP) return snapshotApi(path);
  const known = etags.get(path);
  const r = await fetch(path, {cache: "no-store", headers: known ? {"If-None-Match": known.etag} : {}});
  if (r.status === 304) return known.value;
  const value = await r.json();
  if (!r.ok) throw new Error(value.error || r.statusText);
  const etag = r.headers.get("ETag");
  if (etag) etags.set(path, {etag, value});
  return value;
}
const query = (path, params) => path + "?" + new URLSearchParams({...params, ...(params.run && A.route.segment ? {segment: "1"} : {})});
