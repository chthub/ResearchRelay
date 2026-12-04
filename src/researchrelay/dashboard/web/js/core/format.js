const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmtScore = v => v == null ? "—" : Number(v).toFixed(2);
const fmtGain = v => v == null ? "—" : (v >= 0 ? "+" : "−") + Math.abs(Number(v)).toFixed(2);
const gainTone = v => v == null || Math.abs(v) < .005 ? "" : v > 0 ? "up" : "down";
const fmtNum = v => v == null ? "—" : Number(v).toLocaleString("en-US");
const fmtUsd = v => v == null ? "—" : "$" + Number(v).toFixed(2);
const fmtTok = n => n == null ? "—" : n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(n);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
// Studies and candidates share one numbering; number 0 is the fixed baseline.
const expLabel = (n, kind) => n === 0 ? "Baseline" : `${kind === "study" ? "Study" : "Experiment"} ${n}`;
// The scoring attempt a checked fact was computed from: the evaluator's "execution_31" reads "scoring run 31".
const fmtAttempt = a => /^\d+$/.test(String(a)) ? `attempt ${a}` : String(a).replace(/^execution_(\d+)$/, `${T.scoring_run} $1`);
// Several numbers in one phrase, grouped by kind: "Experiment 2, 4 and Study 1".
function expList(ns, kindOf) {
  const studies = ns.filter(n => n !== 0 && kindOf(n) === "study"), rest = ns.filter(n => n !== 0 && kindOf(n) !== "study");
  return [ns.includes(0) ? "Baseline" : "", rest.length ? `Experiment ${rest.join(", ")}` : "", studies.length ? `Study ${studies.join(", ")}` : ""].filter(Boolean).join(" and ");
}
const pct = (a, b) => b ? `${Math.round(a / b * 100)}%` : "—";
const clip = (s, n) => s.length > n ? s.slice(0, n - 1).trimEnd() + "…" : s;
function fmtDur(s) {
  if (s == null || !Number.isFinite(Number(s))) return "—";
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s / 86400), h = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60);
  if (d) return `${d}d ${h}h`;
  return h ? `${h}h ${m}m` : m ? `${m}m` : `${s}s`;
}
// GPU jobs are often shorter than a minute, so seconds stay visible up to an hour.
function fmtSpan(s) {
  if (s == null || !Number.isFinite(Number(s))) return "—";
  s = Math.max(0, Math.round(s));
  return s < 60 ? `${s}s` : s < 3600 ? `${Math.floor(s / 60)}m ${s % 60}s` : fmtDur(s);
}
function fmtClock(ts) { return ts ? new Date(ts * 1000).toLocaleTimeString("en-US", {hour12: false}) : "—"; }
function fmtDay(ts) { return ts ? new Date(ts * 1000).toLocaleString("en-US", {hour12: false, month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit"}) : "—"; }
function fmtAgo(s) { return s == null ? "—" : s < 60 ? `${Math.max(0, Math.round(s))}s ago` : fmtDur(s) + " ago"; }
