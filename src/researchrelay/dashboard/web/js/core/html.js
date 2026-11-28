// Templates escape by default; only the result of html`` counts as trusted.
class Safe { constructor(s) { this.s = s; } toString() { return this.s; } }
const unsafe = s => new Safe(String(s));
const part = v => v == null || v === false ? "" : v instanceof Safe ? v.s : Array.isArray(v) ? v.map(part).join("") : esc(v);
const html = (strings, ...vals) => new Safe(strings.reduce((out, s, i) => out + s + (i < vals.length ? part(vals[i]) : ""), ""));
