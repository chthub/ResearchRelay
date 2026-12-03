// Experiment graph from the closeout file. Columns are method families in order of first use; rows follow
// experiment numbers, so reading down follows the run. A parent and its children in one column are joined by
// a bus left of the cards; every other edge runs through the gaps between rows and the channels between
// columns, so no line crosses a card.
const EG = {W: 232, pad: 10, bus: 10, chan: 8, gapMin: 22, track: 7, band: 40, top: 8, side: 8, methodLines: 3, versusLines: 2};
const EG_REL = ["study_to_candidate", "transfer", "starts_from", "finding", "member", "recipe"];
const EG_DASH = {study_to_candidate: "7 3", transfer: "2 3", starts_from: "9 3 2 3", finding: "1 4", member: "5 4", recipe: "12 4"};
const EG_CJK = /[⺀-鿿豈-﫿︰-﹏＀-￯　-〿]/;
const EG_CLOSE = /^[，。、；：！？）」』》〉,.;:!?)\]]$/;

// Greedy line breaking: CJK characters break anywhere, other words only at spaces unless too long for a line.
function egWrap(text, width, size, measure, max, weight = 400) {
  const tokens = String(text).match(/[⺀-鿿豈-﫿︰-﹏＀-￯　-〿]|\s+|[^\s⺀-鿿豈-﫿︰-﹏＀-￯　-〿]+/g) || [];
  const fits = s => measure(s, size, weight) <= width, lines = [];
  let cur = "";
  for (const tok of tokens) {
    if (/^\s+$/.test(tok)) { if (cur) cur += " "; continue; }
    if (fits(cur + tok)) { cur += tok; continue; }
    if (EG_CLOSE.test(tok) && cur.trim().length > 1) {  // keep closing punctuation off the start of a line
      lines.push(cur.slice(0, -1).trimEnd()); cur = cur.slice(-1) + tok; continue;
    }
    if (cur.trim()) lines.push(cur.trimEnd());
    cur = "";
    for (const ch of tok) { if (cur && !fits(cur + ch)) { lines.push(cur); cur = ""; } cur += ch; }
  }
  if (cur.trim()) lines.push(cur.trimEnd());
  if (lines.length <= max) return {lines, cut: false};
  let last = lines[max - 1];
  while (last && !fits(last + "…")) last = last.slice(0, -1);
  return {lines: [...lines.slice(0, max - 1), last.trimEnd() + "…"], cut: true};
}

const egScore = v => v == null ? "—" : (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);
const egSigned = v => v == null ? "" : (v < 0 ? "−" : "+") + Math.abs(v).toFixed(2);

// Card content as positioned pieces relative to the card's top left; text widths are kept for checking.
function egCard(e, g, measure) {
  const inner = EG.W - 2 * EG.pad, items = [], at = {y: EG.pad};
  const text = (x, y, s, size, cls, weight = 400, anchor = "start") => items.push({t: "text", x, y, s, size, cls, weight, anchor, w: measure(s, size, weight)});
  // Header: kind mark, number and kind; parent on the right.
  const head = at.y + 13;
  items.push({t: "kind", x: EG.pad, y: head - 9, kind: e.kind});
  const num = String(e.number), kind = T.kind[e.kind] || e.kind;
  text(EG.pad + 14, head, num, 13, "eg-strong", 600);
  text(EG.pad + 14 + measure(num, 13, 600) + 5, head, kind, 12, "eg-mid");
  text(EG.W - EG.pad, head, e.parent ? `parent ${e.parent}` : "from baseline", 12, "eg-dim", 400, "end");
  at.y += 20;
  const badges = [e.number === g.selected ? ["Selected", "sel"] : null, e.number === g.best ? ["Best score", "best"] : null].filter(Boolean);
  if (badges.length) {
    let x = EG.pad;
    for (const [label, cls] of badges) {
      const w = measure(label, 11, 600) + 12;
      items.push({t: "badge", x, y: at.y, w, h: 17, s: label, cls, tw: measure(label, 11, 600)});
      x += w + 6;
    }
    at.y += 22;
  }
  const method = e.method ? egWrap(e.method, inner, 13, measure, EG.methodLines) : {lines: [], cut: false};
  method.lines.forEach(line => { text(EG.pad, at.y + 13, line, 13, "eg-ink"); at.y += 18; });
  if (e.versus) {
    at.y += 2;
    const vs = egWrap("↳ " + e.versus, inner, 12, measure, EG.versusLines);
    vs.lines.forEach(line => { text(EG.pad, at.y + 12, line, 12, "eg-dim"); at.y += 16; });
  }
  at.y += 4;
  // Outcome: pieces flow left to right and wrap; the review status sits at the right end.
  const pieces = [];
  if (e.kind === "study") {
    if (e.conclusion) pieces.push({icon: e.conclusion}, {s: T.conclusion[e.conclusion], size: 12, cls: "eg-mid", weight: 600});
    else pieces.push({s: "no conclusion", size: 12, cls: "eg-dim"});
  } else {
    pieces.push({s: e.score == null ? "no score" : egScore(e.score), size: 13, cls: e.score == null ? "eg-dim" : "eg-strong", weight: 600});
    if (e.control) pieces.push({icon: e.control}, {s: T.control[e.control] + (e.control_gain == null ? "" : " " + egSigned(e.control_gain)), size: 12, cls: "eg-mid"});
  }
  let x = EG.pad, base = at.y + 13;
  for (const p of pieces) {
    const w = p.icon ? 10 : measure(p.s, p.size, p.weight || 400), gap = x === EG.pad ? 0 : p.icon ? 8 : 4;
    if (x + gap + w > EG.W - EG.pad && x > EG.pad) { x = EG.pad; base += 18; } else x += gap;
    if (p.icon) items.push({t: "icon", x, y: base - 9, name: p.icon});
    else text(x, base, p.s, p.size, p.cls, p.weight || 400);
    x += w;
  }
  if (e.status) {
    const s = T.review_status[e.status] || e.status, w = measure(s, 11, 400);
    if (x + 10 + w > EG.W - EG.pad) base += 17;
    text(EG.W - EG.pad, base, s, 11, "eg-dim", 400, "end");
  }
  return {items, h: base + 5 + EG.pad, cut: method.cut};
}

// Interval colouring: each item gets the lowest track whose last interval ended before it starts.
function egTracks(list, lo, hi, gap = 0) {
  const ends = [];
  for (const it of list.slice().sort((a, b) => lo(a) - lo(b) || hi(a) - hi(b))) {
    let t = ends.findIndex(end => end + gap < lo(it));
    if (t < 0) t = ends.push(-Infinity) - 1;
    ends[t] = hi(it);
    it.track = t;
  }
  return ends.length;
}

function lineageLayout(g, measure) {
  const exps = g.experiments.slice().sort((a, b) => a.number - b.number), by = new Map(exps.map(e => [e.number, e]));
  const lanes = [];
  for (const e of exps) if (!lanes.includes(e.family || "")) lanes.push(e.family || "");
  const laneOf = e => lanes.indexOf(e.family || "");
  const rels = g.relations.flatMap(r => r.to.map(to => ({from: r.from, to, type: r.type, note: r.note})));
  // Rows: never earlier than the previous experiment, below the parent, the sources of its relations and the column's last card.
  const row = new Map(), last = new Map();
  let prev = 1;
  for (const e of exps) {
    let r = Math.max(prev, (last.get(laneOf(e)) ?? 0) + 1);
    if (e.parent && row.has(e.parent)) r = Math.max(r, row.get(e.parent) + 1);
    for (const rel of rels) if (rel.to === e.number && row.has(rel.from)) r = Math.max(r, row.get(rel.from) + 1);
    row.set(e.number, r); last.set(laneOf(e), r); prev = r;
  }
  const R = Math.max(1, prev);
  const cards = new Map(exps.map(e => [e.number, {e, lane: laneOf(e), row: row.get(e.number), ...egCard(e, g, measure)}]));
  const rowH = Array(R + 2).fill(0);
  for (const c of cards.values()) rowH[c.row] = Math.max(rowH[c.row], c.h);
  // The selected experiment's parent chain.
  const chain = new Set();
  for (let n = g.selected; n && by.has(n); n = by.get(n).parent) chain.add(n);
  // Buses: one per parent per column; cross-column parent edges are routed like relations.
  const buses = lanes.map(() => new Map()), routed = [];
  for (const e of exps) {
    const p = e.parent ? cards.get(e.parent) : null, c = cards.get(e.number);
    if (p && p.lane !== c.lane) { routed.push({from: e.parent, to: e.number, formal: true, chain: chain.has(e.number)}); continue; }
    const m = buses[c.lane];
    if (!m.has(e.parent)) m.set(e.parent, {parent: e.parent, start: p ? p.row : 0, end: 0, kids: []});
    const b = m.get(e.parent);
    b.kids.push(c); b.end = Math.max(b.end, c.row);
  }
  const busTracks = buses.map(m => egTracks([...m.values()], b => b.start, b => b.end));
  for (const r of rels) routed.push({...r, formal: false});
  // Routes: straight down through the source's column when no card lies between, otherwise through a channel.
  const laneRows = lanes.map((_, i) => [...cards.values()].filter(c => c.lane === i).map(c => c.row));
  const chans = lanes.map(() => []);
  for (const ed of routed) {
    const S = cards.get(ed.from), Tc = cards.get(ed.to);
    ed.S = S; ed.T = Tc;
    ed.direct = Tc.row > S.row && !laneRows[S.lane].some(r => r > S.row && r < Tc.row);
    if (!ed.direct) {
      ed.chan = Tc.lane > S.lane ? S.lane : Tc.lane < S.lane ? S.lane - 1 : S.lane;
      ed.g1 = Math.min(S.row + 1, Tc.row); ed.g2 = Math.max(S.row + 1, Tc.row);
      chans[ed.chan].push(ed);
    }
  }
  const chanTracks = chans.map(list => egTracks(list, ed => ed.g1, ed => ed.g2));
  // Columns.
  const lx = [], cx = [], chx = [];
  let x = EG.side;
  lanes.forEach((_, i) => {
    lx[i] = x; cx[i] = x + 8 + Math.max(1, busTracks[i]) * EG.bus; chx[i] = cx[i] + EG.W;
    x = chx[i] + Math.max(14, 10 + chanTracks[i] * EG.chan);
  });
  const width = x + EG.side;
  for (const c of cards.values()) c.x = cx[c.lane];
  for (const ed of routed) if (!ed.direct) ed.cx = chx[ed.chan] + 7 + ed.track * EG.chan;
  // Ports: lines arrive on the left half of a card's top and leave from the right half of its bottom, so a line
  // leaving one card never runs along a line arriving at the next card below. Ordered by the far end.
  const outs = new Map(), ins = new Map();
  for (const ed of routed) {
    (outs.get(ed.from) || outs.set(ed.from, []).get(ed.from)).push(ed);
    (ins.get(ed.to) || ins.set(ed.to, []).get(ed.to)).push(ed);
  }
  for (const [n, list] of outs) {
    list.sort((a, b) => a.T.lane - b.T.lane || a.T.row - b.T.row);
    list.forEach((ed, i) => { ed.px = cards.get(n).x + EG.W / 2 + (EG.W / 2 - 12) * (i + 1) / (list.length + 1); });
  }
  for (const [n, list] of ins) {
    list.sort((a, b) => a.S.lane - b.S.lane || a.S.row - b.S.row);
    list.forEach((ed, i) => { ed.qx = cards.get(n).x + 12 + (EG.W / 2 - 12) * (i + 1) / (list.length + 1); });
  }
  // Horizontal runs in the gaps between rows; gap r lies above row r.
  const gaps = Array.from({length: R + 2}, () => []);
  for (const ed of routed) {
    if (ed.direct) gaps[ed.T.row].push(ed.hA = {gi: ed.T.row, a: ed.px, b: ed.qx});
    else { gaps[ed.S.row + 1].push(ed.hS = {gi: ed.S.row + 1, a: ed.px, b: ed.cx}); gaps[ed.T.row].push(ed.hT = {gi: ed.T.row, a: ed.cx, b: ed.qx}); }
  }
  const gapH = gaps.map(list => Math.max(EG.gapMin, 12 + egTracks(list, h => Math.min(h.a, h.b), h => Math.max(h.a, h.b), 4) * EG.track));
  const bandTop = EG.top, bandBottom = bandTop + EG.band, top = [], gapTop = [];
  let y = bandBottom;
  for (let r = 1; r <= R + 1; r++) { gapTop[r] = y; y += gapH[r]; top[r] = y; y += rowH[r] || 0; }
  const height = top[R + 1] + EG.side;
  for (const c of cards.values()) c.y = top[c.row];
  const trackY = h => gapTop[h.gi] + 7 + h.track * EG.track;
  // Paths.
  const edges = [];
  const pts = p => "M" + p.map(([a, b]) => `${Math.round(a * 2) / 2} ${Math.round(b * 2) / 2}`).join(" L");
  buses.forEach((m, i) => {
    for (const b of m.values()) {
      const bx = lx[i] + 6 + b.track * EG.bus, p = b.parent ? cards.get(b.parent) : null;
      const y0 = p ? p.y + p.h - 10 : bandBottom, kids = b.kids.slice().sort((a, c) => a.row - c.row);
      kids.forEach((c, k) => {
        const yc = c.y + 13, start = p ? [[p.x, y0], [bx, y0]] : [[bx, y0]];
        edges.push({from: b.parent, to: c.e.number, formal: true, chain: chain.has(c.e.number), pts: [...start, [bx, yc], [c.x, yc]], dot: k < kids.length - 1 ? [bx, yc] : null});
      });
    }
  });
  for (const ed of routed) {
    const S = ed.S, Tc = ed.T, sy = S.y + S.h, ty = Tc.y;
    const p = ed.direct ? [[ed.px, sy], [ed.px, trackY(ed.hA)], [ed.qx, trackY(ed.hA)], [ed.qx, ty]]
      : [[ed.px, sy], [ed.px, trackY(ed.hS)], [ed.cx, trackY(ed.hS)], [ed.cx, trackY(ed.hT)], [ed.qx, trackY(ed.hT)], [ed.qx, ty]];
    edges.push({from: ed.from, to: ed.to, formal: ed.formal, chain: ed.chain, type: ed.type, note: ed.note, pts: p});
  }
  for (const ed of edges) ed.d = pts(ed.pts);
  return {width, height, lanes, laneX: lx, cardX: cx, band: {x: EG.side / 2, y: bandTop, w: width - EG.side, h: EG.band}, cards: [...cards.values()], edges, chain, rows: R};
}

function egIcon(name, x, y) {
  const at = `transform="translate(${x} ${y})"`;
  switch (name) {
    case "better": return `<path class="eg-up" ${at} d="M5 0 L10 9 L0 9 Z"/>`;
    case "worse": return `<path class="eg-down" ${at} d="M0 0 L10 0 L5 9 Z"/>`;
    case "indistinguishable": return `<path class="eg-same" ${at} d="M0 2.5 H10 M0 6.5 H10"/>`;
    case "supported": return `<path class="eg-up eg-tick" ${at} d="M0.5 4.5 L4 8 L9.5 1"/>`;
    case "refuted": return `<path class="eg-down eg-tick" ${at} d="M1 1 L9 9 M9 1 L1 9"/>`;
    default: return `<circle class="eg-same eg-ring" ${at} cx="5" cy="4.5" r="4"/>`;
  }
}

function lineageMarkup(L, g) {
  const relTypes = [...new Set(g.relations.map(r => r.type))];
  const relClass = t => EG_REL.includes(t) ? `eg-r-${t}` : "eg-r-other";
  const marker = (id, cls) => `<marker id="egm-${id}" class="${cls}" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L8 4 L0 8 Z"/></marker>`;
  const defs = `<defs>${marker("formal", "eg-mk-formal")}${marker("chain", "eg-mk-chain")}${relTypes.map(t => marker(EG_REL.includes(t) ? t : "other", relClass(t))).join("")}</defs>`;
  const stripes = L.lanes.map((_, i) => i % 2 ? `<rect class="eg-stripe" x="${L.laneX[i]}" y="0" width="${(L.laneX[i + 1] ?? L.width - EG.side) - L.laneX[i]}" height="${L.height}"/>` : "").join("");
  const base = g.experiments.filter(e => !e.parent).length;
  const band = `<g class="eg-band"><rect x="${L.band.x}" y="${L.band.y}" width="${L.band.w}" height="${L.band.h}" rx="6"/><text x="${L.band.x + 12}" y="${L.band.y + 25}"><tspan class="eg-strong" font-weight="600">Baseline</tspan>${g.baseline_score != null ? `<tspan class="eg-mid" dx="8">${egScore(g.baseline_score)}</tspan>` : ""}<tspan class="eg-dim" dx="10">${esc(plural(base, "experiment"))} start here</tspan></text></g>`;
  const edgeEl = ed => {
    const cls = ed.formal ? `eg-edge eg-formal${ed.chain ? " eg-chain" : ""}` : `eg-edge eg-rel ${relClass(ed.type)}`;
    const mk = ed.formal ? (ed.chain ? "chain" : "formal") : EG_REL.includes(ed.type) ? ed.type : "other";
    const dash = !ed.formal ? ` stroke-dasharray="${EG_DASH[ed.type] || "4 3"}"` : "";
    const title = ed.formal ? `${ed.from ? `Experiment ${ed.from}` : "Baseline"} → ${ed.to}: parent` : `${ed.from} → ${ed.to}: ${T.relation[ed.type] || ed.type}${ed.note ? ` — ${ed.note}` : ""}`;
    return `<g class="${cls}" data-ends="${ed.from} ${ed.to}"><title>${esc(title)}</title><path d="${ed.d}"${dash} marker-end="url(#egm-${mk})"/>${ed.dot ? `<circle cx="${ed.dot[0]}" cy="${ed.dot[1]}" r="2.5"/>` : ""}</g>`;
  };
  // Relations under parent edges, the chain on top of both.
  const edges = [...L.edges.filter(e => !e.formal), ...L.edges.filter(e => e.formal && !e.chain), ...L.edges.filter(e => e.chain)].map(edgeEl).join("");
  const cardEl = c => {
    const e = c.e, cls = ["eg-card", e.kind === "study" ? "eg-study" : "eg-cand", L.chain.has(e.number) ? "eg-onchain" : "", e.number === g.selected ? "eg-sel" : ""].join(" ");
    const parts = c.items.map(it => {
      if (it.t === "text") return `<text x="${it.x}" y="${it.y}" class="${it.cls}" font-size="${it.size}"${it.weight !== 400 ? ` font-weight="${it.weight}"` : ""}${it.anchor !== "start" ? ` text-anchor="${it.anchor}"` : ""}>${esc(it.s)}</text>`;
      if (it.t === "kind") return it.kind === "study" ? `<circle class="eg-mark" cx="${it.x + 4.5}" cy="${it.y + 4.5}" r="4.5"/>` : `<rect class="eg-mark" x="${it.x}" y="${it.y}" width="9" height="9"/>`;
      if (it.t === "badge") return `<g class="eg-badge eg-b-${it.cls}"><rect x="${it.x}" y="${it.y}" width="${it.w}" height="${it.h}" rx="8.5"/><text x="${it.x + it.w / 2}" y="${it.y + 12.5}" font-size="11" font-weight="600" text-anchor="middle">${esc(it.s)}</text></g>`;
      if (it.t === "icon") return egIcon(it.name, it.x, it.y);
      return "";
    }).join("");
    return `<g class="${cls}" data-gsel="${e.number}" transform="translate(${c.x} ${c.y})"><title>${esc(`Experiment ${e.number}${e.method ? ": " + e.method : ""}`)}</title><rect class="eg-box" width="${EG.W}" height="${c.h}" rx="${e.kind === "study" ? 14 : 3}"/>${parts}</g>`;
  };
  return `<svg class="eg-svg" width="${L.width}" height="${L.height}" viewBox="0 0 ${L.width} ${L.height}" role="img" aria-label="Experiment relationship graph">${defs}${stripes}${band}${edges}${L.cards.map(cardEl).join("")}</svg>`;
}
