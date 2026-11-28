// Partial update: only changed nodes are touched, so open details, scroll position and selected text survive.
// Elements with data-keep manage their own content; morph does not descend into them.
function morphAttrs(from, to) {
  for (const {name} of [...from.attributes]) if (!to.hasAttribute(name) && !(name === "open" && from.tagName === "DETAILS")) from.removeAttribute(name);
  for (const {name, value} of [...to.attributes]) if (from.getAttribute(name) !== value && !(name === "open" && from.tagName === "DETAILS")) from.setAttribute(name, value);
}
function morphKids(from, to) {
  const keyed = new Map();
  for (const c of from.children) if (c.dataset?.key) keyed.set(c.dataset.key, c);
  let cur = from.firstChild;
  for (const want of [...to.childNodes]) {
    let match = want.nodeType === 1 && want.dataset.key ? keyed.get(want.dataset.key) : null;
    if (!match && cur && cur.nodeType === want.nodeType && cur.nodeName === want.nodeName && !(cur.dataset?.key && cur.dataset.key !== want.dataset?.key)) match = cur;
    if (match) {
      if (match !== cur) from.insertBefore(match, cur);
      cur = match.nextSibling;
      morphNode(match, want);
    } else from.insertBefore(want, cur);
  }
  while (cur) { const next = cur.nextSibling; cur.remove(); cur = next; }
}
function morphNode(from, to) {
  if (from.nodeType === 3 || from.nodeType === 8) { if (from.nodeValue !== to.nodeValue) from.nodeValue = to.nodeValue; return; }
  morphAttrs(from, to);
  if (to.hasAttribute("data-keep")) return;
  morphKids(from, to);
}
function morph(el, markup) {
  const box = document.createElement("template");
  box.innerHTML = String(markup);
  morphKids(el, box.content);
}
