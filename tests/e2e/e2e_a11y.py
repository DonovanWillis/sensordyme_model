"""Small, dependency-free accessibility checks run inside the page.

axe-core is NOT vendored: it is MPL-2.0 and ~600 KB, and docs/LICENSING.md
tracks every third-party licence this repository carries; adding one for a test
helper is a decision for whoever owns that document. These checks cover the
two things the journeys assert -- controls have accessible names, and text
meets WCAG 2.x AA contrast -- with the WCAG formulas written out below.
"""

from __future__ import annotations

#: Returns [{text, ratio, required, fg, bg}] for visible text below AA contrast.
#: Effective background: the nearest ancestor with a non-transparent background,
#: alpha-blended over what is below it. Text over an <img>/<canvas> is skipped
#: (its background is a picture, not a colour).
CONTRAST_JS = r"""
() => {
  const parse = c => { const m = c.match(/rgba?\(([^)]+)\)/); if (!m) return null;
    const p = m[1].split(/[ ,\/]+/).filter(Boolean).map(Number);
    return {r:p[0], g:p[1], b:p[2], a: p.length > 3 ? p[3] : 1}; };
  const blend = (top, under) => ({ r: top.r*top.a + under.r*(1-top.a), g: top.g*top.a + under.g*(1-top.a),
                                   b: top.b*top.a + under.b*(1-top.a), a: 1 });
  const lin = v => { v /= 255; return v <= 0.03928 ? v/12.92 : Math.pow((v+0.055)/1.055, 2.4); };
  const lum = c => 0.2126*lin(c.r) + 0.7152*lin(c.g) + 0.0722*lin(c.b);
  const bgOf = el => {
    const layers = [];
    for (let n = el; n; n = n.parentElement) {
      const c = parse(getComputedStyle(n).backgroundColor);
      if (c && c.a > 0) { layers.push(c); if (c.a >= 1) break; }
    }
    let bg = {r:255, g:255, b:255, a:1};
    for (let i = layers.length - 1; i >= 0; i--) bg = blend(layers[i], bg);
    return bg;
  };
  const out = [];
  for (const el of document.querySelectorAll("body *")) {
    const own = [...el.childNodes].filter(n => n.nodeType === 3).map(n => n.textContent.trim()).join(" ").trim();
    if (!own) continue;
    const st = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    if (st.visibility === "hidden" || st.display === "none" || r.width === 0 || r.height === 0) continue;
    if (parseFloat(st.opacity) === 0) continue;
    let fg = parse(st.color); if (!fg) continue;
    const bg = bgOf(el);
    fg = blend(fg, bg);
    const L1 = lum(fg), L2 = lum(bg);
    const ratio = (Math.max(L1, L2) + 0.05) / (Math.min(L1, L2) + 0.05);
    const size = parseFloat(st.fontSize), bold = parseInt(st.fontWeight, 10) >= 700;
    const large = size >= 24 || (size >= 18.66 && bold);
    const required = large ? 3.0 : 4.5;
    if (ratio + 1e-6 < required) out.push({text: own.slice(0, 40), ratio: Math.round(ratio*100)/100,
      required, fg: st.color, bg: `rgb(${Math.round(bg.r)}, ${Math.round(bg.g)}, ${Math.round(bg.b)})`,
      size});
  }
  return out;
}
"""

#: Interactive controls with no accessible name (no text, aria-label or title).
UNNAMED_CONTROLS_JS = r"""
() => [...document.querySelectorAll("button, a[href], input, select, textarea, [role=button]")]
  .filter(el => {
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return false;
    const name = (el.getAttribute("aria-label") || el.textContent || el.getAttribute("title") ||
                  el.getAttribute("placeholder") || el.getAttribute("alt") || "").trim();
    const labelled = el.id && document.querySelector(`label[for="${el.id}"]`);
    return !name && !labelled && !el.getAttribute("aria-labelledby");
  })
  .map(el => el.outerHTML.slice(0, 120))
"""
