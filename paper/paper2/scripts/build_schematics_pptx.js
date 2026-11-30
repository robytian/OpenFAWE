// Editable PowerPoint sources of the schematic figures of OpenFAWE-I.
// Slide 1 = Fig. 1 (modules: (a) whole system, (b) aerodynamics, (c) power system, (d) flight controller).
// Slide 2 = Fig. 4 (one control period). Each slide is drawn at print size, 190 mm wide; Arial, at least 8 pt.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const DIR = __dirname;
const J = JSON.parse(fs.readFileSync(path.join(DIR, "render_overview.json"), "utf8"));
const mm = (v) => v / 25.4;
const FONT = "Times New Roman";   // same font as the other figures
const INK = "1A1A1A", GREY = "7A7A7A", LIGHT = "C4C4C4", BLUE = "2F619F";
const C_POW = "6A4FB3", C_AERO = "2F619F", C_CTRL = "D0661E", C_KITE = "2E8B57";

const pres = new pptxgen();
pres.defineLayout({ name: "FIG", width: mm(190), height: mm(120) });
pres.layout = "FIG";
pres.author = "Yinong Tian";
pres.title = "Paper 2 schematic figures";

function text(s, runs, x, y, w, h, o = {}) {
  const arr = (typeof runs === "string" ? [[runs, {}]] : runs).map(([t, ro]) => ({
    text: t, options: Object.assign({ fontFace: FONT, fontSize: o.size || 9.5, color: o.color || INK, bold: !!o.bold }, ro || {}),
  }));
  s.addText(arr, { x: mm(x), y: mm(y), w: mm(w), h: mm(h), margin: 0, align: o.align || "left", valign: o.valign || "middle",
    isTextBox: true });
}
// Mathematical symbols in Times New Roman (as the STIX math of the other figures): Latin and lower-case Greek letters
// italic, upper-case Greek, digits and operators upright; "_{...}" is a subscript, "!" before a letter keeps it upright.
const MATH = "Times New Roman", MSIZE = 10;
function M(src, extra = {}) {
  const out = [];
  const push = (ch, sub, up) => {
    const isLetter = /[A-Za-z\u03b1-\u03c9]/.test(ch);
    out.push([ch, Object.assign({ fontFace: MATH, fontSize: MSIZE, italic: isLetter && !up, subscript: !!sub }, extra)]);
  };
  for (let i = 0, sub = false; i < src.length; i++) {
    const ch = src[i];
    if (ch === "_" && src[i + 1] === "{") { sub = true; i++; continue; }
    if (ch === "}" && sub) { sub = false; continue; }
    if (ch === "!") { push(src[++i], sub, true); continue; }
    push(ch, sub, false);
  }
  return out;
}
function line(s, x1, y1, x2, y2, o = {}) {
  const opt = { x: mm(Math.min(x1, x2)), y: mm(Math.min(y1, y2)), w: mm(Math.abs(x2 - x1)), h: mm(Math.abs(y2 - y1)),
    line: { color: o.color || INK, width: o.width || 0.75, dashType: o.dash || "solid" } };
  if ((x2 < x1) !== (y2 < y1) && x1 !== x2 && y1 !== y2) opt.flipH = true;
  if (o.arrow) {
    const atEnd = (x1 === x2) ? (y2 > y1) : (x2 > x1);
    if (atEnd) opt.line.endArrowType = "triangle"; else opt.line.beginArrowType = "triangle";
  }
  s.addShape(pres.shapes.LINE, opt);
}
function dot(s, x, y, r, color) {
  s.addShape(pres.shapes.OVAL, { x: mm(x - r), y: mm(y - r), w: mm(2 * r), h: mm(2 * r), fill: { color }, line: { color, width: 0.25 } });
}
function rect(s, x, y, w, h, o = {}) {
  s.addShape(pres.shapes.RECTANGLE, { x: mm(x), y: mm(y), w: mm(w), h: mm(h), fill: o.fill ? { color: o.fill } : { type: "none" },
    line: o.noline ? { type: "none" } : { color: o.color || INK, width: o.width || 0.75, dashType: o.dash || "solid" } });
}
// a module title with a thin leader to a point of the picture
function tag(s, label, x, y, w, align, sx, sy, tx, ty) {
  text(s, label, x, y - 2, w, 4, { align });
  line(s, sx, sy, tx, ty, { color: GREY, width: 0.5 });
  dot(s, tx, ty, 0.5, GREY);
}
const title = (s, t, x, y) => text(s, t, x, y, 70, 4.5, { bold: true, size: 10.5 });

// ============================ Fig. 1 ============================
{
  const s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  // (a) whole system
  title(s, "(a) Whole system", 2, 0.4);
  const m = J.main, Hm = 86, X0 = 22, Y0 = 5;
  const sm = Hm / m.size[1], Wm = m.size[0] * sm;
  s.addImage({ path: path.join(DIR, "render_overview_main.png"), x: mm(X0), y: mm(Y0), w: mm(Wm), h: mm(Hm), altText: "Whole system" });
  const P = (k) => [X0 + m.points[k][0] * sm, Y0 + m.points[k][1] * sm];
  const px = (u) => X0 + u * sm, py = (v) => Y0 + v * sm;
  tag(s, "Free vortex wake", 30, 9.5, 30, "left", 33, 11.5, px(150), py(200));
  const [tx, ty] = P("tether");
  tag(s, "Tether", tx + 6, ty, 20, "left", tx + 5.5, ty, tx + 0.4, ty);
  const [gx, gy] = P("ground_station");
  tag(s, "Ground station", gx - 31, gy - 2.5, 24, "right", gx - 6.5, gy - 2.5, gx - 1.5, gy - 0.8);
  // wind profile of Eq. (1), alpha_s = 1/7 (heights scaled for the sketch)
  const gx0 = 6.0, ygr = 84.0;
  line(s, gx0, ygr, gx0, 30, { arrow: true });
  line(s, gx0 - 1.5, ygr, gx0 + 14, ygr);
  const yOf = (h) => ygr - 4 - (h / 400) * 46, LOf = (h) => 12.0 * Math.pow(h / 400, 1 / 7);
  [21, 100, 200, 300, 400].forEach((h) => line(s, gx0, yOf(h), gx0 + LOf(h), yOf(h), { color: BLUE, width: 0.9, arrow: true }));
  const prof = []; for (let i = 0; i <= 30; i++) { const h = 21 + 379 * i / 30; prof.push([gx0 + LOf(h), yOf(h)]); }
  const x0p = Math.min(...prof.map((q) => q[0])), y0p = Math.min(...prof.map((q) => q[1]));
  s.addShape(pres.shapes.CUSTOM_GEOMETRY, { x: mm(x0p), y: mm(y0p), w: mm(Math.max(...prof.map((q) => q[0])) - x0p),
    h: mm(Math.max(...prof.map((q) => q[1])) - y0p), points: prof.map((q) => ({ x: mm(q[0] - x0p), y: mm(q[1] - y0p) })),
    line: { color: BLUE, width: 0.5, dashType: "dash" }, fill: { type: "none" } });
  text(s, "Wind shear and", 2, 19.5, 24, 4);
  text(s, "turbulence", 2, 23.5, 24, 4);
  // zoom marker to (b)
  const [kx, ky] = P("kite");
  rect(s, kx - 2.6, ky - 2.6, 5.2, 5.2, { color: GREY, width: 0.5, dash: "dash" });

  // (b) aerodynamics
  const c = J.kite, Wc = 70, X1 = 92, Y1 = 6;
  const sc = Wc / c.size[0], Hc = c.size[1] * sc;
  title(s, "(b) Aerodynamics", 90, 0.4);
  s.addImage({ path: path.join(DIR, "render_overview_kite.png"), x: mm(X1), y: mm(Y1), w: mm(Wc), h: mm(Hc), altText: "Airframe, wake and rotor rings" });
  line(s, kx + 2.6, ky - 2.6, X1, Y1 + 8, { color: LIGHT, width: 0.5, dash: "dash" });
  line(s, kx + 2.6, ky + 2.6, X1 + 8, Y1 + Hc, { color: LIGHT, width: 0.5, dash: "dash" });
  const Q = (k) => [X1 + c.points[k][0] * sc, Y1 + c.points[k][1] * sc];
  let [wx, wy] = Q("wake_near"), [rx, ry] = Q("rings"), [ax, ay] = Q("wing");
  tag(s, "Free wake", 164, 16, 24, "left", 163.5, 16, wx + 6, wy - 4);
  // lifting surfaces: one leader to the wing, one to the tailplane; rotors: leader to the lower outboard disc
  const [lx, ly] = Q("wing_m10"), [hx, hy] = Q("htail"), [dx0, dy0] = Q("disc4");
  tag(s, "Lifting surfaces", 164, 30, 26, "left", 163.5, 30, lx, ly);
  line(s, 163.5, 30, hx, hy, { color: GREY, width: 0.5 }); dot(s, hx, hy, 0.5, GREY);
  tag(s, "Rotors", 164, 44, 24, "left", 163.5, 44, dx0 + 1.2, dy0);

  // (c) power system, Eq. (7)
  title(s, "(c) Power system", 90, 56.5);
  const it = (v) => [v, { italic: true }], sb = (v) => [v, { subscript: true }], rm = (v) => [v, {}];
  const yTop = 68.5, yBot = 92.5, xs = 95, xb = 152, bw = 21, ym = (yTop + yBot) / 2;
  s.addShape(pres.shapes.OVAL, { x: mm(xs - 3.2), y: mm(ym - 3.2), w: mm(6.4), h: mm(6.4), fill: { color: "FFFFFF" }, line: { color: INK, width: 0.75 } });
  text(s, M("V_{g}"), xs - 3.2, ym - 2, 6.4, 4, { align: "center" });
  line(s, xs, yTop, xs, ym - 3.2); line(s, xs, ym + 3.2, xs, yBot);
  line(s, xs, yBot, xb, yBot); line(s, xs, yTop, xs + 9, yTop);
  rect(s, xs + 9, yTop - 1.3, 8, 2.6); line(s, xs + 17, yTop, xs + 22, yTop);
  rect(s, xs + 22, yTop - 1.3, 14, 2.6); line(s, xs + 36, yTop, xb, yTop);
  text(s, M("R_{s}"), xs + 9, yTop - 5.6, 8, 4, { align: "center" });
  text(s, [...M("R_{t}"), rm(" (tether)")], xs + 22, yTop - 5.6, 22, 4, { align: "left" });
  line(s, xs + 1.5, yTop, xs + 6.5, yTop, { width: 1.0, arrow: true });
  text(s, M("I"), xs + 2.5, yTop + 0.6, 4, 4);
  const nb = 4, gap = 1.0, bh = (yBot - yTop - (nb - 1) * gap) / nb;
  for (let k = 0; k < nb; k++) {
    const y = yTop + k * (bh + gap);
    rect(s, xb, y, bw, bh, { color: C_POW, width: 0.75 });
    text(s, M("V_{b}", { color: C_POW }), xb + 0.6, y + bh / 2 - 2, 5, 4);
    line(s, xb + 6.2, y + bh / 2 - 1.3, xb + 6.2, y + bh / 2 + 1.3, { color: C_POW, width: 0.9 });
    line(s, xb + 7.2, y + bh / 2 - 1.3, xb + 7.2, y + bh / 2 + 1.3, { color: C_POW, width: 0.9 });
    [11.6, 17.0].forEach((dx) => {
      s.addShape(pres.shapes.OVAL, { x: mm(xb + dx - 2), y: mm(y + bh / 2 - 2), w: mm(4), h: mm(4), fill: { color: "FFFFFF" }, line: { color: C_POW, width: 0.75 } });
      text(s, "M", xb + dx - 2, y + bh / 2 - 2, 4, 4, { align: "center", color: C_POW });
    });
  }
  text(s, M("C", { color: C_POW }), xb + 4.6, yTop - 4.2, 4, 4);
  text(s, M("τ_{m}, Ω, P_{m}", { color: C_POW }), xb + 8.5, yTop - 4.2, 18, 4);
  text(s, M("I = (ΣV_{b} − V_{g}) / (R_{t} + R_{s})"), xs + 6, ym - 5.5, 50, 4);
  text(s, M("C !dV_{b}/!dt = −I + (P_{m,b} + P_{m,b+4}) / V_{b}"), xs + 6, ym + 1.0, 52, 4);

  // (d) flight controller: 16 flight modes of one TurnKey flight (table-based flight, Table B.2)
  title(s, "(d) Flight controller", 2, 98);
  const modes = [[10.21, 0], [2.74, 0], [4.87, 0], [258.67, 0], [10.02, 0], [67.95, 0], [32.13, 0], [4.73, 1], [7.41, 1],
    [421.28, 1], [95.02, 1], [12.02, 1], [122.64, 0], [66.84, 0], [297.82, 0], [21.67, 0]];
  const tEnd = modes.reduce((a, b) => a + b[0], 0);
  const bx0 = 40, bx1 = 186, by = 107.5, bhh = 4.0;
  let t = 0;
  modes.forEach(([d, vm]) => {
    const a = bx0 + (bx1 - bx0) * t / tEnd, b = bx0 + (bx1 - bx0) * (t + d) / tEnd;
    s.addShape(pres.shapes.RECTANGLE, { x: mm(a), y: mm(by), w: mm(Math.max(b - a, 0.3)), h: mm(bhh),
      fill: { color: vm ? BLUE : LIGHT }, line: { color: "FFFFFF", width: 0.25 } });
    t += d;
  });
  const tAt = (k) => modes.slice(0, k).reduce((a, b) => a + b[0], 0), xAt = (k) => bx0 + (bx1 - bx0) * tAt(k) / tEnd;
  text(s, "take-off", xAt(0), by - 4.5, xAt(7) - xAt(0), 4, { align: "center" });
  text(s, "crosswind", xAt(9), by - 4.5, xAt(11) - xAt(9), 4, { align: "center" });
  text(s, "landing", xAt(12), by - 4.5, xAt(16) - xAt(12), 4, { align: "center" });
  [0, 400, 800, 1200].forEach((tt) => {
    const xx = bx0 + (bx1 - bx0) * tt / tEnd;
    line(s, xx, by + bhh, xx, by + bhh + 1.0, { width: 0.5 });
    text(s, String(tt), xx - 6, by + bhh + 1.2, 12, 3.6, { align: "center" });
  });
  text(s, [...M("t"), [" (s)", {}]], bx1 - 8, by + bhh + 1.2, 8, 3.6, { align: "right" });
  rect(s, 4, 106.0, 3.2, 2.2, { fill: LIGHT, noline: true }); text(s, "tables", 8.5, 105.1, 26, 4);
  rect(s, 4, 111.0, 3.2, 2.2, { fill: BLUE, noline: true }); text(s, "vortex method", 8.5, 110.1, 28, 4);
}

// The timing diagram of one control period (old slide 2) was replaced on 2026-11-09 17:35 by the control block
// diagram of build_fig05_control.js.

pres.writeFile({ fileName: path.join(DIR, "openfawe-i_schematics.pptx") }).then((f) => console.log("written", f));
