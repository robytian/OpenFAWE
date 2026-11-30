// Fig. 5 as a control block diagram. One control period k of the whole-flight
// simulation: discrete controller, unit delays of the commands (Makani's main loop, src/openfawe/ground/turnkey.py: speed
// commands of two periods before, torque, flap and ground-station commands of one period before), the loads computed
// once at s_k and held (ZOH), the plant integrated over the period, the wake advanced at the end. Drawn at print size,
// 190 mm wide; text Arial 8 pt, symbols Times New Roman.
const pptxgen = require("pptxgenjs");

const mm = (v) => v / 25.4;
const FONT = "Times New Roman", MATH = "Times New Roman", MSIZE = 10;   // same font as the other figures (serif, STIX-like math)
const INK = "1A1A1A";
// two kinds of block: integrated over the period in sub-steps
// (light blue) and evaluated once per period (white); dashed: only in the vortex-method modes
const T_INT = "E3ECF7";

const pres = new pptxgen();
pres.defineLayout({ name: "FIG", width: mm(190), height: mm(104) });
pres.layout = "FIG";
pres.author = "Yinong Tian";
pres.title = "Paper 2, Fig. 5: one control period as a block diagram";

// symbols: Latin and lower-case Greek letters italic; upper-case Greek, digits, operators upright;
// "_{...}" subscript, "^{...}" superscript, "!" keeps the next letter upright, U+0307 (dot above) stays on its letter
function M(src, extra = {}) {
  const out = [];
  let mode = null;
  for (let i = 0; i < src.length; i++) {
    let ch = src[i], up = false;
    if (ch === "_" && src[i + 1] === "{") { mode = "sub"; i++; continue; }
    if (ch === "^" && src[i + 1] === "{") { mode = "sup"; i++; continue; }
    if (ch === "}" && mode) { mode = null; continue; }
    if (ch === "!") { up = true; ch = src[++i]; }
    if (src[i + 1] === "̇") { ch += "̇"; i++; }
    const letter = /[A-Za-zα-ω]/.test(ch[0]);
    out.push([ch, Object.assign({ fontFace: MATH, fontSize: MSIZE, italic: letter && !up,
      subscript: mode === "sub", superscript: mode === "sup" }, extra)]);
  }
  return out;
}
const A = (t, o = {}) => [[t, Object.assign({}, o)]];   // a run of plain Arial text
const R = (src) => M(src.replace(/([A-Za-z])/g, "!$1"));  // upright Times (numbers, units, equation numbers)

function runs(lines, size) {
  const arr = [];
  lines.forEach((ln, k) => {
    const rr = typeof ln === "string" ? A(ln) : ln;
    rr.forEach(([t, ro], j) => {
      const o = Object.assign({ fontFace: FONT, fontSize: size, color: INK }, ro);
      if (j === rr.length - 1 && k < lines.length - 1) o.breakLine = true;
      arr.push({ text: t, options: o });
    });
  });
  return arr;
}
function text(s, lines, x, y, w, h, o = {}) {
  s.addText(runs(lines, o.size || 9.5), { x: mm(x), y: mm(y), w: mm(w), h: mm(h), margin: 0, align: o.align || "center",
    valign: o.valign || "middle", isTextBox: true, lineSpacingMultiple: 0.95 });
}
function rect(s, x, y, w, h, o = {}) {
  s.addShape(pres.shapes.RECTANGLE, { x: mm(x), y: mm(y), w: mm(w), h: mm(h), fill: { color: o.fill || "FFFFFF" },
    line: { color: INK, width: 0.75, dashType: o.dash || "solid" } });
}
function block(s, x, y, w, h, lines, o = {}) {
  rect(s, x, y, w, h, o);
  text(s, lines, x + 0.8, y + 0.6, w - 1.6, h - 1.2, o);
}
function seg(s, x1, y1, x2, y2, arrow) {
  const opt = { x: mm(Math.min(x1, x2)), y: mm(Math.min(y1, y2)), w: mm(Math.abs(x2 - x1)), h: mm(Math.abs(y2 - y1)),
    line: { color: INK, width: 0.75 } };
  if (arrow) {
    const atEnd = (x1 === x2) ? (y2 > y1) : (x2 > x1);
    if (atEnd) opt.line.endArrowType = "triangle"; else opt.line.beginArrowType = "triangle";
  }
  s.addShape(pres.shapes.LINE, opt);
}
// orthogonal polyline through the points, arrow head at the last point
function path(s, pts, arrow = true) {
  for (let i = 0; i + 1 < pts.length; i++) seg(s, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], arrow && i === pts.length - 2);
}
function node(s, x, y) {
  const r = 0.55;
  s.addShape(pres.shapes.OVAL, { x: mm(x - r), y: mm(y - r), w: mm(2 * r), h: mm(2 * r), fill: { color: INK }, line: { color: INK, width: 0.25 } });
}
const lab = (s, src, x, y, w = 8, align = "center") => text(s, [M(src)], x, y, w, 4, { align });
const delay = (s, x, y) => block(s, x, y, 7, 7, [M("z^{−1}")]);

const s = pres.addSlide();
s.background = { color: "FFFFFF" };

// ---- blocks --------------------------------------------------------------------------------------------------
block(s, 4, 28, 26, 24, ["Flight", "controller", M("Δt = 0.01 !s"), "ideal sensors"]);
delay(s, 36, 36.5);                                             // u_k -> u_{k-1}
delay(s, 49.5, 45.5);                                           // u_{k-1} -> u_{k-2} (speed commands)
block(s, 62, 13, 36, 14, ["Servos", M("!dδ/!dt = !s!a!t[2πf_{c}(δ_{c} − δ)]"), M("f_{c} = 15.91 !H!z")], { fill: T_INT });
block(s, 62, 30, 36, 26, ["Power system", R("Eqs. (7), (8)"), M("I_{r}!dΩ_{i}/!dt = s_{i}τ_{m,i} + τ_{a,i}"),
  R("RK4, 40 × 0.25 ms")], { fill: T_INT });
block(s, 62, 64, 24, 12, [[...A("Energy, "), ...R("Eq. (9)")], M("E_{g} = ∫V_{g}I !dt")], { fill: T_INT });
block(s, 106, 20, 28, 26, ["Aerodynamics", "tables or VSM", R("Eqs. (11)–(17)"), [...A("once per "), ...M("Δt")]]);
block(s, 106, 56, 28, 16, ["Free wake", R("Eqs. (10), (16)"), [...A("one row per "), ...M("Δt")]], { dash: "dash" });
rect(s, 147.8, 29.5, 8.4, 7); text(s, ["ZOH"], 147.0, 29.5, 10, 7, { size: 9 });
block(s, 158, 20, 26, 30, ["Kite, tether,", "ground station", R("Eqs. (2)–(6)"), R("RK4 + RKMK"), M("h = 1 !m!s × 10")], { fill: T_INT });
delay(s, 118, 86.5);                                            // s_{k+1} -> s_k

// ---- command path ----------------------------------------------------------------------------------------------
path(s, [[30, 40], [36, 40]]);                                  // u_k
lab(s, "u_{k}", 29.5, 33.6, 7);
path(s, [[43, 40], [47, 40]], false);
node(s, 47, 40);
seg(s, 47, 5, 47, 49);                                          // bus of u_{k-1}
lab(s, "u_{k−1}", 47.6, 26.2, 9, "left");
path(s, [[47, 20], [62, 20]]); node(s, 47, 20);                 // flap commands
lab(s, "δ_{c}", 51, 15.8);
path(s, [[47, 34], [62, 34]]); node(s, 47, 34);                 // torque commands
lab(s, "τ_{c}", 51, 29.8);
path(s, [[47, 49], [49.5, 49]], false);
path(s, [[56.5, 49], [62, 49]]);                                // speed commands of two periods before
lab(s, "Ω_{c}", 57.0, 49.6, 6, "left");
path(s, [[47, 5], [178, 5], [178, 20]]);                        // ground-station command
text(s, ["GS02 command"], 120, 1, 26, 3.6);

// ---- forward path ----------------------------------------------------------------------------------------------
path(s, [[98, 20], [101.5, 20], [101.5, 26], [106, 26]]);      // flap angles
lab(s, "δ", 97.8, 15.8, 4);
path(s, [[98, 37], [106, 37]]);                                 // rotor speeds
lab(s, "Ω", 99.5, 32.8, 5);
path(s, [[134, 33], [147.8, 33]]);                                // held loads
lab(s, "F_{b}, M_{b}", 133.8, 28.4, 12.5);
path(s, [[156.2, 33], [158, 33]]);
path(s, [[70, 56], [70, 64]]);                                  // ground power
lab(s, "V_{g}I", 70.6, 58, 8, "left");
path(s, [[120, 12], [120, 20]]);                                // wind
lab(s, "U", 120.6, 9.6, 4, "left");
path(s, [[166, 12], [166, 20]]);
lab(s, "U", 166.6, 9.6, 4, "left");
path(s, [[112, 46], [112, 56]]);                                // circulation to the wake
lab(s, "Γ_{k}", 112.6, 49, 6, "left");
path(s, [[124, 56], [124, 46]]);                                // wake back to the aerodynamics
lab(s, "W_{k}", 124.6, 49, 6, "left");

// ---- state feedback --------------------------------------------------------------------------------------------
path(s, [[184, 40], [188, 40], [188, 90], [125, 90]]);          // s_{k+1}
lab(s, "s_{k+1}", 178.5, 85.6, 9, "right");
node(s, 131, 90);
path(s, [[131, 90], [131, 72]]);                                // to the wake
lab(s, "s_{k+1}", 131.6, 76, 9, "left");
path(s, [[118, 90], [20, 90], [20, 52]]);                       // s_k to the controller (ideal sensors)
lab(s, "s_{k}", 106.5, 90.6, 6);
node(s, 103, 90);
path(s, [[103, 90], [103, 43], [106, 43]]);                     // s_k to the aerodynamics
node(s, 92, 90);
path(s, [[92, 90], [92, 56]]);                                  // hub inflow to the power system
lab(s, "V", 92.6, 62, 4, "left");

// ---- order of execution in one period, as in Section 2.3.3: (1) power system; (2) aerodynamics at s_k;
// (3) ground-station update, controller step, servos under the commands of the period before; (4) plant, 10 x 1 ms;
// (5) wake advanced one row, energy terms from the power-system stages
function order(n, x, y) {
  const r = 1.9;
  s.addShape(pres.shapes.OVAL, { x: mm(x - r), y: mm(y - r), w: mm(2 * r), h: mm(2 * r), fill: { color: "FFFFFF" },
    line: { color: INK, width: 0.75 } });
  text(s, [R(String(n))], x - r, y - r, 2 * r, 2 * r, { size: 8 });
}
order(1, 62, 30);      // power system
order(2, 106, 20);     // aerodynamics
order(3, 4, 28);       // controller
order(3, 62, 13);      // servos
order(4, 158, 20);     // kite, tether, ground station
order(5, 106, 56);     // wake
order(5, 62, 64);      // energy

// ---- legend ----------------------------------------------------------------------------------------------------
{
  const y = 97.5;
  rect(s, 10, y, 7, 4, { fill: T_INT }); text(s, ["integrated in sub-steps"], 18.5, y, 32, 4, { align: "left" });
  rect(s, 54, y, 7, 4); text(s, ["evaluated once per period"], 62.5, y, 35, 4, { align: "left" });
  rect(s, 101, y, 7, 4, { dash: "dash" }); text(s, ["vortex-method modes only"], 109.5, y, 40, 4, { align: "left" });
  order(1, 155, y + 2); text(s, ["order of execution"], 158.2, y, 30, 4, { align: "left" });
}

pres.writeFile({ fileName: __dirname + "/fig05_control_diagram.pptx" }).then(() => console.log("ok"));
