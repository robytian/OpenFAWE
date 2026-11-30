"""Fig. 2 of paper 3 as an editable PowerPoint slide (owner 16:59): (a) the architecture, a few large modules and what
each contains; (b) how loads and motions are passed between the large modules within one control period.

In (a) module names in italics are programs called under their original names; the others are OpenFAWE's own.
The quantities in (b) follow Section 2.2 and Eqs. (2), (8) and (9) of the manuscript.

Usage:  python build_fig2_pptx.py OUT.pptx
"""
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

OUT = sys.argv[1]
FONT = "Times New Roman"
INK = RGBColor(0x1D, 0x1D, 0x1B)
GREY = RGBColor(0x55, 0x55, 0x55)
FILL, LINE = RGBColor(0xEC, 0xF3, 0xF9), RGBColor(0x2F, 0x5F, 0x8A)
IOFILL, IOLINE = RGBColor(0xF4, 0xF4, 0xF2), RGBColor(0x7A, 0x7A, 0x7A)
prs = Presentation()
prs.slide_width, prs.slide_height = Cm(19.0), Cm(12.3)
s = prs.slides.add_slide(prs.slide_layouts[6])


def runs(para, parts, size, colour=INK):
    """parts: list of (text, italic, bold)."""
    for t, it, bd in parts:
        r = para.add_run()
        r.text = t
        r.font.name, r.font.size, r.font.italic, r.font.bold = FONT, Pt(size), it, bd
        r.font.color.rgb = colour


def rbox(x, y, w, h, fill=FILL, line=LINE, dash=False, width=0.9):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(x), Cm(y), Cm(w), Cm(h))
    b.adjustments[0] = 0.08
    if fill is None:
        b.fill.background()
    else:
        b.fill.solid()
        b.fill.fore_color.rgb = fill
    b.line.color.rgb = line
    b.line.width = Pt(width)
    if dash:
        ln = b.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:prstDash"), {"val": "dash"}))
    b.shadow.inherit = False
    tf = b.text_frame
    tf.margin_left = tf.margin_right = Cm(0.15)
    tf.margin_top = tf.margin_bottom = Cm(0.05)
    tf.word_wrap = True
    return b


def block(x, y, w, h, title, lines, io=False):
    """A large module: bold title, then lines of (text, italic) parts."""
    b = rbox(x, y, w, h, IOFILL if io else FILL, IOLINE if io else LINE)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    runs(p, [(title, False, True)], 10)
    for parts in lines:
        q = tf.add_paragraph()
        q.alignment = PP_ALIGN.LEFT
        runs(q, [(t, it, False) for t, it in parts], 10)
    return dict(x=x, y=y, w=w, h=h)


def node(x, y, w, h, name, io=False):
    b = rbox(x, y, w, h, IOFILL if io else FILL, IOLINE if io else LINE)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    runs(p, [(name, False, not io)], 10)
    return dict(x=x, y=y, w=w, h=h, cx=x + w / 2, cy=y + h / 2)


def text(x, y, w, t, size=10, italic=False, bold=False, align=PP_ALIGN.LEFT, colour=INK, h=0.4):
    tb = s.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = t.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs(p, [(ln, italic, bold)], size, colour)


def arrow(x0, y0, x1, y1, dash=False, both=False, colour=INK):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Cm(x0), Cm(y0), Cm(x1), Cm(y1))
    c.line.color.rgb = colour
    c.line.width = Pt(1.0)
    ln = c.line._get_or_add_ln()
    if dash:
        ln.append(ln.makeelement(qn("a:prstDash"), {"val": "dash"}))
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    if both:
        ln.append(ln.makeelement(qn("a:headEnd"), {"type": "triangle", "w": "med", "len": "med"}))


# =============================================================== (a) architecture
text(0.15, 0.05, 7.6, "(a) Architecture", 11, bold=True)
x, w, g = 0.15, 7.75, 0.12
y = 0.55
blocks = [
    ("Inputs", [[("KiteDef, TetherDef, GroundDef, FloatDef, SiteDef, FarmDef", False)],
                [("TurbSim", True), (", PanelMesh, ", False), ("Nemoh", True), (", Nemoh2WAMIT, ", False), ("Project Chrono", True)]], 2.15, True),
    ("Aerodynamics", [[("KiteDyn, RotorDyn, VortexDyn", False)]], 0.85, False),
    ("Kite", [[("FlightDyn, FlexDyn", False)]], 0.85, False),
    ("Control and power", [[("ControlDyn (", False), ("flight controller", True), ("), PowerDyn", False)]], 1.3, False),
    ("Tether and ground station", [[("TetherDyn, GroundDyn (ground station, perch)", False)]], 0.85, False),
    ("Platform and sea", [[("GroundDyn (platform), ", False), ("SeaState, HydroDyn, MoorDyn", True)]], 1.3, False),
    ("Array", [[("FAWE.Farm: N × OpenFAWE, farm VortexDyn, ", False), ("farm SeaState, farm MoorDyn", True)]], 1.7, False),
    ("Outputs", [[("Records, Studio, ParaView files, videos", False)]], 0.85, True),
]
for title, lines, h, io in blocks:
    block(x, y, w, h, title, lines, io)
    y += h + g

# =============================================================== (b) transfer of loads and motions
X0 = 8.45
text(X0, 0.05, 10.4, "(b) Loads and motions passed within one control period", 11, bold=True)
nw, nh = 3.2, 0.75
cx = 12.9
aero = node(cx - nw / 2, 0.95, nw, nh, "Aerodynamics")
kite = node(cx - nw / 2, 3.9, nw, nh, "Kite")
teth = node(cx - nw / 2, 6.75, nw, 0.95, "Tether and ground station")
plat = node(cx - nw / 2, 9.8, nw, nh, "Platform and sea")
ctrl = node(15.6, 3.9, 3.25, nh, "Control and power")
wk = node(15.6, 0.95, 3.25, nh, "Other units", io=True)
mr = node(15.6, 9.8, 3.25, nh, "Other units", io=True)
wind = node(X0, 1.05, 1.5, 0.55, "Wind", io=True)
wave = node(X0, 9.9, 1.5, 0.55, "Waves", io=True)
arrow(wind["x"] + wind["w"] + 0.08, wind["cy"], aero["x"] - 0.08, aero["cy"])
arrow(wave["x"] + wave["w"] + 0.08, wave["cy"], plat["x"] - 0.08, plat["cy"])


def updown(top, bot, down, up, dx=0.3):
    """Two vertical arrows between two nodes, both quantities written on the left with their directions."""
    y0, y1 = top["y"] + top["h"] + 0.06, bot["y"] - 0.06
    arrow(top["cx"] - dx, y0, bot["cx"] - dx, y1)
    arrow(bot["cx"] + dx, y1, top["cx"] + dx, y0)
    ym = 0.5 * (y0 + y1)
    text(X0, ym - 0.47, top["cx"] - dx - 0.15 - X0, "\u2193 " + down + "\n\u2191 " + up, 10, align=PP_ALIGN.RIGHT, h=0.95)


updown(aero, kite, "aerodynamic loads", "kite motion, shape")
updown(kite, teth, "bridle point motion", "tether force")
updown(teth, plat, "anchor force, moment", "deck motion")

# control and power, on the right of the kite
arrow(kite["x"] + kite["w"] + 0.08, kite["cy"], ctrl["x"] - 0.08, ctrl["cy"])
text(kite["x"] + kite["w"] + 0.02, kite["cy"] - 0.98, ctrl["x"] - kite["x"] - kite["w"] - 0.04, "kite\nstates", 10, align=PP_ALIGN.CENTER, h=0.85)
arrow(ctrl["x"] + 0.25, ctrl["y"] - 0.06, aero["x"] + aero["w"] + 0.08, aero["y"] + aero["h"] - 0.05)
arrow(aero["x"] + aero["w"] + 0.35, aero["y"] + aero["h"] + 0.06, ctrl["x"] + 1.0, ctrl["y"] - 0.06)
text(16.45, 1.95, 2.4, "flaps,\nrotor speeds,\nrotor torques", 10, h=1.3)
arrow(ctrl["x"] + 0.4, ctrl["y"] + ctrl["h"] + 0.06, teth["x"] + teth["w"] + 0.08, teth["cy"])
text(15.9, 5.55, 3.0, "winch and ground\nstation commands", 10, h=0.9)

# other units of an array (FAWE.Farm)
arrow(aero["x"] + aero["w"] + 0.08, wk["cy"] - 0.12, wk["x"] - 0.08, wk["cy"] - 0.12, dash=True, both=True)
text(aero["x"] + aero["w"], wk["y"] - 0.42, wk["x"] - aero["x"] - aero["w"], "wake", 10, align=PP_ALIGN.CENTER)
arrow(plat["x"] + plat["w"] + 0.08, mr["cy"], mr["x"] - 0.08, mr["cy"], dash=True, both=True)
text(plat["x"] + plat["w"] - 0.3, mr["y"] + nh + 0.08, 2.4, "shared lines", 10, align=PP_ALIGN.CENTER)



prs.save(OUT)
print(OUT)
