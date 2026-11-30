"""Fig. 1 of paper 3 as an editable PowerPoint slide (19 cm wide): the floating system in four render panels from
render_fig1.py, with short labels and leaders that do not cross each other (owner 16:34: split the figure in two, no
overlaps; 16:39: no white shading behind the labels; 11-26 20:12: vortex lattice, vortex rings, spar platform). The modules and their coupling are Fig. 2 (build_fig2_pptx.py).

Usage:  python build_fig1_pptx.py RENDER_DIR OUT.pptx
RENDER_DIR holds fig1a_unit.png ... fig1d_array.png and fig1_render.json (the label points in image pixels).
"""
import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

RD = Path(sys.argv[1])
OUT = Path(sys.argv[2])
J = json.loads((RD / "fig1_render.json").read_text(encoding="utf-8"))
FONT = "Times New Roman"
INK = RGBColor(0x1D, 0x1D, 0x1B)
LEAD = RGBColor(0x1D, 0x1D, 0x1B)

prs = Presentation()
prs.slide_width, prs.slide_height = Cm(0.1 + 9.3 * 2 + 0.2 + 0.1), Cm(2 * (0.46 + 9.3 / 1.6) + 0.1)
s = prs.slides.add_slide(prs.slide_layouts[6])


def text(x, y, w, h, t, size=9.5, bold=False, italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE, colour=INK, box=False):
    tb = s.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    if box:
        tb.fill.solid()
        tb.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = Cm(0.06) if box else 0
    tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = t.split("\n")
    for i, ln in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        r = para.add_run()
        r.text = ln
        r.font.name, r.font.size, r.font.bold, r.font.italic = FONT, Pt(size), bold, italic
        r.font.color.rgb = colour
    return tb


def line(x0, y0, x1, y1, colour=LEAD, width=0.6, arrow_end=False, arrow_start=False, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Cm(x0), Cm(y0), Cm(x1), Cm(y1))
    c.line.color.rgb = colour
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        d = ln.makeelement(qn("a:prstDash"), {"val": "dash"})
        ln.append(d)
    if arrow_end:
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "sm", "len": "sm"}))
    if arrow_start:
        ln.append(ln.makeelement(qn("a:headEnd"), {"type": "triangle", "w": "sm", "len": "sm"}))
    return c


def dot(x, y, r=0.05, colour=LEAD):
    d = s.shapes.add_shape(MSO_SHAPE.OVAL, Cm(x - r), Cm(y - r), Cm(2 * r), Cm(2 * r))
    d.fill.solid()
    d.fill.fore_color.rgb = colour
    d.line.fill.background()


def picture(name, x, y, w):
    path = RD / name
    iw, ih = Image.open(path).size
    h = w * ih / iw
    s.shapes.add_picture(str(path), Cm(x), Cm(y), Cm(w), Cm(h))
    return dict(x=x, y=y, w=w, h=h, iw=iw, ih=ih)


def at(box, key, panel):
    px, py = J[panel]["points"][key]
    return box["x"] + px / box["iw"] * box["w"], box["y"] + py / box["ih"] * box["h"]


def frac(box, key, panel):
    px, py = J[panel]["points"][key]
    return px / box["iw"], py / box["ih"]


def label(box, t, tx, ty, w, point=None, side="left"):
    """A label in a white box with its left (or right) edge at tx and its middle at ty, and a leader from that edge to
    ``point`` (fractions of the image) unless point is None."""
    text(tx if side == "left" else tx - w, ty - 0.22, w, 0.44, t, 10,
         align=PP_ALIGN.LEFT if side == "left" else PP_ALIGN.RIGHT)
    if point is not None:
        px, py = box["x"] + point[0] * box["w"], box["y"] + point[1] * box["h"]
        x0, x1 = (tx, tx + w) if side == "left" else (tx - w, tx)
        if x0 <= px <= x1:                                   # below or above the box: leave from its lower or upper edge
            sx, sy = px, ty + (0.22 if py > ty else -0.22)
        else:                                                # beside the box: leave from the nearer side
            sx, sy = (x1, ty) if px > x1 else (x0, ty)
        line(sx, sy, px, py, width=1.0, arrow_end=True)



W, H, GAP, TH = 9.3, 9.3 / 1.6, 0.2, 0.46          # four panels of one size (owner 17:00)
X = (0.1, 0.1 + W + GAP)
Y = (TH, TH + H + TH + 0.05)


def tw(t):
    return 0.18 * len(t) + 0.25                         # text width at 10 pt


def lab(box, t, fx, fy, point=None, side="left"):
    """Label with its left (or right) edge at the fraction fx of the panel and its middle at fy, leader to point."""
    tx, ty = box["x"] + fx * box["w"], box["y"] + fy * box["h"]
    label(box, t, tx, ty, tw(t), point=point, side=side)


def panel(i, title, name):
    x, y = X[i % 2], Y[i // 2]
    text(x, y - TH, W, TH - 0.04, title, 11, True)
    return picture(name, x, y, W)


a = panel(0, "(a) Floating unit", "fig1a_unit_crop.png")
lab(a, "Free vortex wake", 0.02, 0.07, (0.255, 0.44))
lab(a, "Kite", 0.97, 0.10, frac(a, "kite", "a_crop"), side="right")
lab(a, "Tether", 0.97, 0.30, (0.62, 0.50), side="right")
lab(a, "GS02 on the spar platform", 0.02, 0.80, frac(a, "station", "a_crop"))
lab(a, "Waves", 0.97, 0.91, side="right")

b = panel(1, "(b) Kite", "fig1b_kite_crop.png")
lab(b, "Lifting surfaces", 0.02, 0.07, frac(b, "wing", "b_crop"))
lab(b, "Vortex lattice", 0.97, 0.07, (0.72, 0.22), side="right")
lab(b, "Vortex rings", 0.97, 0.62, frac(b, "wake_near", "b_crop"), side="right")
lab(b, "Rotors", 0.02, 0.91, frac(b, "disc2", "b_crop"))
lab(b, "Bridle", 0.50, 0.91, frac(b, "tether", "b_crop"))

c = panel(2, "(c) Ground station on the deck", "fig1e_gs02_crop.png")
lab(c, "Perch", 0.02, 0.07, (0.345, 0.10))
lab(c, "Drum", 0.02, 0.36, frac(c, "part-drum", "e_crop"))
lab(c, "Level wind", 0.97, 0.07, frac(c, "part-levelwind", "e_crop"), side="right")
lab(c, "Tether", 0.97, 0.32, frac(c, "tether", "e_crop"), side="right")
lab(c, "Spar platform", 0.97, 0.80, (0.62, 0.85), side="right")

d = panel(3, "(d) Platform and mooring", "fig1c_platform_crop.png")
lab(d, "Sea surface", 0.02, 0.07)
lab(d, "Spar platform", 0.97, 0.30, frac(d, "hull", "c_crop"), side="right")
lab(d, "Mooring lines", 0.02, 0.62, frac(d, "mooring", "c_crop"))
lab(d, "Seabed", 0.97, 0.66, (0.86, 0.93), side="right")

prs.save(OUT)
print(OUT)
