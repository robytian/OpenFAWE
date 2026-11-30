"""Graphical abstract of paper 3 (Part II), v27 (owner 11-26 15:39 and 15:44: an array with one kite magnified as a
close view of the rotor generators, as Fig. 1, with the wakes, tethers reaching the platforms, no dark seabed, no text).
3320 x 1328 px.

  left   A3, two units with a shared line and their wakes, preparation for the transition out (render_ga_v27.py,
         ga_array.png), the downwind kite circled
  right  that kite close up from its lift side with its wake lattice and rotor ring tubes (ga_kite.png), as Fig. 1b

Usage:  python fig_graphical_abstract_v27.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, ConnectionPatch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
OUT = FIG / "out"
RD = FIG / "render" / "v27"
INK = "#000000"
W_IN, H_IN, DPI = 13.28, 5.312, 250           # 3320 x 1328 px
ACROP = (150, 200, 1900, 1330)                 # array view
KCROP = (100, 0, 1350, 1330)                   # kite close-up


def main():
    rep = json.loads((RD / "ga_render.json").read_text(encoding="utf-8"))
    arr = Image.open(RD / "ga_array.png").convert("RGB").crop(ACROP)
    kite = Image.open(RD / "ga_kite.png").convert("RGB").crop(KCROP)
    fig = plt.figure(figsize=(W_IN, H_IN))
    aw = H_IN * arr.size[0] / arr.size[1]
    ax = fig.add_axes([0.0, 0.0, aw / W_IN, 1.0])
    ax.imshow(arr)
    ax.set_axis_off()
    gap = 0.06
    kw = W_IN - aw - gap
    kh = kw * kite.size[1] / kite.size[0]
    axk = fig.add_axes([(aw + gap) / W_IN, (H_IN - kh) / 2 / H_IN, kw / W_IN, kh / H_IN])
    axk.imshow(kite)
    axk.set_xticks([]); axk.set_yticks([])
    for s in axk.spines.values():
        s.set_edgecolor(INK); s.set_linewidth(1.2)
    kx, ky = rep["kite_px"][0] - ACROP[0], rep["kite_px"][1] - ACROP[1]
    r = 48.0
    ax.add_patch(Circle((kx, ky), r, fill=False, ec=INK, lw=1.6))
    fig.add_artist(ConnectionPatch(xyA=(kx + r, ky), coordsA=ax.transData, xyB=(0.0, 0.62), coordsB=axk.transAxes,
                                   arrowstyle="-|>", mutation_scale=16, color=INK, lw=1.6, shrinkA=0, shrinkB=1))
    fig.savefig(OUT / "graphical_abstract.png", dpi=DPI)
    fig.savefig(OUT / "graphical_abstract.pdf", dpi=DPI)
    print("saved", OUT / "graphical_abstract.png", "array width (in)", aw, "kite height (in)", kh)


if __name__ == "__main__":
    main()
