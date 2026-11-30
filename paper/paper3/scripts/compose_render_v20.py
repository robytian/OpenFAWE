"""Compose Fig. 14 (V-0 at four instants, with a magnified kite in the top right corner of each panel, a circle round the
kite and an arrow to the magnified view; owner 11-25 14:58) and Fig. 23 (two units with a shared line: the transition in,
and the whole array with the seabed in crosswind; owner 11-25 14:59, panels b to d of v20 looked alike).

Usage:  python compose_render_v20.py FLIGHT_RENDER_DIR ARRAY_RENDER_DIR OUT_DIR
FLIGHT_RENDER_DIR is the output of render_zoom_v20.py, ARRAY_RENDER_DIR that of render_results_v17.py ... array.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, ConnectionPatch  # noqa: E402
from PIL import Image  # noqa: E402

FD, AD, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"], "font.size": 10})
INK = "#000000"
CROP = (0, 140, 2000, 1150)            # whole-system crop, as v17
ZCROP = (180, 170, 1020, 800)          # close-up crop round the kite (window 1200 x 900, kite at the centre)
INSET = (0.665, 0.535, 0.325, 0.45)    # inset position in panel fractions (x0, y0, width, height)
R_CIRCLE = 42.0                        # px of the whole-system render


def letter(ax, i):
    ax.text(0.012, 0.975, f"({'abcdefgh'[i]})", transform=ax.transAxes, ha="left", va="top", fontsize=11, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))


def flight(width_in=7.48, gap=0.04):
    rep = json.loads((FD / "fig_flight_zoom.json").read_text(encoding="utf-8"))
    w, h = CROP[2] - CROP[0], CROP[3] - CROP[1]
    pw = width_in / 2
    fig = plt.figure(figsize=(width_in, 2 * pw * h / w * (1 + gap) + 0.1))
    for i, e in enumerate(rep):
        r, c = divmod(i, 2)
        ax = fig.add_axes([c / 2 + 0.004, 1 - (r + 1) / 2 + 0.004, 1 / 2 - 0.008, 1 / 2 - 0.008])
        ax.imshow(Image.open(FD / e["file"]).convert("RGB").crop(CROP))
        ax.set_axis_off()
        letter(ax, i)
        kx, ky = e["kite_px"][0] - CROP[0], e["kite_px"][1] - CROP[1]
        ax.add_patch(Circle((kx, ky), R_CIRCLE, fill=False, ec=INK, lw=1.0))
        bb = ax.get_position()
        ins = fig.add_axes([bb.x0 + INSET[0] * bb.width, bb.y0 + INSET[1] * bb.height, INSET[2] * bb.width, INSET[3] * bb.height])
        ins.imshow(Image.open(FD / e["zoom"]).convert("RGB").crop(ZCROP))
        ins.set_xticks([]); ins.set_yticks([])
        for s in ins.spines.values():
            s.set_edgecolor(INK); s.set_linewidth(0.8)
        # arrow from the circle to the left edge of the inset, at the inset's lower third
        zx = INSET[0] * w
        zy = (1 - INSET[1] - INSET[3] * 0.3) * h
        d = ((zx - kx) ** 2 + (zy - ky) ** 2) ** 0.5
        sx, sy = kx + R_CIRCLE * (zx - kx) / d, ky + R_CIRCLE * (zy - ky) / d
        fig.add_artist(ConnectionPatch(xyA=(sx, sy), coordsA=ax.transData, xyB=(0.0, 0.3), coordsB=ins.transAxes,
                                       arrowstyle="-|>", mutation_scale=9, color=INK, lw=1.0, shrinkA=0, shrinkB=1))
    fig.savefig(OUT / "fig_flight_states.png", dpi=300)
    fig.savefig(OUT / "fig_flight_states.pdf", dpi=300)
    plt.close(fig)


def array(width_in=7.48):
    files = [("fig_array_TransIn.png", (150, 150, 1950, 1250)), ("fig_array_below.png", (100, 150, 1900, 1250))]
    ims = [Image.open(AD / f).convert("RGB").crop(c) for f, c in files]
    aspect = ims[0].size[1] / ims[0].size[0]
    fig = plt.figure(figsize=(width_in, width_in / 2 * aspect + 0.05))
    for i, im in enumerate(ims):
        ax = fig.add_axes([i / 2 + 0.004, 0.008, 1 / 2 - 0.008, 0.984])
        ax.imshow(im)
        ax.set_axis_off()
        letter(ax, i)
    fig.savefig(OUT / "fig_array_states.png", dpi=300)
    fig.savefig(OUT / "fig_array_states.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    flight()
    array()
    print("done")
