"""Compose Fig. 23 of paper 3 (v25): (a) A1, three units, and (b) A3, two units, each as a whole with the seabed, with
a circle round one kite and an arrow to a magnified view of it on the right of the panel (owner 11-26 15:01).

Usage:  python compose_arrays_v25.py RENDER_DIR OUT_DIR
RENDER_DIR is the output of render_arrays_v25.py.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, ConnectionPatch  # noqa: E402
from PIL import Image  # noqa: E402

RD, OUT = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"], "font.size": 10})
INK = "#000000"
W_IN = 7.48            # full page width (in)
WHOLE_IN = 5.55        # width of each whole view (in)
GAP_IN = 0.12          # between the whole view and the inset
R_CIRCLE = 36.0        # px of the whole render
ROWS = [  # whole file, whole crop, zoom file, zoom crop, key in fig_arrays_v25.json
    ("fig_array3_whole.png", (0, 380, 2440, 1100), "fig_array3_zoom.png", (25, 0, 975, 900), "three"),
    ("fig_array2_whole.png", (20, 150, 2600, 1100), "fig_array2_zoom.png", (248, 0, 1013, 900), "two"),
]


def main():
    rep = json.loads((RD / "fig_arrays_v25.json").read_text(encoding="utf-8"))
    heights = [WHOLE_IN * (c[3] - c[1]) / (c[2] - c[0]) for _, c, *_ in ROWS]
    pad = 0.05
    fig_h = sum(heights) + pad * (len(ROWS) + 1)
    fig = plt.figure(figsize=(W_IN, fig_h))
    y_top = fig_h - pad
    for i, ((wf, wc, zf, zc, key), h) in enumerate(zip(ROWS, heights)):
        y0 = y_top - h
        ax = fig.add_axes([0.0, y0 / fig_h, WHOLE_IN / W_IN, h / fig_h])
        ax.imshow(Image.open(RD / wf).convert("RGB").crop(wc))
        ax.set_axis_off()
        ax.text(0.005, 0.985, f"({'ab'[i]})", transform=ax.transAxes, ha="left", va="top", fontsize=11,
                fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))
        kx, ky = rep[key]["kite_px"][0] - wc[0], rep[key]["kite_px"][1] - wc[1]
        ax.add_patch(Circle((kx, ky), R_CIRCLE, fill=False, ec=INK, lw=1.0))
        zw = W_IN - WHOLE_IN - GAP_IN - 0.02
        zim = Image.open(RD / zf).convert("RGB").crop(zc)
        zh = min(h, zw * zim.size[1] / zim.size[0])
        zw = zh * zim.size[0] / zim.size[1]
        x_ins = W_IN - 0.02 - zw
        ins = fig.add_axes([x_ins / W_IN, (y0 + (h - zh) / 2) / fig_h, zw / W_IN, zh / fig_h])
        ins.imshow(zim)
        ins.set_xticks([]); ins.set_yticks([])
        for s in ins.spines.values():
            s.set_edgecolor(INK); s.set_linewidth(0.8)
        # arrow from the circle to the left edge of the inset, at its middle
        ex = (x_ins / W_IN * W_IN - 0.0) / WHOLE_IN * (wc[2] - wc[0])
        ey = (h - h / 2) / h * (wc[3] - wc[1])
        d = ((ex - kx) ** 2 + (ey - ky) ** 2) ** 0.5
        sx, sy = kx + R_CIRCLE * (ex - kx) / d, ky + R_CIRCLE * (ey - ky) / d
        fig.add_artist(ConnectionPatch(xyA=(sx, sy), coordsA=ax.transData, xyB=(0.0, 0.5), coordsB=ins.transAxes,
                                       arrowstyle="-|>", mutation_scale=9, color=INK, lw=1.0, shrinkA=0, shrinkB=1))
        y_top = y0 - pad
    fig.savefig(OUT / "fig_array_states.png", dpi=300)
    fig.savefig(OUT / "fig_array_states.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
    print("done")
