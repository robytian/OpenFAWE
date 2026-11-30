"""Graphical abstract.

Left, the whole system in crosswind flight (render_overview_main.png, the render of Fig. 1a), standing upright.
Right top, ground electrical power of the whole vortex-method flight at 10 m/s against time (data/attitude/bp7-attitude.csv,
the data of Fig. 10c), positive (generation) and negative (consumption) parts filled.
Right bottom, the free vortex wake: the airframe with its wake panels and rotor ring tubes (render_overview_kite.png, Fig. 1b),
and the crosswind wake seen from the ground-station side and from the side (render_wake_0044979*.png, Fig. 12d, e).
No text inside the panels except axis labels and the legend. Elsevier minimum 531 x 1328 px (h x w);
written at 1328 x 3320 px. Report only.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"


def trim(im, pad=10):
    a = np.asarray(im.convert("L"))
    ys, xs = np.where(a < 248)
    return im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0),
                    min(xs.max() + pad, im.size[0]), min(ys.max() + pad, im.size[1])))


def show(fig, rect, im):
    """Place an image in rect (figure fractions) keeping its aspect ratio, centred."""
    W, H = fig.get_size_inches()
    x, y, w, h = rect
    iw, ih = im.size
    box = w * W / (h * H)
    if iw / ih > box:          # image wider than the box: fit width
        hh = h * box / (iw / ih)
        rect = (x, y + (h - hh) / 2, w, hh)
    else:                      # fit height
        ww = w * (iw / ih) / box
        rect = (x + (w - ww) / 2, y, ww, h)
    ax = fig.add_axes(rect)
    ax.imshow(im)
    ax.set_axis_off()


def main():
    fs.apply()
    rows = list(csv.DictReader(open(ROOT / "data/attitude/bp7-attitude.csv", encoding="utf-8")))
    t = np.array([float(r["t_s"]) for r in rows])
    P = np.array([float(r["P_g_W"]) if r["P_g_W"] else np.nan for r in rows]) / 1e3
    ok = np.isfinite(P)
    t, P = t[ok], P[ok]

    system = trim(Image.open(OUT / "render_overview_main.png").convert("RGB"))
    kite = trim(Image.open(OUT / "render_overview_kite.png").convert("RGB"))
    front = trim(Image.open(OUT / "render_wake_0044979.png").convert("RGB"))
    side = trim(Image.open(OUT / "render_wake_0044979_side.png").convert("RGB"))

    fig = plt.figure(figsize=(6.64, 2.656))  # 1328 x 3320 px at 500 dpi
    show(fig, (0.0, 0.01, 0.245, 0.98), system)

    ax = fig.add_axes([0.335, 0.63, 0.65, 0.34])
    ax.axhline(0, color=fs.AXIS, lw=0.5)
    ax.fill_between(t, 0, P, where=P >= 0, color=fs.C["blue"], lw=0, interpolate=True, label="generation")
    ax.fill_between(t, 0, P, where=P < 0, color="#b9b6ae", lw=0, interpolate=True, label="consumption")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(-1100, 1150)
    ax.set_yticks([-1000, -500, 0, 500, 1000])
    ax.set_xlabel("time (s)", fontsize=8.5, labelpad=1)
    ax.set_ylabel("ground power (kW)", fontsize=8.5, labelpad=1)
    ax.tick_params(labelsize=8, length=2, pad=1.5)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8, handlelength=1.2, columnspacing=1.0,
              borderaxespad=0.1)

    show(fig, (0.255, 0.0, 0.34, 0.50), kite)
    show(fig, (0.605, 0.0, 0.19, 0.50), front)
    show(fig, (0.80, 0.0, 0.20, 0.50), side)

    plt.rcParams["savefig.bbox"] = "standard"  # keep the exact 1328 x 3320 px canvas
    fig.savefig(OUT / "graphical_abstract.png", dpi=500, facecolor="white")
    print(Image.open(OUT / "graphical_abstract.png").size)


if __name__ == "__main__":
    main()
