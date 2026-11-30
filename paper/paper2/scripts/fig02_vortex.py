"""Fig. 2: the vortex model. (a) whole vortex system of the M600 model (schematic render, render_vortex_system.py)
with the convection laws of the free and the older wake rows, and two boxes zoomed in (b) and (c);
(b) lifting-surface lattice and the first wake rows (top view, schematic): bound vortex at the quarter chord, control
    point at the three-quarter chord, shed and trailing filaments (src/aero/wake.py, vsm_wake.py at b1d96f3);
(c) rotor slipstream as a tube of rings (side view, schematic): ring spacing h, surface core sigma, distance d of a
    load point from the tube wall, sub-rings at the surface points (paper 1, T3; ring_wake.py options).
The two closure weights are in Fig. A.2 (figA2_weights.py).
"""
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle, Polygon, Rectangle, ConnectionPatch
from PIL import Image
import json

sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
import figstyle as fs

OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/out/"
BOUND = fs.C["red"]
FREE = fs.C["blue"]
FROZ = "#9bbbe6"


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def panel_a(ax):
    ax.set_aspect("equal")
    ax.set_axis_off()
    n = 6                       # spanwise panels drawn
    y = np.linspace(0, 6.0, n + 1)
    c = 1.4
    le = np.zeros_like(y)
    te = le + c
    ax.add_patch(Polygon(np.c_[np.r_[le, te[::-1]], np.r_[y, y[::-1]]], closed=True, fc="#eceae3", ec=fs.INK2, lw=0.7))
    for yi in y:
        ax.plot([0, c], [yi, yi], color=fs.INK2, lw=0.5)
    xb = 0.25 * c
    ax.plot([xb, xb], [y[0], y[-1]], color=BOUND, lw=2.0)
    ym = 0.5 * (y[:-1] + y[1:])
    ax.plot(np.full(n, 0.75 * c), ym, "x", color=fs.INK, ms=4, mew=0.9)
    ax.plot(np.full(n, 0.25 * c), ym, "o", color=fs.INK, ms=2.4)
    rows = 7
    dx = 0.55
    xs = []
    for r in range(rows):
        sag = 0.012 * r ** 1.5 * np.sin(np.pi * (y - y[0]) / (y[-1] - y[0]))
        roll = np.zeros_like(y)
        roll[0] += 0.02 * r ** 1.4
        roll[-1] -= 0.02 * r ** 1.4
        xs.append((c + dx * r + sag, y + roll))
    for r, (xr, yr) in enumerate(xs):
        ax.plot(xr, yr, color=FREE, lw=0.9)
        if r + 1 < len(xs):
            xn, yn = xs[r + 1]
            for j in range(n + 1):
                ax.plot([xr[j], xn[j]], [yr[j], yn[j]], color=FREE, lw=0.6)
    ax.annotate("", xy=(-0.4, 3.0), xytext=(-2.0, 3.0), arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=1.0))
    t = dict(fontsize=10.5, color=fs.INK)
    ax.text(-1.2, 3.25, r"$\mathbf{U}_\infty$", ha="center", va="bottom", **t)
    ax.text(xb - 0.15, y[-1] + 0.25, r"$\Gamma_i^{\,n+1}$", ha="right", va="bottom", color=BOUND, fontsize=10.5)
    ax.text(0.75 * c, y[0] - 0.12, r"$\mathbf{x}^{3/4}_i$", ha="center", va="top", **t)
    ax.text(0.25 * c - 0.15, y[0] - 0.12, r"$\mathbf{x}^{1/4}_i$", ha="right", va="top", **t)
    ax.text(c + 2.2 * dx, y[-1] + 0.55, r"$\Gamma^{n+1}-\Gamma^{n}$", ha="left", va="bottom", **t)
    ax.plot([c + 1.0 * dx, c + 2.15 * dx], [y[-1] - 0.3, y[-1] + 0.62], color=fs.MUTED, lw=0.5)
    ax.text(c + 4.6 * dx, y[0] - 0.55, r"$\Gamma_{j}-\Gamma_{j-1}$", ha="center", va="top", **t)
    ax.plot([c + 4.2 * dx, c + 4.6 * dx], [y[1], y[0] - 0.5], color=fs.MUTED, lw=0.5)
    ax.set_xlim(-2.2, c + dx * (rows - 1) + 0.6)
    ax.set_ylim(-1.5, y[-1] + 1.3)


def panel_b(ax):
    ax.set_aspect("equal")
    ax.set_axis_off()
    R = 1.15
    # disc
    ax.plot([0, 0], [-R, R], color=fs.INK, lw=2.0)
    h = 0.42
    nring = 13
    for k in range(1, nring + 1):
        x = k * h
        a = max(0.25, 1 - 0.05 * k)
        ax.add_patch(Ellipse((x, 0), 0.22, 2 * R, fc="none", ec=fs.C["red"], lw=0.8, alpha=a))
    # wall lines
    ax.plot([0, nring * h + 0.2], [R, R], color=fs.C["red"], lw=0.5, ls=(0, (1, 2)))
    ax.plot([0, nring * h + 0.2], [-R, -R], color=fs.C["red"], lw=0.5, ls=(0, (1, 2)))
    # wing section below the tube (load point at distance d from the wall)
    xs = 3.0
    yw = -R - 0.55
    wing = np.array([[xs - 0.9, yw], [xs - 0.6, yw + 0.12], [xs + 0.4, yw + 0.10], [xs + 1.4, yw], [xs + 0.4, yw - 0.05],
                     [xs - 0.6, yw - 0.07]])
    ax.add_patch(Polygon(wing, closed=True, fc="#eceae3", ec=fs.INK2, lw=0.7))
    lp = (xs - 0.35, yw + 0.04)
    ax.plot(*lp, "o", color=fs.INK, ms=2.6)
    ax.annotate("", xy=(lp[0], -R), xytext=(lp[0], lp[1]), arrowprops=dict(arrowstyle="<->", color=fs.INK2, lw=0.6,
                                                                       shrinkA=1, shrinkB=0, mutation_scale=6))
    ax.text(lp[0] - 0.08, 0.5 * (lp[1] - R), r"$d$", ha="right", va="center", fontsize=10.5)
    # surface core around the wall crossing of one ring, and sub-rings
    xr = 7 * h
    ax.add_patch(Circle((xr, -R), 0.28, fc="none", ec=fs.INK2, lw=0.6, ls=(0, (2, 1.5))))
    ax.text(xr + 0.32, -R + 0.22, r"$\sigma$", ha="left", va="bottom", fontsize=10.5)
    for f in (0.25, 0.5, 0.75):
        ax.add_patch(Ellipse((xr + f * h, 0), 0.22, 2 * R, fc="none", ec=fs.C["orange"], lw=0.5, ls=(0, (1.5, 1.5))))
    # spacing
    ax.annotate("", xy=(3 * h, R + 0.25), xytext=(2 * h, R + 0.25),
                arrowprops=dict(arrowstyle="<->", color=fs.INK2, lw=0.6, shrinkA=0, shrinkB=0, mutation_scale=6))
    ax.text(2.5 * h, R + 0.33, r"$h$", ha="center", va="bottom", fontsize=10.5)
    # velocities
    ax.annotate("", xy=(-0.2, 0.0), xytext=(-1.05, 0.0), arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=1.0))
    ax.text(-0.62, 0.12, r"$V$", ha="center", va="bottom", fontsize=10.5)
    ax.annotate("", xy=(nring * h + 1.3, 0.0), xytext=(nring * h + 0.35, 0.0),
                arrowprops=dict(arrowstyle="-|>", color=fs.C["red"], lw=1.0))
    ax.text(nring * h + 0.8, 0.12, r"$V+\gamma/2$", ha="center", va="bottom", fontsize=10.5, color=fs.C["red"])
    ax.text(0.0, R + 0.25, r"$T$", ha="center", va="bottom", fontsize=10.5)
    ax.text(5 * h, 0.0, r"$\Gamma_r$", ha="center", va="center", fontsize=10.5, color=fs.C["red"],
            bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xlim(-1.15, nring * h + 1.5)
    ax.set_ylim(-R - 1.0, R + 0.8)


def panel_render(ax, meta):
    img = Image.open(OUT + "render_vortex_system.png")
    w, h = meta["size"]
    ax.imshow(img)
    ax.set_xlim(0, w)
    ax.set_ylim(h + 120, -10)
    ax.set_axis_off()
    an = meta["anchors"]
    t = dict(fontsize=10.5, color=fs.INK)
    lead = dict(arrowstyle="-", color=fs.INK2, lw=0.5, shrinkA=2, shrinkB=0)
    x, y = an["wind"]
    ax.text(x, y - 70, r"$\mathbf{U}_a$", ha="center", va="bottom", **t)
    x, y = an["lift"]
    ax.text(x + 50, y + 40, r"$\mathbf{L}$", ha="left", va="top", **t)
    x, y = an["bound"]
    ax.annotate(r"$\Gamma_i$", xy=(x, y), xytext=(x + 190, y + 55), ha="center", va="center", color=BOUND,
                fontsize=10.5, arrowprops=lead)
    x, y = an["rings"]
    ax.annotate(r"$\Gamma_r$", xy=(x, y), xytext=(x - 330, y - 150), ha="center", va="center", color=fs.C["red"],
                fontsize=10.5, arrowprops=lead, bbox=dict(fc="white", ec="none", pad=0.5))
    x, y = an["nf"]
    ax.text(x - 10, y + 40, r"$N_f$", ha="center", va="top", **t)
    x, y = an["nk"]
    ax.text(x + 25, y + 40, r"$N_k$", ha="left", va="top", **t)
    x, y = an["free"]
    ax.text(x - 60, y + 100, r"$\dot{\mathbf{x}} = \mathbf{U}_\infty + \sum \mathbf{u}$", ha="center", va="top",
            color=FREE, fontsize=10.5)
    x, y = an["frozen"]
    ax.text(x, y + 45, r"$\dot{\mathbf{x}} = \mathbf{U}_\infty$", ha="center", va="top", color="#5d87c4",
            fontsize=10.5)
    pad = 12
    tag = {"b": "right", "c": "left"}      # where the tag sits: (b) below the box on its right, (c) above on its left
    for k, (x0, y0, x1, y1) in meta["boxes"].items():
        ax.add_patch(Rectangle((x0 - pad, y0 - pad), x1 - x0 + 2 * pad, y1 - y0 + 2 * pad, fill=False,
                               ec=fs.INK2, lw=0.8, ls=(0, (3, 2))))
        if tag[k] == "right":
            ax.text(x1 + pad + 10, y1 + pad, f"({k})", ha="left", va="bottom", fontsize=10, fontweight="bold",
                    color=fs.INK, bbox=dict(fc="white", ec="none", pad=0.3))
        else:
            ax.text(x0 - pad - 10, y0 - pad, f"({k})", ha="right", va="top", fontsize=10, fontweight="bold",
                    color=fs.INK, bbox=dict(fc="white", ec="none", pad=0.3))


def main():
    fs.apply()
    meta = json.load(open(OUT + "render_vortex_system.json"))
    w, h = meta["size"]
    top = (h + 130) / w          # height of panel (a) as a fraction of the figure width
    row = 0.28                   # height of panels (b) and (c)
    gap = 0.015
    H = top + gap + row + 0.01
    fig = plt.figure(figsize=(fs.DOUBLE, H * fs.DOUBLE))
    ax_r = fig.add_axes([0.0, (row + gap + 0.01) / H, 1.0, top / H])
    ax_a = fig.add_axes([0.03, 0.01 / H, 0.30, row / H])
    ax_b = fig.add_axes([0.34, 0.01 / H, 0.66, row / H])
    panel_render(ax_r, meta)
    panel_a(ax_a)
    panel_b(ax_b)
    fs.panel_letter(ax_r, "a", x=0.0, y=0.97)
    fs.panel_letter(ax_a, "b", x=0.0, y=0.98)
    fs.panel_letter(ax_b, "c", x=0.0, y=0.98)
    fs.save(fig, OUT + "fig02_vortex")


if __name__ == "__main__":
    main()
