"""Fig. 12: the five stored wake states of the vortex-method flight (B'-6), composed from render_wake_states.py.

(a) HoverAccel, (b) TransIn, (c) HoverTransOut: close-up views clipped to a cube around the airframe;
(d) CrosswindNormal seen from the ground-station side and (e) the same state seen from the side, normal to the mean wind
(the CrosswindPrepTransOut state 2 s into that mode showed the same loops and is no
longer drawn): the whole wake, airframe drawn enlarged, flight path of the wake age.
Colour bar below: |Gamma| of the lifting-surface wake lines. Rotor ring tubes in red. Data: data/fig17 (OF-0010 revision
19 addenda 21, 30). Report only.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
from render_wake_states import CMAP, GAMMA_MAX, RING  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"


def main():
    fs.apply()
    meta = json.loads((OUT / "render_wake_states.json").read_text(encoding="utf-8"))
    by_f = {m["file"]: m for m in meta["states"]}
    fig = plt.figure(figsize=(fs.DOUBLE, 0.74 * fs.DOUBLE))
    top = [("render_wake_0038759.png", "(a)"), ("render_wake_0039261.png", "(b)"), ("render_wake_0091389.png", "(c)")]
    bot = [("render_wake_0044979.png", "(d)"), ("render_wake_0044979_side.png", "(e)")]
    for i, (f, lab) in enumerate(top):
        ax = fig.add_axes([0.005 + i * 0.333, 0.585, 0.323, 0.405])
        place(ax, by_f[f], lab)
    for i, (f, lab) in enumerate(bot):
        ax = fig.add_axes([0.08 + i * 0.44, 0.125, 0.40, 0.445])
        place(ax, by_f[f], lab)
    cax = fig.add_axes([0.12, 0.070, 0.34, 0.017])
    cb = fig.colorbar(ScalarMappable(Normalize(0, GAMMA_MAX), CMAP), cax=cax, orientation="horizontal",
                      extend="max")
    cb.set_label(r"$|\Gamma|$ of the lifting-surface wake (m$^2$ s$^{-1}$)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    fig.legend(handles=[Line2D([], [], color=RING, lw=1.6, alpha=0.8, label="rotor ring tubes"),
                        Line2D([], [], color="#8f8d86", lw=1.6, label="flight path over the wake age")],
               loc="lower left", bbox_to_anchor=(0.56, 0.010), ncol=1, frameon=False, fontsize=8.5)
    fs.save(fig, str(OUT / "fig13_wake_states"))
    (OUT / "fig13_wake_states.receipt.json").write_text(json.dumps(dict(
        sources=["data/fig17/wake_*.vtp", "data/fig17/surfaces_*.vtp", "data/fig17/fuselage_*.vtp",
                 "data/s8-bp6/s8-trajectory3d-Bprime.csv"], renders=meta), indent=1), encoding="utf-8")


def place(ax, m, lab):
    img = plt.imread(OUT / m["file"])
    ax.imshow(img, interpolation="lanczos")
    ax.set_axis_off()
    ax.text(0.0, 1.0, lab, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    wx, wy = m["wind_label"]
    if m["view"] == "wide":
        ax.text(wx - 40, wy, r"$\mathbf{U}_\infty$", ha="right", va="center", fontsize=10, color=fs.INK)
    else:
        ax.text(wx, wy - 14, r"$\mathbf{U}_\infty$", ha="center", va="bottom", fontsize=10, color=fs.INK)


if __name__ == "__main__":
    main()
