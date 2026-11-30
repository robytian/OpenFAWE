"""Fig. 11: trajectories of the table-based flight (E4) and the vortex-method flight (B'-6).

(a) whole flight in 3D (render_trajectories.py); (b) the crosswind segment (CrosswindNormal) seen from the ground
station along the mean crosswind position: xi_1 horizontal, xi_2 completing the right-handed set with the view direction.
Data: data/s8-bp6/s8-trajectory3d-{E4,Bprime}.csv (OF-0010 revision 24 addendum 4). Report only.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
GREY = "#8f8d86"


def load(name):
    rows = list(csv.DictReader(open(ROOT / f"data/s8-bp6/s8-trajectory3d-{name}.csv")))
    rows = [r for r in rows if r["mode"] == "CrosswindNormal"]
    return np.array([[float(r["x_g_m"]), -float(r["y_g_m"]), float(r["height_m"])] for r in rows])


def main():
    fs.apply()
    PT, PV = load("E4"), load("Bprime")
    c = np.vstack([PT, PV]).mean(axis=0)
    e3 = c / np.linalg.norm(c)
    e1 = np.cross([0.0, 0.0, 1.0], e3)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    img = plt.imread(OUT / "render_trajectories.png")
    meta = json.loads((OUT / "render_trajectories.json").read_text(encoding="utf-8"))
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(fs.DOUBLE, 0.43 * fs.DOUBLE))
    axa = fig.add_axes([0.0, 0.0, 0.60, 1.0])
    axa.imshow(img, interpolation="lanczos")
    axa.set_axis_off()
    axa.text(0.01, 0.99, "(a)", transform=axa.transAxes, fontsize=11, fontweight="bold", va="top")
    wx, wy = meta["wind_label"]
    axa.text(wx, wy - 18, r"$\mathbf{U}_\infty$", ha="center", va="bottom", fontsize=11, color=fs.INK)
    axb = fig.add_axes([0.70, 0.27, 0.29, 0.68])
    axb.plot(PT @ e1, PT @ e2, color=GREY, lw=1.6, label="table-based flight")
    axb.plot(PV @ e1, PV @ e2, color=fs.C["blue"], lw=0.8, label="vortex-method flight")
    axb.set_aspect("equal")
    axb.set_xlabel(r"$\xi_1$ (m)")
    axb.set_ylabel(r"$\xi_2$ (m)")
    axb.legend(loc="upper center", bbox_to_anchor=(0.45, -0.20), ncol=1, fontsize=8.5, frameon=False)
    axb.text(-0.36, 1.08, "(b)", transform=axb.transAxes, fontsize=11, fontweight="bold", va="top")
    fs.save(fig, str(OUT / "fig12_trajectories"))
    (OUT / "fig12_trajectories.receipt.json").write_text(json.dumps(dict(
        sources=["data/s8-bp6/s8-trajectory3d-E4.csv", "data/s8-bp6/s8-trajectory3d-Bprime.csv"], view_axis=e3.tolist()),
        indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
