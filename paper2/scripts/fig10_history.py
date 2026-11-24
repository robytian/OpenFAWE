"""Fig. 10: time histories of the table-based flight (E4) and the vortex-method flight (B'-6) over a whole flight.

(a) height above ground, (b) bridle tension, (c) ground power, (d) cumulative ground energy; the span of the five
vortex-method modes of the vortex-method flight is shaded.
Data: data/attitude/s0b-e4-attitude.csv and bp7-attitude.csv (2026-11-07, OF-0010 revision 24
addendum 4; every 0.1 s, columns as in the receipts beside them). Report only.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
GREY = "#8f8d86"
VORTEX = ("HoverAccel", "TransIn", "CrosswindNormal", "CrosswindPrepTransOut", "HoverTransOut")


def load(name):
    rows = list(csv.DictReader(open(ROOT / f"data/attitude/{name}", encoding="utf-8")))
    f = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
    return dict(t=f("t_s"), h=f("height_m"), T=f("tension_bridle_N") / 1e3, P=f("P_g_W") / 1e3,
                E=f("cum_ground_J") / 1e6, mode=[r["mode"] for r in rows])


def main():
    fs.apply()
    a, b = load("s0b-e4-attitude.csv"), load("bp7-attitude.csv")
    inv = [i for i, m in enumerate(b["mode"]) if m in VORTEX]
    t0, t1 = b["t"][inv[0]], b["t"][inv[-1]]
    fig, axs = plt.subplots(2, 2, figsize=(fs.DOUBLE, 0.56 * fs.DOUBLE), sharex=True,
                            gridspec_kw=dict(hspace=0.12, wspace=0.26))
    spec = [("h", "height (m)"), ("T", "tension (kN)"), ("P", r"$P_g$ (kW)"), ("E", r"$E_g$ (MJ)")]
    for ax, (k, lab), let in zip(axs.flat, spec, "abcd"):
        ax.axvspan(t0, t1, color=fs.C["blue"], alpha=0.07, lw=0)
        ax.plot(a["t"], a[k], color=GREY, lw=1.3, label="table-based flight")
        ax.plot(b["t"], b[k], color=fs.C["blue"], lw=0.7, label="vortex-method flight")
        ax.set_ylabel(lab)
        fs.panel_letter(ax, let, x=-0.17, y=1.0)
    axs[1, 0].set_ylim(-1300, 700)
    for ax in axs[1]:
        ax.set_xlabel("time (s)")
        ax.set_xlim(0, 1450)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(left=0.075, right=0.99)  # fill the 190 mm width
    fs.save(fig, str(OUT / "fig10_history"))


if __name__ == "__main__":
    main()
