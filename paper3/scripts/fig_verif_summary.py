"""Summary of the verification checks of paper 3 (Part II): difference from the reference
against the bound written before the computation.

Usage:  python fig_verif_summary.py

Values are the results of the verification runs reported in v19 (Tables 7, 9, 10 and 11 of v19),
OF-0011 receipts in fig/data/verif. A missing bound means that the check had no bound.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"

GROUPS = [
    ("Structure", [
        ("Cantilever, tip force", 1.6e-13, None),
        ("Cantilever, tip moment", 1.7e-4, None),
        ("Static beam cases", 3.0e-3, None),
        ("Rotating blade", 1.36e-2, None),
        ("M600 mass properties", 1.2e-6, None),
        ("Modal basis orthogonality", 3.1e-15, None),
        ("Static aeroelasticity, rigid limit", 5.9e-8, None),
    ]),
    ("Hydrodynamics and mooring", [
        ("HydroDyn interface", 9.8e-8, None),
        ("Motion, $H_s$ = 1.5 m", 6.4e-3, 2e-2),
        ("Fairlead tension, $H_s$ = 1.5 m", 7.9e-5, 2e-2),
        ("Motion, $H_s$ = 6 m", 1.47e-2, 2e-2),
        ("Fairlead tension, $H_s$ = 6 m", 3.2e-4, 2e-2),
        ("Quasi-static mooring", 3.7e-3, None),
        ("MoorDyn-C against MoorDyn-F", 1.1e-3, None),
        ("Farm mooring, replayed motion", 1.14e-3, 1e-2),
        ("Two platforms, motion", 1.49e-2, 2e-2),
        ("Two platforms, tension", 3.5e-3, 2e-2),
    ]),
    ("Coupling", [
        ("Ground station, tether and buoy", 2.2e-11, None),
        ("Event location", 3.6e-4, None),
        ("Tether step halved", 4.9e-5, 1e-2),
        ("Coupling step halved", 6.4e-4, 1e-2),
        ("Hydrodynamic loads in flight", 3.6e-3, 2e-2),
        ("Mooring loads in flight", 1.52e-2, 2e-2),  # v29: comparison ends at 819 s
        ("Platform energy balance", 7.0e-4, 1e-3),
        ("Energy account per period", 9.2e-16, 1e-9),
        ("Wave phase shift, heave load", 4.7e-4, None),
    ]),
]

XMIN, XMAX = 1e-17, 1e-1


def main():
    fs.apply()
    n = [len(g[1]) for g in GROUPS]
    fig, axs = plt.subplots(3, 1, figsize=(fs.DOUBLE, 150 * fs.MM), sharex=True,
                            gridspec_kw={"height_ratios": n, "hspace": 0.12})
    for k, (ax, (_, rows)) in enumerate(zip(axs, GROUPS)):
        y = np.arange(len(rows))[::-1]
        vals = np.array([r[1] for r in rows])
        ax.barh(y, vals - XMIN, left=XMIN, height=0.62, color=fs.C["blue"], edgecolor="none")
        for yi, (_, _, b) in zip(y, rows):
            if b is not None:
                ax.plot([b, b], [yi - 0.42, yi + 0.42], color=fs.INK, lw=1.6, solid_capstyle="butt")
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xscale("log")
        ax.set_xlim(XMIN, XMAX)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", which="major", color=fs.GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.text(-0.02, 1.0, f"({'abc'[k]})", transform=ax.transAxes, fontsize=11, fontweight="bold",
                ha="right", va="bottom", color=fs.INK)
    axs[-1].set_xlabel("Relative difference from the reference")
    axs[-1].xaxis.set_major_locator(plt.LogLocator(base=10, numticks=20))
    axs[-1].set_xticks([1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
    handles = [Patch(color=fs.C["blue"], label="Difference"),
               Line2D([0], [0], color=fs.INK, lw=1.6, label="Bound")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.62, 0.89), ncol=2,
               columnspacing=1.5)
    fs.save(fig, str(OUT / "fig_verif_summary"))


if __name__ == "__main__":
    main()
