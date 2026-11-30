"""Time histories of the five C1 vortex-method whole flights (paper 3, section 4.1).

Input: every tenth control period of C1-R1 to C1-R4 (simulation session, 2026-11-23,
`fig/data/c1-whole-flights-20261123/`, columns k, t_s, mode, platform_x/y/z_g_m, yaw/pitch/roll_rad,
anchor_tension_N, ground_power_W). Left column the whole flight, right column a crosswind window.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "c1-whole-flights-20261123"
OUT = Path(__file__).resolve().parents[1] / "out"
WIN = (740.0, 800.0)

RUNS = [  # (file, legend, colour, dash, width, z-order)
    ("c1-r4", "N5, fixed platform", fs.INK2, (0, (4, 2)), 1.0, 2),
    ("c1-r1", "N2, still water", fs.C["blue"], "solid", 0.9, 3),
    ("c1-r2", "N3, regular waves", fs.C["orange"], "solid", 0.9, 4),
    ("c1-r3", "N4, JONSWAP", fs.C["aqua"], "solid", 0.9, 5),
]
ROWS = [
    ("ground_power_W", 1e-3, "Ground power (kW)"),
    ("anchor_tension_N", 1e-3, "Anchor tension (kN)"),
    ("platform_x_g_m", 1.0, "Deck surge (m)"),
    ("platform_z_g_m", -1.0, "Deck heave (m)"),  # g frame z points down, plotted upward positive
    ("pitch_rad", -180.0 / np.pi, "Pitch (°)"),  # OpenFAST PtfmPitch, g frame z points down
]


def main():
    fs.apply()
    data = {f: pd.read_csv(DATA / f"{f}-every10.csv.gz") for f, *_ in RUNS}
    cw = data["c1-r1"]
    cw = cw.loc[cw["mode"].isin(["CrosswindNormal", "CrosswindPrepTransOut"]), "t_s"]
    cw_span = (cw.min(), cw.max())

    fig, axes = plt.subplots(len(ROWS), 2, figsize=(fs.DOUBLE, 205 * fs.MM),
                             gridspec_kw={"width_ratios": [1.75, 1.0], "hspace": 0.32, "wspace": 0.22},
                             sharex="col")
    letters = iter("abcdefghij")
    for i, (col, scale, label) in enumerate(ROWS):
        for j in (0, 1):
            ax = axes[i, j]
            if j == 0:
                ax.axvspan(*cw_span, color=fs.GRID, lw=0, zorder=0)
                ax.axvspan(*WIN, color="#c9c8c0", lw=0, zorder=0.5)
            for f, name, colour, dash, lw, z in RUNS:
                d = data[f]
                if j == 1:
                    d = d[(d.t_s >= WIN[0]) & (d.t_s <= WIN[1])]
                ax.plot(d.t_s, d[col] * scale, color=colour, ls=dash, lw=lw if j == 1 else 0.6 * lw,
                        zorder=z, label=name)
            if j == 0:
                ax.set_ylabel(label)
                ax.set_xlim(0, 1320)
            else:
                ax.set_xlim(*WIN)
            fs.panel_letter(ax, next(letters), x=0.0, y=1.03)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    handles += [Patch(color=fs.GRID, lw=0), Patch(color="#c9c8c0", lw=0)]
    labels += ["Crosswind", "Window in (b, d, f, h, j)"]
    order = [1, 2, 3, 0, 4, 5]
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="lower center",
               bbox_to_anchor=(0.5, 0.905), ncol=3, columnspacing=1.6, handlelength=2.0)
    fs.save(fig, str(OUT / "fig_c1_histories"))


if __name__ == "__main__":
    main()
