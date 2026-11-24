"""Fig. 7: crosswind lift of the present lifting-surface model and of Makani's simulator in
the ten crosswind field flights CW-01...CW-10 of the M600 (FL6', OF-0010 revision 17 addenda 2 and 3).

(a) Lift coefficient along the crosswind loop, per flight: the flight-derived value, Makani's simulator and the present
    model at the same recorded state, as means over twelve 30-degree bins of the controller's loop angle of the 1000
    sampled states of each flight. Data: data/fl6p/fl6p-cl-by-loop-angle.csv (repository
    results/fl6p-loop-figure-20261109, statistics extracted on node 1; the flight logs stay there). The present model is
    the lifting-surface model of revision 17.1 (straight wake, quasi-steady), not the free wake.
(b) sum L / sum L_flight - 1 per flight; lines: medians over the ten flights.
(c) slope of the lift-coefficient difference against the angle of attack per flight (FL3(b)), with its 95 % interval.
Data for (b), (c): data/res/s1b-fl6-prime-summary.json. Nothing is recomputed.
"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/res/s1b-fl6-prime-summary.json"
BINS = ROOT / "data/fl6p/fl6p-cl-by-loop-angle.csv"
OUT = ROOT / "out"
SER = (("CL_flight", "flight-derived", fs.INK, "^", "-"),
       ("CL_simulator", "Makani simulator", fs.C["orange"], "o", (0, (3, 1.6))),
       ("CL_ours", "present model", fs.C["blue"], "s", "-"))


def main():
    fs.apply()
    d = json.loads(SRC.read_text(encoding="utf-8"))
    rows = d["rows"]
    names = [r["flight"].replace("CW-", "") for r in rows]
    ours = np.array([r["ours_ratio_minus_one"] for r in rows]) * 100
    sim = np.array([r["simulator_ratio_minus_one"] for r in rows]) * 100
    slope = np.array([r["FL3b"]["slope_per_rad"] for r in rows])
    ci = np.array([r["FL3b"]["interval_95_per_rad"] for r in rows])
    by = defaultdict(list)
    for r in csv.DictReader(open(BINS, encoding="utf-8")):
        by[r["flight"]].append(r)

    fig = plt.figure(figsize=(fs.DOUBLE, 0.80 * fs.DOUBLE))
    top = fig.add_gridspec(2, 5, left=0.075, right=0.985, top=0.925, bottom=0.46, wspace=0.42, hspace=0.42)
    bot = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.35, bottom=0.065, wspace=0.30, width_ratios=[1.25, 1.0])

    # (a) lift coefficient along the loop
    for k, name in enumerate(sorted(by)):
        ax = fig.add_subplot(top[k // 5, k % 5])
        b = sorted(by[name], key=lambda r: int(r["bin"]))
        x = np.array([float(r["loop_angle_centre_deg"]) for r in b])
        for key, _, col, mk, ls in SER:
            ax.plot(x, [float(r[key]) for r in b], color=col, ls=ls, lw=1.1, marker=mk, ms=3.0, mew=0)
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 180, 360])
        ax.set_title(name, fontsize=9, pad=2)
        if k % 5 == 0:
            ax.set_ylabel(r"$C_L$")
        if k >= 5:
            ax.set_xlabel(r"loop angle ($\degree$)")
        else:
            ax.set_xticklabels([])
        if k == 0:
            fs.panel_letter(ax, "a", x=-0.55, y=1.16)

    # (b) summed-lift ratio
    x = np.arange(len(rows))
    ax = fig.add_subplot(bot[0])
    ax.axhline(0, color=fs.AXIS, lw=0.6)
    for xi, o, s in zip(x, ours, sim):
        ax.plot([xi, xi], [o, s], color=fs.GRID, lw=1.2, zorder=1)
    ax.plot(x, sim, "o", color=fs.C["orange"], ms=5.5, mew=0, zorder=3)
    ax.plot(x, ours, "s", color=fs.C["blue"], ms=5.5, mew=0, zorder=3)
    ax.axhline(d["median_of_absolute_ratios"] * 100, color=fs.C["blue"], lw=0.9, ls=(0, (3, 2)))
    ax.axhline(d["report_median_of_absolute_ratios_simulator"] * 100, color=fs.C["orange"], lw=0.9, ls=(0, (3, 2)))
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel("crosswind flight CW-")
    ax.set_ylabel(r"$\sum L/\sum L_\mathrm{flight} - 1$ (%)")
    ax.set_ylim(0, 30)
    fs.panel_letter(ax, "b", x=-0.13, y=1.0)

    # (c) slope of the lift-coefficient difference against the angle of attack
    ax = fig.add_subplot(bot[1])
    ax.errorbar(x, slope, yerr=[slope - ci[:, 0], ci[:, 1] - slope], fmt="s", color=fs.C["blue"], ms=5, mew=0,
                ecolor=fs.C["blue"], elinewidth=1.0, capsize=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel("crosswind flight CW-")
    ax.set_ylabel(r"$\partial(C_L - C_{L,\mathrm{flight}})/\partial\alpha$ (1/rad)")
    ax.set_ylim(0, 10)
    fs.panel_letter(ax, "c", x=-0.17, y=1.0)

    handles = [Line2D([], [], color=col, ls=ls, lw=1.1, marker=mk, ms=4.5, mew=0) for _, _, col, mk, ls in SER]
    fig.legend(handles, [s[1] for s in SER], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    OUT.mkdir(exist_ok=True)
    fs.save(fig, str(OUT / "fig07_flights"))
    rec = dict(sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (SRC, BINS)},
               median_ours=d["median_of_absolute_ratios"], median_simulator=d["report_median_of_absolute_ratios_simulator"],
               verdict=d["verdict"])
    (OUT / "fig07_flights.receipt.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
