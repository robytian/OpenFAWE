"""Fig. 15: crosswind loops in IEC
normal turbulence (mean wind 10 m/s, three turbulent fields that differ only in the random seed).

(a) mean ground power of each whole loop of CrosswindNormal of the table-based flights in the three fields against the
    mean wind met by the kite over the loop, with the periodic loop power of the table-based flights in uniform wind
    (Table 10); first (entry) loop of each flight excluded.
(b) mean shortfall of the loop power from the uniform-wind
    curve at the wind met, per turbulent field, and the mean of the three with its 95 % confidence interval (t, 2 dof).
(c) ground power of each whole loop against the loop number: vortex-method flight in field 1 (B2-F3) and the
    table-based flight in the same field (F1); dashed lines, periodic loop power in uniform wind of 10 m/s (vortex
    method 87.9 kW, table-based 56.6 kW, the dashed curve of (a) at 10 m/s). Loops matched by number (the wind met by
    F3 was not recorded).
Data: data/b2three/ (OF-0010 revision 23 addenda 14, 18, 19); data/b2-f3/b2-f3-laps-vs-bp6.csv (revision 23 addenda
21-23, receipt results/b2-f3-node2-82feac70/); data/cycle/cycle-vortex-anchors.json. Report only.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "b2three"
OUT = ROOT / "out"
GREY = "#8f8d86"
FIELDS = [("F1", "o", "orange"), ("F1b", "s", "aqua"), ("F1c", "^", "violet")]  # field 1 orange, apart from the blue vortex line


def main():
    fs.apply()
    laps = [r for r in csv.DictReader(open(DATA / "b2-laps-three-realizations.csv")) if r["first_lap_excluded"] == "no"]
    curve = list(csv.DictReader(open(DATA / "uniform-Pbar-curve.csv")))
    U = np.array([float(r["V_m_s"]) for r in curve])
    P = np.array([float(r["Pbar_uniform_kW"]) for r in curve])
    anchors = json.loads((ROOT / "data" / "cycle" / "cycle-vortex-anchors.json").read_text(encoding="utf-8"))
    pv10 = [r for r in anchors["rows"] if r["U_m_s"] == 10][0]
    fig = plt.figure(figsize=(fs.DOUBLE, 0.80 * fs.DOUBLE))  # (a)(b) on top, (c) below
    ax = fig.add_axes([0.08, 0.60, 0.52, 0.37])
    bx = fig.add_axes([0.71, 0.60, 0.27, 0.37])
    cx = fig.add_axes([0.08, 0.15, 0.90, 0.33])

    # (a) table-based flights in the three turbulent fields, against the uniform-wind curve
    m = (U >= 8) & (U <= 12)
    v = np.array([float(r["met_wind_mean_m_s"]) for r in laps])
    p = np.array([float(r["lap_ground_power_kW"]) for r in laps])
    key = np.array([r["realization"] for r in laps])
    for f, mk, col in FIELDS:
        sel = key == f
        ax.scatter(v[sel], p[sel], s=26, marker=mk, color=fs.C[col], edgecolor="white", lw=0.5, zorder=3)
    ax.plot(U[m], P[m], color=fs.INK2, lw=1.3, ls="--", marker="D", ms=4, mfc="white", zorder=2)
    ax.set_xlabel(r"wind met over the loop (m s$^{-1}$)")
    ax.set_ylabel("loop ground power (kW)")
    ax.set_xlim(8.4, 12.1)
    fs.panel_letter(ax, "a", x=-0.14, y=1.0)
    means = np.array([np.mean([float(r["delta_kW"]) for r in laps if r["realization"] == key])
                      for key in ("F1", "F1b", "F1c")])
    half = stats.t.ppf(0.975, len(means) - 1) * means.std(ddof=1) / np.sqrt(len(means))

    # (b) shortfall from the uniform-wind curve: one bar per field and the mean of the three with its interval
    short = -means
    bx.bar([0, 1, 2], short, width=0.62, color=[fs.C[c] for _, _, c in FIELDS], zorder=2)
    bx.bar([3.3], [short.mean()], width=0.62, color=fs.C["yellow"], zorder=2)
    bx.errorbar([3.3], [short.mean()], yerr=[[half], [half]], color=fs.INK, capsize=3, lw=1.0, zorder=3)
    bx.set_xticks([0, 1, 2, 3.3])
    bx.set_xticklabels(["1", "2", "3", "mean"])
    bx.set_xlabel("turbulent field")
    bx.set_ylabel("loop power shortfall (kW)")
    bx.set_ylim(0, 25)
    fs.panel_letter(bx, "b", x=-0.30, y=1.0)

    # (b) loop by loop in field 1: vortex method against table-based, with the uniform-wind loop powers
    f3 = list(csv.DictReader(open(ROOT / "data" / "b2-f3" / "b2-f3-laps-vs-bp6.csv")))
    f1 = [r for r in csv.DictReader(open(DATA / "b2-laps-three-realizations.csv")) if r["realization"] == "F1"]
    n = np.array([int(r["lap"]) for r in f3])[1:]
    p3 = np.array([float(r["F3_ground_kW"]) for r in f3])[1:]
    p1 = np.array([float(r["lap_ground_power_kW"]) for r in f1])[1:]
    assert len(p1) == len(p3) == len(n)
    cx.plot(n, p3, "s-", color=fs.C["blue"], lw=1.3, ms=3.6, mew=0, zorder=4)
    cx.plot(n, p1, "o-", color=fs.C["orange"], lw=1.3, ms=3.6, mew=0, zorder=3)
    cx.axhline(pv10["P_bar_vortex_kW"], color=fs.C["blue"], lw=1.0, ls="--", zorder=2)
    cx.axhline(pv10["P_bar_table_kW"], color=fs.INK2, lw=1.0, ls="--", zorder=2)
    cx.axhline(0, color=fs.INK2, lw=0.6)
    cx.set_xticks(n)
    cx.set_xlim(n[0] - 0.5, n[-1] + 0.5)
    cx.set_xlabel("crosswind loop")
    cx.set_ylabel("loop ground power (kW)")
    fs.panel_letter(cx, "c", x=-0.075, y=1.0)

    handles = [
        plt.Line2D([], [], color=fs.C["orange"], marker="o", ms=4.5, mew=0, lw=1.3, label="table-based, field 1"),
        plt.Line2D([], [], color=fs.C["aqua"], marker="s", ms=4.5, mew=0, lw=0, label="table-based, field 2"),
        plt.Line2D([], [], color=fs.C["violet"], marker="^", ms=4.5, mew=0, lw=0, label="table-based, field 3"),
        plt.Line2D([], [], color=fs.INK2, ls="--", marker="D", ms=4, mfc="white", lw=1.0,
                   label="table-based, uniform wind"),
        plt.Line2D([], [], color=fs.C["blue"], marker="s", ms=4.5, mew=0, lw=1.3, label="vortex method, field 1"),
        plt.Line2D([], [], color=fs.C["blue"], ls="--", lw=1.0, label="vortex method, uniform wind"),
    ]
    # two rows, filled column by column: top row the three fields, bottom row the uniform and vortex-method lines
    handles = [handles[0], handles[3], handles[1], handles[4], handles[2], handles[5]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3, frameon=False,
               fontsize=8.5, columnspacing=1.6, handletextpad=0.4)
    fs.save(fig, str(OUT / "fig16_turbulence"))
    (OUT / "fig16_turbulence.receipt.json").write_text(json.dumps(dict(
        sources=["data/b2three/b2-laps-three-realizations.csv", "data/b2three/uniform-Pbar-curve.csv",
                 "data/b2-f3/b2-f3-laps-vs-bp6.csv", "data/cycle/cycle-vortex-anchors.json"],
        panel_b_shortfall_kW=short.round(2).tolist(),
        field_mean_deviation_kW=means.round(2).tolist(), mean_kW=round(float(means.mean()), 2),
        ci95_kW=[round(float(means.mean() - half), 1), round(float(means.mean() + half), 1)],
        panel_c=dict(loops=n.tolist(), vortex_higher=int((p3 > p1).sum()),
                     mean_difference_kW=round(float((p3 - p1).mean()), 2),
                     correlation=round(float(np.corrcoef(p3, p1)[0, 1]), 3))), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
