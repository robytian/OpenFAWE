"""Fig. 13: crosswind loops and per-mode energy of the vortex-method flight (B'-6) against the table-based flight (E4).

(a) mean ground power of each whole CrosswindNormal loop; (b) mean and maximum bridle tension of each loop;
(c) difference of the ground energy of each mode that differs, split into a rate part 0.5 (P_V - P_T)(t_V + t_T) and a
duration part 0.5 (t_V - t_T)(P_V + P_T) (the two add up to E_V - E_T exactly).
Data: data/s8-bp6/s8-loops.json and s8-modes.json (OF-0010 revision 24 addendum 4, repository
results/s8-e4-vs-bp6-7b8b473c). Report only. Writes out/fig11_split.csv with the split of every mode.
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
SHORT = {"HoverAccel": "HoverAccel (8)", "TransIn": "TransIn (9)", "CrosswindNormal": "CrosswindNormal (10)",
         "CrosswindPrepTransOut": "CrosswindPrepTransOut (11)", "HoverTransOut": "HoverTransOut (12)",
         "HoverPrepTransformGsDown": "HoverPrepTransformGsDown (13)", "HoverTransformGsDown": "HoverTransformGsDown (14)"}


def split_rows():
    m = json.loads((ROOT / "data/s8-bp6/s8-modes.json").read_text(encoding="utf-8"))
    T = {r["mode"]: r for r in m["tables"]}
    V = {r["mode"]: r for r in m["vortex"]}
    rows = []
    for k in T:
        a, b = T[k], V[k]
        tT, tV = a["duration_s"], b["duration_s"]
        PT, PV = a["mean_ground_power_W"], b["mean_ground_power_W"]
        rate = 0.5 * (PV - PT) * (tV + tT)
        dur = 0.5 * (tV - tT) * (PV + PT)
        rows.append(dict(mode=k, t_T_s=tT, t_V_s=tV, E_T_MJ=a["ground_energy_J"] / 1e6,
                         E_V_MJ=b["ground_energy_J"] / 1e6, P_T_kW=PT / 1e3, P_V_kW=PV / 1e3,
                         dE_MJ=(b["ground_energy_J"] - a["ground_energy_J"]) / 1e6, rate_MJ=rate / 1e6,
                         duration_MJ=dur / 1e6))
    return rows


def main():
    fs.apply()
    L = json.loads((ROOT / "data/s8-bp6/s8-loops.json").read_text(encoding="utf-8"))
    rows = split_rows()
    with open(OUT / "fig11_split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig = plt.figure(figsize=(fs.DOUBLE, 0.36 * fs.DOUBLE))
    ax1 = fig.add_axes([0.065, 0.22, 0.22, 0.70])
    ax2 = fig.add_axes([0.355, 0.22, 0.21, 0.70])
    ax3 = fig.add_axes([0.80, 0.22, 0.19, 0.70])
    for key, col, lw, lab in (("tables", GREY, 1.4, "table-based flight"), ("vortex", fs.C["blue"], 1.0,
                                                                            "vortex-method flight")):
        lp = L[key]["loops"]
        n = np.arange(1, len(lp) + 1)
        ax1.plot(n, [q["mean_ground_power_W"] / 1e3 for q in lp], "o-", color=col, lw=lw, ms=3.2, mew=0, label=lab)
        ax2.plot(n, [q["tension_N"]["mean"] / 1e3 for q in lp], "o-", color=col, lw=lw, ms=3.2, mew=0)
        ax2.plot(n, [q["tension_N"]["max"] / 1e3 for q in lp], "s--", color=col, lw=lw * 0.8, ms=3.0, mew=0)
    ax1.set_xlabel("loop")
    ax1.set_ylabel(r"$P_g$ per loop (kW)")
    ax1.set_ylim(0, 110)
    ax2.set_xlabel("loop")
    ax2.set_ylabel("tension per loop (kN)")
    ax2.set_ylim(75, 146)
    sel = [r for r in rows if r["mode"] in SHORT]
    y = np.arange(len(sel))[::-1]
    ax3.barh(y + 0.18, [r["rate_MJ"] for r in sel], height=0.34, color=fs.C["blue"], label="rate part")
    ax3.barh(y - 0.18, [r["duration_MJ"] for r in sel], height=0.34, color=fs.C["orange"], label="duration part")
    ax3.axvline(0, color=fs.AXIS, lw=0.6)
    ax3.set_yticks(y)
    ax3.set_yticklabels([SHORT[r["mode"]] for r in sel], fontsize=8)
    ax3.set_xlabel(r"$\Delta E_g$ (MJ)")
    for ax, let, x in ((ax1, "a", -0.30), (ax2, "b", -0.30), (ax3, "c", -1.20)):
        fs.panel_letter(ax, let, x=x, y=1.03)
    h1, l1 = ax1.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    h2 = [plt.Line2D([], [], color=fs.INK2, marker="o", ls="-", lw=1.0, ms=3.2, mew=0, label="mean tension"),
          plt.Line2D([], [], color=fs.INK2, marker="s", ls="--", lw=0.8, ms=3.0, mew=0, label="maximum tension")]
    fig.legend(h1 + h2 + h3, l1 + [h.get_label() for h in h2] + l3, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.09))
    fs.save(fig, str(OUT / "fig11_loops"))


if __name__ == "__main__":
    main()
