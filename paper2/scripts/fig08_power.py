"""Fig. 8: electrical power of the eight motors at recorded states of the ten field flights (PW).

(a) mean electrical power of each flight, model against measured bus V*I, hover (HoverAscend and HoverPayOut) and
    CrosswindNormal; dashed line 1:1.
(b) difference of the means (model - measured) of each flight.
Model: recorded rotor speed and the inflow along each rotor axis from the recorded apparent wind (reading (k)),
Makani rotor table to shaft power, motor model of Eq. (8) to motor-terminal power, eight motors summed.
Data: data/pw/pw-per-flight.csv, transcribed from repo branch task/of-0006-accel-20261001 @2883794f,
docs/tasks/OF-0010-platform20261022/results/pw-ae6dc35b/pw.json (OF-0010 revision 26 addendum 2). Report only.
Sign: positive power is generated.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pw"
OUT = ROOT / "out"
PARTS = [("hover", "hover (HoverAscend, HoverPayOut)", "s", fs.PHASE_COLOR["Ascent and pay-out"]),
         ("crosswind", "crosswind (CrosswindNormal)", "o", fs.PHASE_COLOR["Crosswind"])]


def main():
    fs.apply()
    rows = [r for r in csv.DictReader(open(DATA / "pw-per-flight.csv")) if r["variant"] == "k"]
    flights = sorted({r["flight"] for r in rows})
    fig = plt.figure(figsize=(fs.DOUBLE, 0.40 * fs.DOUBLE))
    ax = fig.add_axes([0.08, 0.25, 0.34, 0.70])
    bx = fig.add_axes([0.54, 0.25, 0.44, 0.70])
    lim = (-620, 220)
    ax.plot(lim, lim, color=fs.INK2, lw=0.8, ls="--", zorder=1)
    receipt = {}
    for j, (part, lab, mk, col) in enumerate(PARTS):
        sel = {r["flight"]: r for r in rows if r["part"] == part}
        meas = np.array([float(sel[f]["measured_mean_kW"]) for f in flights])
        mod = np.array([float(sel[f]["model_mean_kW"]) for f in flights])
        diff = mod - meas
        ax.scatter(meas, mod, s=30, marker=mk, color=col, edgecolor="white", lw=0.6, zorder=3, label=lab)
        x = np.arange(len(flights)) + (j - 0.5) * 0.22
        bx.scatter(x, diff, s=30, marker=mk, color=col, edgecolor="white", lw=0.6, zorder=3)
        bx.vlines(x, 0, diff, color=col, lw=1.2, zorder=2)
        receipt[part] = dict(flights=flights, measured_kW=meas.round(1).tolist(), model_kW=mod.round(1).tolist(),
                             difference_kW=diff.round(1).tolist(),
                             median_ratio=float(np.median([float(sel[f]["ratio"]) for f in flights])),
                             median_difference_kW=round(float(np.median(diff)), 2))
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xticks([-600, -400, -200, 0, 200])
    ax.set_yticks([-600, -400, -200, 0, 200])
    ax.set_xlabel("measured mean power (kW)")
    ax.set_ylabel("model mean power (kW)")
    bx.axhline(0, color=fs.INK2, lw=0.6)
    bx.set_xticks(range(len(flights)))
    bx.set_xticklabels([f.replace("CW-", "") for f in flights])
    bx.set_xlabel("field flight CW-")
    bx.set_xlim(-0.6, len(flights) - 0.4)
    bx.set_ylabel("model $-$ measured (kW)")
    fs.panel_letter(ax, "a", x=-0.30, y=1.0)
    fs.panel_letter(bx, "b", x=-0.14, y=1.0)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2,
               frameon=False)
    fs.save(fig, str(OUT / "fig08_power"))
    (OUT / "fig08_power.receipt.json").write_text(json.dumps(dict(
        sources=["data/pw/pw-per-flight.csv"], reading="k", parts=receipt), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
