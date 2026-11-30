"""Power curve of the floating unit (main session 2026-11-25 01:42, OF-0011 rev 7 add 53): table-based whole flights
with land crosswind parameters on the OC3 spar and on a fixed platform, 8-14 m/s, JONSWAP Hs 1.5 m, Tp 6.5 s.
(a) periodic loop power against wind speed, with Part I's land curves (Table I-10, 1.026 kg/m3) dashed.
(b) mean power in CrosswindNormal from the rotor shaft to the ground.
Data: fig/data/power/ec-pc-*.history.json (energy_cycle originals)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

D = Path(__file__).resolve().parents[1] / "data" / "power"
OUT = Path(__file__).resolve().parents[1] / "out"
C = fs.C
U = [8, 9, 10, 11, 12, 13, 14]   # v28: 9, 11 and 13 m/s added (OF-0011 rev 7 add 54)
PART1 = {"Part I, land, tables": ([8, 10, 12, 14], [-93.6, 56.6, 201.0, 259.9]),
         "Part I, land, vortex method": ([8, 10, 12], [-66.6, 87.9, 238.1])}


def load(p):
    rows = []
    for u in U:
        ec = json.load(open(D / f"ec-pc-{p}{u:02d}.history.json"))
        cn = ec["by_mode"]["CrosswindNormal"]
        t = cn["periods"] * 0.01
        loss = -(cn["resistive_J"] + cn["speed_loss_J"] + cn["hysteresis_J"] + cn["controller_J"] + cn["conduction_J"])
        rows.append(dict(pbar=ec["mean"]["P_bar_W"] / 1e3, shaft=cn["table_shaft_J"] / t / 1e3, loss=loss / t / 1e3,
                         tether=cn["tether_loss_J"] / t / 1e3, ground=cn["ground_J"] / t / 1e3))
    return rows


def main():
    fs.apply()
    s, f = load("s"), load("f")
    fig, axs = plt.subplots(1, 2, figsize=(fs.DOUBLE, 70 * fs.MM), gridspec_kw={"wspace": 0.3})
    a = axs[0]
    a.plot(U, [r["pbar"] for r in s], color=C["blue"], marker="o", ms=4, lw=1.1, label="N8–N14, spar")
    a.plot(U, [r["pbar"] for r in f], color=fs.INK, marker="s", ms=4, lw=1.1, ls=(0, (4, 2)), label="N8–N14, fixed platform")
    for (lab, (u, p)), mk in zip(PART1.items(), ("^", "v")):
        a.plot(u, p, color=fs.INK2, marker=mk, ms=4, lw=0.9, ls=(0, (1, 1.4)), label=lab)
    a.axhline(0, color=fs.GRID, lw=0.8, zorder=0)
    a.set_xlabel("Wind speed (m/s)")
    a.set_ylabel(r"Periodic loop power $\bar P$ (kW)")
    a.set_xticks(U)
    a.legend(loc="lower right", fontsize=8.5, frameon=False)
    b = axs[1]
    sty = [("shaft", "Rotor shaft", C["orange"]), ("loss", "Motor and drive losses", C["violet"]),
           ("tether", "Tether loss", C["aqua"]), ("ground", "Ground", C["blue"])]
    for key, lab, col in sty:
        b.plot(U, [r[key] for r in s], color=col, marker="o", ms=4, lw=1.1, label=lab)
        b.plot(U, [r[key] for r in f], color=col, marker="s", ms=3.5, lw=0.9, ls=(0, (4, 2)))
    b.plot([], [], color=fs.INK, marker="o", ms=4, lw=1.1, label="Spar")
    b.plot([], [], color=fs.INK, marker="s", ms=3.5, lw=0.9, ls=(0, (4, 2)), label="Fixed platform")
    b.axhline(0, color=fs.GRID, lw=0.8, zorder=0)
    b.set_xlabel("Wind speed (m/s)")
    b.set_ylabel("Mean power in CrosswindNormal (kW)")
    b.set_xticks(U)
    b.set_ylim(-280, 390)
    b.legend(loc="lower right", fontsize=8, frameon=False, ncol=2, columnspacing=0.6, handlelength=1.8)
    for i, ax in enumerate(axs):
        fs.panel_letter(ax, "ab"[i], x=0.0, y=1.02)
    fs.save(fig, str(OUT / "fig_power_curve"))


if __name__ == "__main__":
    main()
