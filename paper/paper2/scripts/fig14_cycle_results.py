"""Fig. 14: results of the cycle-energy model: table-based flights 6-14 m/s (line) and the vortex-method whole flights
at 8, 10 and 12 m/s (data/cycle/cycle-vortex-flights.json, stars); line labels in the legend, no text inside the axes.

(a) mean ground power of the periodic crosswind loops P against the wind speed; (b) overhead E_oh; (c) break-even
crosswind duration T* = -E_oh/P; (d) whole-flight mean power P_fl = (E_oh + P T)/(T + T_oh), Eq. (2.14) for crosswind durations
T = 1, 3 and 8 h, with P (T -> infinity).
Uniform wind and rho = 1.026 kg/m3 (filled); shear exponents 1/7 and 0.2 (wind at 21 m) and rho = 1.225 kg/m3 (hollow),
all from data/cycle/cycle-results.json (OF-0010 revision 25 addendum 2, repository results/cycle-results-1a6ed5e5,
receipts node1-ec-*). Vortex-method flight at 10 m/s (star): data/cycle/cycle-vortex-10ms.json (revision 25
addendum 6). Report only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"


def main():
    fs.apply()
    d = json.loads((ROOT / "data/cycle/cycle-results.json").read_text(encoding="utf-8"))
    vf = json.loads((ROOT / "data/cycle/cycle-vortex-flights.json").read_text(encoding="utf-8"))["rows"]
    aV = [r["U_m_s"] for r in vf]
    aP = [r["P_bar_kW"] for r in vf]
    aE = [r["E_oh_MJ"] for r in vf]
    aT = [(np.nan if r["T_star_h"] is None else r["T_star_h"]) for r in vf]
    rows = d["item1"]["rows"]
    V = np.array([r["V_m_s"] for r in rows])
    P = np.array([r["P_bar_W"] for r in rows]) / 1e3
    E = np.array([r["E_oh_J"] for r in rows]) / 1e6
    Ts = np.array([np.nan if r["T_star_s"] in (None, "") else r["T_star_s"] / 3600 for r in rows])
    cases = d["item1_cases"]
    groups = [(r"$\alpha_s$ = 1/7", ["s7-w06", "s7-w08", "s7-w10"], fs.C["orange"], "^"),
              (r"$\alpha_s$ = 0.2", ["s20-w06", "s20-w08", "s20-w10"], fs.C["magenta"], "v"),
              (r"$\rho$ = 1.225 kg/m$^3$", ["rho1225"], fs.C["aqua"], "D")]
    Vcase = {"s7-w06": 6, "s7-w08": 8, "s7-w10": 10, "s20-w06": 6, "s20-w08": 8, "s20-w10": 10, "rho1225": 10}
    fig, axs = plt.subplots(2, 2, figsize=(fs.DOUBLE, 0.62 * fs.DOUBLE), gridspec_kw=dict(hspace=0.42, wspace=0.30))
    kw = dict(color=fs.C["blue"], lw=1.4, marker="o", ms=4.5, mew=0)
    star = dict(marker="*", ms=11, color=fs.C["red"], ls="none", mec="white", mew=0.5)

    def hollow(ax, key):
        for name, ks, col, m in groups:
            xs, ys = [], []
            for k in ks:
                c = cases[k]
                y = dict(P=c["P_bar_W"] / 1e3, E=c["E_oh_J"] / 1e6,
                         T=(c["T_star_s"] / 3600 if c["T_star_s"] not in (None, "") else np.nan))[key]
                xs.append(Vcase[k])
                ys.append(y)
            ax.plot(xs, ys, m, ls="none", mfc="none", mec=col, mew=1.3, ms=5.5, label=name)

    ax = axs[0, 0]
    ax.axhline(0, color=fs.AXIS, lw=0.6)
    ax.plot(V, P, label="table-based flights", **kw)
    ax.plot(aV, aP, label="vortex-method flights", **star)
    ax.set_ylabel(r"$\bar P$ (kW)")
    ax = axs[0, 1]
    ax.plot(V, E, **kw)
    ax.plot(aV, aE, **star)
    ax.set_ylabel(r"$E_\mathrm{oh}$ (MJ)")
    ax.set_ylim(-600, -400)
    ax = axs[1, 0]
    ok = ~np.isnan(Ts)
    ax.plot(V[ok], Ts[ok], **kw)
    ax.plot(aV, aT, **star)
    ax.set_ylabel(r"$T^*$ (h)")
    ax.set_ylim(0, 3.0)
    ax = axs[1, 1]
    ax.axhline(0, color=fs.AXIS, lw=0.6)
    ls = {"1h": (0, (1.2, 1.6)), "3h": (0, (4, 2)), "8h": "-"}
    hd = []
    for T in ("1h", "3h", "8h"):
        y = np.array([r[f"P_cycle_{T}_W"] for r in rows]) / 1e3
        hd += ax.plot(V, y, color=fs.C["blue"], lw=1.2, ls=ls[T], label=f"crosswind {T.replace('h', ' h')}")
        ax.plot(aV, [r["P_cycle_kW"][T] for r in vf], **star)
    hd += ax.plot(V, P, color=fs.MUTED, lw=0.8, label=r"$\bar P$ (crosswind only)")
    ax.set_xlim(5.6, 14.4)
    ax.set_ylabel(r"$\bar P_\mathrm{fl}$ (kW)")
    for ax, let in zip(axs.flat, "abcd"):
        ax.set_xlabel(r"wind speed $U$ (m/s)")
        fs.panel_letter(ax, let, x=-0.22, y=1.02)
    h, l = axs[0, 0].get_legend_handles_labels()
    h, l = h + hd, l + [x.get_label() for x in hd]
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.10), fontsize=8.5)
    fig.subplots_adjust(left=0.075, right=0.99)  # fill the 190 mm width
    fs.save(fig, str(OUT / "fig14_cycle_results"))


if __name__ == "__main__":
    main()
