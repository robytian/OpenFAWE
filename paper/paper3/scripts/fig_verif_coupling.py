"""Verification figures for sections 3.1, 3.3 and 3.4 of paper 3 (Part II).

Usage:  python fig_verif_coupling.py [aero] [drivers] [balance] [account]

Data: fig/data/verif/main-20261124/verif-bef (B, E, F) and verif-c (C), OF-0011 rev 7 add 52.
  aero     E  three aerodynamic models on one offshore crosswind window (shadow window, same trajectory)
  drivers  C  platform motion of C1-R3 replayed through the OpenFAST v5 HydroDyn and MoorDyn drivers
  balance  B  energy balance of the platform over the whole flights C1-R1 to C1-R3
  account  F  energy account of the whole flight C1-R3
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

D = Path(__file__).resolve().parents[1] / "data" / "verif" / "main-20261124"
OUT = Path(__file__).resolve().parents[1] / "out"
C = fs.C
BAND = fs.GRID


def legend_top(fig, ax, ncol, y=1.0, handles=None, labels=None):
    h, l = ax.get_legend_handles_labels()
    fig.legend(handles or h, labels or l, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol,
               columnspacing=1.3)


def crosswind_span(d):
    j = d["mode"].isin(["CrosswindNormal", "CrosswindPrepTransOut"]).to_numpy()
    t = d.t_s.to_numpy()
    return t[j].min(), t[j].max()


def aero():
    d = pd.read_csv(D / "verif-bef" / "e-c1-r6-2.csv.gz")
    t = d.t_s
    models = [("table", "Tables", fs.INK, "-", 1.0), ("free", "Free wake", C["blue"], "-", 1.0),
              ("quasi", "Quasi-steady wake", C["orange"], (0, (4, 2)), 1.0)]
    rows = [("x_N", "Force $F_x$ (kN)", 1e-3), ("y_N", "Force $F_y$ (kN)", 1e-3), ("z_N", "Force $F_z$ (kN)", 1e-3)]
    fig, axs = plt.subplots(2, 2, figsize=(fs.DOUBLE, 105 * fs.MM), sharex=True,
                            gridspec_kw={"hspace": 0.25, "wspace": 0.28})
    order = [axs[0, 0], axs[0, 1], axs[1, 0]]
    for ax, (q, lab, sc) in zip(order, rows):
        for key, name, col, ls, lw in models:
            ax.plot(t, d[f"{key}_{q}"] * sc, color=col, ls=ls, lw=lw, label=name)
        ax.set_ylabel(lab)
    ax = axs[1, 1]
    for key, name, col, ls, lw in models[1:]:
        ax.plot(t, d[f"{key}_moment_x_Nm"] * 1e-3, color=col, ls=ls, lw=lw, label=name)
    ax.set_ylabel("Roll moment $M_x$ (kN m)")
    for i, ax in enumerate(axs.flat):
        fs.panel_letter(ax, "abcd"[i], x=-0.2, y=1.02)
        ax.set_xlim(t.min(), t.max())
    axs[1, 0].set_xlabel("Time (s)")
    axs[1, 1].set_xlabel("Time (s)")
    fig.align_ylabels(axs[:, 0]); fig.align_ylabels(axs[:, 1])
    legend_top(fig, axs[0, 0], 3, y=0.92)
    fs.save(fig, str(OUT / "fig_verif_aero"))


# The MoorDyn driver filters the prescribed motion forward and then backward (MoorDyn_Driver.f90),
# so its last ~0.3 s before the end of the motion series (820 s) does not follow the input.
# The comparison therefore ends at T_END (v29, owner 11-26 17:24).
T_END = 819.0


def drivers():
    h = pd.read_csv(D / "verif-c" / "c-series.csv.gz")
    m = pd.read_csv(D / "verif-c" / "c-mooring-series.csv.gz")
    h = h[h.t_s < T_END]
    m = m[m.t_s < T_END]
    rows = [(h, "HydroFxi", 1e-3, "Hydrodynamic\n$F_x$ (kN)", 1e-3, "Difference\n(kN)"),
            (h, "HydroMyi", 1e-6, "Hydrodynamic\n$M_y$ (MN m)", 1e-3, "Difference\n(kN m)"),
            (m, "Fx", 1e-3, "Mooring\n$F_x$ (kN)", 1e-3, "Difference\n(kN)"),
            (m, "Fz", 1e-3, "Mooring\n$F_z$ (kN)", 1e-3, "Difference\n(kN)")]
    fig, axs = plt.subplots(len(rows), 2, figsize=(fs.DOUBLE, 150 * fs.MM),
                            gridspec_kw={"width_ratios": [1.3, 1], "hspace": 0.32, "wspace": 0.3})
    for i, (d, q, sc, lab, dsc, dlab) in enumerate(rows):
        w = (d.t_s >= 600) & (d.t_s <= 660)
        a, b = axs[i, 0], axs[i, 1]
        a.plot(d.t_s[w], d[f"{q}_flight"][w] * sc, color=fs.INK, lw=1.4, label="Coupled flight, OpenFAWE")
        a.plot(d.t_s[w], d[f"{q}_driver"][w] * sc, color=C["orange"], lw=0.9, ls=(0, (4, 2)),
               label="OpenFAST HydroDyn and MoorDyn drivers")
        a.set_ylabel(lab); a.set_xlim(600, 660)
        b.plot(d.t_s, (d[f"{q}_flight"] - d[f"{q}_driver"]) * dsc, color=C["blue"], lw=0.5)
        b.axhline(0, color=fs.MUTED, lw=0.6)
        b.set_ylabel(dlab); b.set_xlim(d.t_s.min(), d.t_s.max())
        fs.panel_letter(a, "abcdefgh"[2 * i], x=-0.2, y=1.02)
        fs.panel_letter(b, "abcdefgh"[2 * i + 1], x=-0.24, y=1.02)
        if i < len(rows) - 1:
            a.set_xticklabels([]); b.set_xticklabels([])
    axs[-1, 0].set_xlabel("Time (s)"); axs[-1, 1].set_xlabel("Time (s)")
    fig.align_ylabels(axs[:, 0]); fig.align_ylabels(axs[:, 1])
    legend_top(fig, axs[0, 0], 2, y=0.9)
    fs.save(fig, str(OUT / "fig_verif_drivers"))


def balance():
    runs = [("r1", "N2, still water", fs.INK), ("r3", "N4, JONSWAP", C["blue"])]
    d3 = pd.read_csv(D / "verif-bef" / "b-c1-r3.csv.gz")
    fig, axs = plt.subplots(2, 1, figsize=(fs.DOUBLE, 120 * fs.MM), sharex=True,
                            gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.18})
    a, b = axs
    terms = [("work_tether_J", "Tether", fs.INK), ("work_hydro_J", "Hydrodynamic", C["blue"]),
             ("work_mooring_J", "Mooring", C["aqua"]), ("work_gravity_J", "Gravity", C["orange"]),
             ("work_added_mass_J", "Added mass", C["violet"]), ("kinetic_change_J", "Kinetic energy change", C["red"])]
    t0, t1 = crosswind_span(d3)
    for ax in axs:
        ax.axvspan(t0, t1, color=BAND, lw=0, zorder=0)
    for q, lab, col in terms:
        a.plot(d3.t_s, d3[q] * 1e-6, color=col, lw=1.0, label=lab)
    a.set_ylabel("Cumulative work (MJ)")
    legend_top(fig, a, 3, y=0.9)
    for r, lab, col in runs:
        d = pd.read_csv(D / "verif-bef" / f"b-c1-{r}.csv.gz")
        b.plot(d.t_s, d.residual_J * 1e-3, color=col, lw=1.1, label=lab)
    b.axhline(0, color=fs.MUTED, lw=0.6)
    b.set_ylabel("Residual (kJ)"); b.set_xlabel("Time (s)"); b.set_xlim(0, d3.t_s.max())
    b.legend(loc="lower left", fontsize=9)
    fs.panel_letter(a, "a", x=-0.085, y=1.02); fs.panel_letter(b, "b", x=-0.085, y=1.02)
    fig.align_ylabels(axs)
    fs.save(fig, str(OUT / "fig_verif_balance"))


def account():
    d = pd.read_csv(D / "verif-bef" / "f-c1-r3.csv.gz")
    d = d[d.k_end < d.k_end.max()]
    t0, t1 = crosswind_span(d)
    fig, axs = plt.subplots(2, 1, figsize=(fs.DOUBLE, 110 * fs.MM), sharex=True,
                            gridspec_kw={"height_ratios": [1.5, 1], "hspace": 0.2})
    a, b = axs
    terms = [("cum_aero_J", "Rotor aerodynamic", C["blue"], "-"), ("cum_mechanical_J", "Rotor shaft", C["aqua"], (0, (4, 2))),
             ("cum_electrical_J", "Motor electrical", C["orange"], "-"), ("cum_losses_J", "Motor losses", C["violet"], "-"),
             ("cum_tether_loss_J", "Tether loss", C["red"], "-"), ("cum_ground_J", "Ground", fs.INK, "-")]
    for ax in axs:
        ax.axvspan(t0, t1, color=BAND, lw=0, zorder=0)
    for q, lab, col, ls in terms:
        a.plot(d.t_s, d[q] * 1e-6, color=col, ls=ls, lw=1.1, label=lab)
    a.set_ylabel("Cumulative energy (MJ)")
    a.legend(loc="lower left", ncol=3, fontsize=9)
    r = d.e3_ratio_max.replace(0, np.nan)
    b.semilogy(d.t_s, r, color=C["blue"], lw=0.5, label="Residual over bound scale")
    b.axhline(1e-9, color=fs.INK2, lw=0.8, ls=(0, (3, 2)))
    b.set_ylim(1e-18, 1e-7)
    b.set_ylabel("Relative residual"); b.set_xlabel("Time (s)"); b.set_xlim(0, d.t_s.max())
    fs.panel_letter(a, "a", x=-0.085, y=1.02); fs.panel_letter(b, "b", x=-0.085, y=1.02)
    fig.align_ylabels(axs)
    fs.save(fig, str(OUT / "fig_verif_account"))


if __name__ == "__main__":
    fs.apply()
    for name in sys.argv[1:] or ["aero", "drivers", "balance", "account"]:
        globals()[name]()
        print(name, "ok")
