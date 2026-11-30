"""Energy of the three scenarios of paper 3 (owner 2026-11-24 16:50: Applied Energy needs generation for the floating
unit, the extreme events and the arrays). Writes the tables' numbers to energy_v17.json and three curve figures.

Data (first PC, fig/data):
  c1-whole-flights-20261123/c1-*-every10.csv.gz     vortex-method whole flights C1-R1..R4, R1L, every tenth period
  ../../核对/energy/c1_energy.json (copied here as data/energy/c1_energy.json)  per-mode energy accounts of C1 (child.json)
  recovery/*-every10.csv.gz                          recoveries, E_ground_J is the ground energy of the sampled period
  arrays/main-20261124/t-*.csv.gz                    table-based single unit and array units, every tenth period
Part I numbers (land, 10 m/s, 1.026 kg/m3) are from its Tables 8, 10 and Fig. 9 [Tian2026whole].
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

D = Path(__file__).resolve().parents[1] / "data"
OUT = Path(__file__).resolve().parents[1] / "out"
C = fs.C
DT = 0.1  # every tenth control period

PHASES = [("Perch (1–2)", ["PilotHover", "Perched"]),
          ("Ascent and pay-out (3–7)", ["HoverAscend", "HoverPayOut", "HoverPrepTransformGsUp", "HoverTransformGsUp", "HoverFullLength"]),
          ("Transition in (8–9)", ["HoverAccel", "TransIn"]),
          ("Crosswind (10–11)", ["CrosswindNormal", "CrosswindPrepTransOut"]),
          ("Transition out (12)", ["HoverTransOut"]),
          ("Reel-in and descent (13–16)", ["HoverPrepTransformGsDown", "HoverTransformGsDown", "HoverReelIn", "HoverDescend"])]
C1 = [("node3-c1-r1", "C1-R1"), ("node3-c1-r2", "C1-R2"), ("node3-c1-r3", "C1-R3"), ("node3-c1-r4", "C1-R4"), ("node3-c1-r1l", "C1-R1L")]
PBAR = {"C1-R1": 6.11, "C1-R2": 5.97, "C1-R3": 5.77, "C1-R4": 6.94, "C1-R1L": 140.95}   # kW, Table 11 (main session)
PART1 = {"Part I, vortex method": (-520.3, 87.9, 992.8), "Part I, tables": (-538.6, 56.6, 1014.7)}  # E_oh MJ, Pbar kW, T_oh s


def pfl(eoh, pbar, toh, tcw):
    return (eoh * 1e6 + pbar * 1e3 * tcw) / (toh + tcw) / 1e3


def single_unit(res):
    acc = json.load(open(D / "energy" / "c1_energy.json"))
    tab = {}
    for run, lab in C1:
        bm = acc[run]["by_mode"]
        ph = {p: sum(bm[m]["ground_J"] for m in ms if m in bm) / 1e6 for p, ms in PHASES}
        cn = bm["CrosswindNormal"]
        tcw = cn["periods"] * 0.01
        loss = -(cn["resistive_J"] + cn["speed_loss_J"] + cn["hysteresis_J"] + cn["controller_J"] + cn["conduction_J"])
        whole = acc[run]["whole"]["ground_J"] / 1e6
        dur = acc[run]["duration_s"]
        eoh = whole - PBAR[lab] * tcw / 1e3
        toh = dur - tcw
        tab[lab] = dict(phases=ph, whole=whole, duration=dur, tcw=tcw, eoh=eoh, toh=toh,
                        shaft_kW=cn["table_shaft_J"] / tcw / 1e3, losses_kW=loss / tcw / 1e3,
                        tether_kW=cn["tether_loss_J"] / tcw / 1e3, ground_kW=cn["ground_J"] / tcw / 1e3,
                        motor_loss_whole_MJ=(acc[run]["whole"]["motor_mechanical_J"] - acc[run]["whole"]["motor_electrical_J"]) / 1e6,
                        tether_loss_whole_MJ=acc[run]["whole"]["tether_loss_J"] / 1e6,
                        pfl={h: pfl(eoh, PBAR[lab], toh, h * 3600.0) for h in (1, 3, 8)})
    res["single"] = tab
    fig, axs = plt.subplots(1, 2, figsize=(fs.DOUBLE, 68 * fs.MM), gridspec_kw={"wspace": 0.3})
    sty = {"C1-R1": (fs.INK, "solid"), "C1-R3": (C["blue"], (0, (4, 2))), "C1-R4": (C["aqua"], (0, (1, 1.2))),
           "C1-R1L": (C["orange"], "solid")}
    names = {"C1-R1": "N2, still water", "C1-R3": "N4, JONSWAP", "C1-R4": "N5, fixed platform",
             "C1-R1L": "N6, land crosswind parameters"}
    for lab in sty:
        d = pd.read_csv(D / "c1-whole-flights-20261123" / f"c1-{lab[3:].lower()}-every10.csv.gz")
        e = np.cumsum(d.ground_power_W.values * DT) / 1e6
        col, ls = sty[lab]
        axs[0].plot(d.t_s, e, color=col, ls=ls, lw=1.0, label=names[lab])
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Cumulative ground energy (MJ)")
    axs[0].set_xlim(0, 1450)
    h = np.linspace(0.05, 10.0, 400)
    for lab in sty:
        t = tab[lab]
        col, ls = sty[lab]
        axs[1].plot(h, pfl(t["eoh"], PBAR[lab], t["toh"], h * 3600.0), color=col, ls=ls, lw=1.0)
    for lab, (eoh, pb, toh) in PART1.items():
        axs[1].plot(h, pfl(eoh, pb, toh, h * 3600.0), color=fs.INK2, lw=0.9,
                    ls=(0, (6, 2)) if "vortex" in lab else (0, (2, 2)), label=lab + ", land")
    axs[1].axhline(0, color=fs.GRID, lw=0.8, zorder=0)
    axs[1].set_xlabel("Crosswind duration (h)")
    axs[1].set_ylabel("Whole-flight mean power (kW)")
    axs[1].set_xlim(0, 10)
    axs[1].set_ylim(-250, 150)
    for i, a in enumerate(axs):
        fs.panel_letter(a, "ab"[i], x=0.0, y=1.02)
    h1, l1 = axs[0].get_legend_handles_labels()
    h2, l2 = axs[1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=3, columnspacing=1.2)
    fs.save(fig, str(OUT / "fig_c1_energy"))


REC_A = [("se3-w1", "Normal wind", fs.INK, "solid"), ("a-eog", "EOG", C["blue"], "solid"),
         ("a-edc", "EDC", C["orange"], "solid"), ("a-ewsv", "EWS, vertical", C["aqua"], (0, (4, 2))),
         ("a-ewsh", "EWS, horizontal", C["violet"], (0, (1, 1.4)))]
REC_B = [("b-10-0", "10 m/s, $V_{cg}$ = 0", fs.INK, "solid"), ("b-10-1", "10 m/s, $V_{cg}$ = 1 m/s", C["blue"], "solid"),
         ("b-10-2", "10 m/s, $V_{cg}$ = 2 m/s", C["orange"], "solid"), ("b-8-0", "8 m/s, $V_{cg}$ = 0", fs.INK2, (0, (4, 2))),
         ("b-8-2", "8 m/s, $V_{cg}$ = 2 m/s", C["aqua"], (0, (4, 2))), ("b-8-4", "8 m/s, $V_{cg}$ = 4 m/s", C["violet"], (0, (4, 2))),
         ("b-12-0", "12 m/s, $V_{cg}$ = 0", C["yellow"], (0, (1, 1.4)))]
CW, TO, LAND = {7, 8}, {9}, {16, 14, 10, 11}


def recovery(res):
    tab = {}
    fig, axs = plt.subplots(1, 2, figsize=(fs.DOUBLE, 72 * fs.MM), sharey=True, gridspec_kw={"wspace": 0.08})
    for j, runs in enumerate((REC_A, REC_B)):
        for name, lab, col, ls in runs:
            d = pd.read_csv(D / "recovery" / f"{name}-every10.csv.gz")
            e = d.E_ground_J.values * 10 / 1e6
            k, m = d.k.values, d["mode"].values
            after = k >= 60000
            tab[name] = dict(cw_before=float(e[~after & np.isin(m, list(CW))].sum()),
                             cw_after=float(e[after & np.isin(m, list(CW))].sum()),
                             trans_out=float(e[np.isin(m, list(TO))].sum()),
                             landing=float(e[np.isin(m, list(LAND))].sum()),
                             landing_s=float(np.isin(m, list(LAND)).sum() * DT),
                             recovery=float(e[after].sum()), whole=float(e.sum()))
            t = d.t.values[after] - 600.0
            axs[j].plot(t, np.cumsum(e[after]), color=col, ls=ls, lw=1.0, label=lab)
        axs[j].set_xlabel("Time after the return command (s)")
        axs[j].set_xlim(0, 720)
        fs.panel_letter(axs[j], "ab"[j], x=0.0, y=1.02)
        axs[j].legend(loc="lower left", ncol=1, frameon=False, handlelength=2.0, fontsize=8.5)
        axs[j].set_ylim(-440, 40)
    axs[0].set_ylabel("Ground energy after the return (MJ)")
    res["recovery"] = tab
    fs.save(fig, str(OUT / "fig_recovery_energy"))


ARR_STILL = [("t-s", "A0, single unit"), ("t-l2-u1", "A2, unit 1"), ("t-l2-u2", "A2, unit 2"),
             ("t-l3-u1", "A1, unit 1"), ("t-l3-u2", "A1, unit 2 (middle)"), ("t-l3-u3", "A1, unit 3")]
ARR_WAVES = [("t-sw", "A0, single unit"), ("t-l3w-u1", "A1, unit 1"), ("t-l3w-u2", "A1, unit 2 (middle)"),
             ("t-l3w-u3", "A1, unit 3")]
ARR_VORTEX = [("v-sw", "A0, single unit"), ("v-l2w-u1", "A3, unit 1 (upwind)"), ("v-l2w-u2", "A3, unit 2 (downwind)")]
CWN = ["CrosswindNormal", "CrosswindPrepTransOut"]


def arrays(res):
    tab, series = {}, {}
    for group, runs in (("still", ARR_STILL), ("waves", ARR_WAVES)):
        for name, lab in runs:
            d = pd.read_csv(D / "arrays" / "main-20261124" / f"{name}.csv.gz")
            p = d.ground_power_W.values
            w = d["mode"].isin(CWN).values
            e = p * DT / 1e6
            tab[f"{group}:{name}"] = dict(label=lab, gen=float(e[w & (p > 0)].sum()), cons=float(e[w & (p < 0)].sum()),
                                          net=float(e[w].sum()), whole=float(e.sum()),
                                          offset_mean=float(np.hypot(d.base_x_m, d.base_y_m)[w].mean()))
            series[name] = d
    for name, lab in ARR_VORTEX:
        d = pd.read_csv(D / "arrays" / "main-20261124" / f"{name}.csv.gz")
        p = d.ground_power_W.values
        w = d["mode"].isin(CWN).values
        e = p * DT / 1e6
        tab[f"vortex:{name}"] = dict(label=lab, gen=float(e[w & (p > 0)].sum()), cons=float(e[w & (p < 0)].sum()),
                                     net=float(e[w].sum()), whole=float(e.sum()),
                                     offset_mean=float(np.hypot(d.base_x_m, d.base_y_m)[w].mean()))
        series[name] = d
    for name in series:
        d = series[name]
        w = d["mode"].isin(CWN).values
        for key in tab:
            if key.endswith(":" + name):
                tab[key]["std_kW"] = float(d.ground_power_W.values[w].std() / 1e3)
    for group, runs, n_single in (("still", ARR_STILL, "t-s"), ("waves", ARR_WAVES, "t-sw"), ("vortex", ARR_VORTEX, "v-sw")):
        s = tab[f"{group}:{n_single}"]
        for size, members in ((2, [r for r, _ in runs if "-l2" in r]), (3, [r for r, _ in runs if "-l3" in r])):
            if not members:
                continue
            f = {q: sum(tab[f"{group}:{r}"][q] for r in members) for q in ("gen", "cons", "net", "whole")}
            f.update({f"{q}_N_single": size * s[q] for q in ("gen", "cons", "net", "whole")})
            # farm power: sum over the units at the same period, where every unit is in crosswind
            m = None
            for r in members:
                x = series[r][["k", "ground_power_W", "mode"]].rename(columns={"ground_power_W": r, "mode": "m_" + r})
                m = x if m is None else m.merge(x, on="k")
            w = np.all([m["m_" + r].isin(CWN).values for r in members], axis=0)
            f["std_kW"] = float(m.loc[w, members].sum(axis=1).std() / 1e3)
            f["std_N_single_kW"] = size * s["std_kW"]
            tab[f"{group}:farm{size}"] = f
    # coherence of the units' power in crosswind
    a = series["t-l3-u1"]; b = series["t-l3-u2"]; c = series["t-l3-u3"]
    n = min(len(a), len(b), len(c))
    w = a["mode"].isin(CWN).values[:n] & b["mode"].isin(CWN).values[:n] & c["mode"].isin(CWN).values[:n]
    pa, pb, pc = (x.ground_power_W.values[:n][w] for x in (a, b, c))
    farm = pa + pb + pc
    res["farm_power"] = dict(corr_12=float(np.corrcoef(pa, pb)[0, 1]), corr_13=float(np.corrcoef(pa, pc)[0, 1]),
                             farm_mean_kW=float(farm.mean() / 1e3), farm_std_kW=float(farm.std() / 1e3),
                             farm_max_kW=float(farm.max() / 1e3), farm_min_kW=float(farm.min() / 1e3),
                             unit_std_kW=[float(x.std() / 1e3) for x in (pa, pb, pc)])
    res["arrays"] = tab
    fig, axs = plt.subplots(1, 2, figsize=(fs.DOUBLE, 68 * fs.MM), gridspec_kw={"wspace": 0.3})
    sty = {"t-s": (fs.INK, "solid", 1.1), "t-l3-u1": (C["blue"], "solid", 0.9), "t-l3-u2": (C["orange"], "solid", 0.9),
           "t-l3-u3": (C["aqua"], (0, (4, 2)), 0.9)}
    lab = dict(ARR_STILL)
    for name, (col, ls, lw) in sty.items():
        d = series[name]
        win = (d.t_s >= 560) & (d.t_s <= 640)
        axs[0].plot(d.t_s[win], d.ground_power_W[win] / 1e3, color=col, ls=ls, lw=lw, label=lab[name])
        w = d["mode"].isin(CWN).values
        t0 = d.t_s.values[w][0]
        axs[1].plot(d.t_s.values[w] - t0, np.cumsum(d.ground_power_W.values[w] * DT) / 1e6, color=col, ls=ls, lw=lw)
    axs[0].set_xlabel("Time (s)"); axs[0].set_ylabel("Ground power (kW)"); axs[0].set_xlim(560, 640)
    axs[1].set_xlabel("Time from the crosswind entry (s)"); axs[1].set_ylabel("Crosswind ground energy (MJ)")
    axs[1].set_xlim(0, 470)
    for i, a_ in enumerate(axs):
        fs.panel_letter(a_, "ab"[i], x=0.0, y=1.02)
    h1, l1 = axs[0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=4, columnspacing=1.2)
    fs.save(fig, str(OUT / "fig_array_energy"))


if __name__ == "__main__":
    fs.apply()
    res = {}
    single_unit(res)
    recovery(res)
    arrays(res)
    (D / "energy" / "energy_v17.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False)[:200])
