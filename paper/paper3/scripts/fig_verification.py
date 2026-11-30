"""Verification figures of paper 3, chapter 3 (owner's comment 32, 2026-11-23: comparisons in every section).

Inputs are the simulation session's receipts copied to fig/data:
  verif/a1.json      OF-0012 A0/A1, Chrono beams against analytic solutions
  verif/b5k.json     OF-0012 addendum 21, static aeroelasticity, modal second-order against nonlinear FE
  verif/m3-quasi.json OF-0011 rev 5 M-3, horizontal restoring force against the elastic catenary
  f4a.json           OF-0011 rev 7 add 22, farm mooring replayed against the reference farm run
  f4b-rerun3-judge3.json  OF-0011 rev 6 add 87, two coupled semi-submersibles with a shared line
  h7-1.json          OF-0011, coupling time steps over a table-based whole flight
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

D = Path(__file__).resolve().parents[1] / "data"
OUT = Path(__file__).resolve().parents[1] / "out"
C = fs.C


def structure():
    a1 = json.load(open(D / "verif" / "a1.json"))["cases"]
    b5k = json.load(open(D / "verif" / "b5k.json"))["checks"]["B5-K2"]["states"]
    fig, ax = plt.subplots(2, 2, figsize=(fs.DOUBLE, 120 * fs.MM), gridspec_kw={"hspace": 0.42, "wspace": 0.3})
    # (a) cantilever bent by a tip moment, analytic arcs and computed tips
    L = 10.0
    a = ax[0, 0]
    s = np.linspace(0, L, 200)
    for i, row in enumerate(a1["euler"]["b"]["rows"]):
        th = row["theta"]
        a.plot(L / th * np.sin(th * s / L), L / th * (1 - np.cos(th * s / L)), color=fs.INK2, lw=0.9,
               label="Analytic arc" if i == 0 else None)
        a.plot(*row["tip"], "o", ms=7, mfc="none", mec=C["blue"], mew=1.3, label="Euler element" if i == 0 else None)
    for i, row in enumerate(a1["fpm"]["b"]["rows"]):
        a.plot(*row["tip"], "x", ms=6, color=C["orange"], mew=1.3, label="6 × 6 section element" if i == 0 else None)
    a.plot([0, L], [0, 0], color=fs.MUTED, lw=0.8, ls=(0, (3, 2)))
    a.set_aspect("equal")
    a.set_xlabel("$x$ (m)")
    a.set_ylabel("$y$ (m)")
    a.set_xlim(-3.0, 17.5)
    a.legend(loc="lower right", handlelength=1.4, fontsize=9, borderaxespad=0.1)
    fs.panel_letter(a, "a", x=0.0, y=1.03)
    # (b) worst frequency difference against the number of elements
    b = ax[0, 1]
    ne = sorted(int(k) for k in a1["euler"]["c"])
    b.plot(ne, [100 * a1["euler"]["c"][str(n)]["worst"] for n in ne], "o-", color=C["blue"], label="Euler element")
    b.plot(ne, [100 * a1["fpm"]["c"][str(n)]["worst"] for n in ne], "s-", color=C["orange"], label="6 × 6 section element")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xticks(ne)
    b.set_xticklabels([str(n) for n in ne])
    b.minorticks_off()
    b.set_yticks([0.1, 0.3, 1, 3])
    b.set_yticklabels(["0.1", "0.3", "1", "3"])
    b.set_xlabel("Elements")
    b.set_ylabel("Frequency difference (%)")
    b.legend(loc="upper right")
    fs.panel_letter(b, "b", x=0.0, y=1.03)
    # (c, d) static aeroelasticity against nonlinear finite elements
    alphas = [2, 4, 6]
    series = [("nonlinear_finite_elements", "Nonlinear finite elements", fs.INK, "o", "solid"),
              ("second_order", "Modal, second-order geometry", C["blue"], "s", (0, (4, 2))),
              ("linear", "Modal, linear mapping", C["orange"], "^", "solid")]
    for k, (key, ylab, scale) in enumerate([("lift_change", "Lift change (%)", 100.0), ("tip_m", "Tip deflection (m)", 1.0)]):
        p = ax[1, k]
        for m, name, col, mk, ls in series:
            p.plot(alphas, [scale * b5k[f"alpha_{x}"][m][key] for x in alphas], marker=mk, color=col, ls=ls,
                   mfc="none" if m == "second_order" else col, label=name)
        p.set_xticks(alphas)
        p.set_xlabel("Angle of attack (°)")
        p.set_ylabel(ylab)
        fs.panel_letter(p, "cd"[k], x=0.0, y=1.03)
    ax[1, 0].legend(loc="lower center", bbox_to_anchor=(1.1, -0.62), ncol=3)
    fs.save(fig, str(OUT / "fig_verif_structure"))


def mooring():
    m3 = json.load(open(D / "verif" / "m3-quasi.json"))["rows"]
    f4a = json.load(open(D / "f4a.json"))["channels"]
    f4b = json.load(open(D / "f4b-rerun3-judge3.json"))
    fig = plt.figure(figsize=(fs.DOUBLE, 125 * fs.MM))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.28)
    # (a) restoring force
    a = fig.add_subplot(gs[0, 0])
    for d, col, mk in [(0, C["blue"], "o"), (60, C["orange"], "s"), (180, C["aqua"], "^")]:
        rows = sorted(((int(k.split("/")[1]), v) for k, v in m3.items() if k.startswith(f"{d}/") and k != f"{d}/0"))
        x = [0] + [r[0] for r in rows]
        a.plot(x, [0] + [r[1]["restoring_catenary"] / 1e3 for r in rows], color=col, lw=1.0)
        a.plot(x[1:], [r[1]["restoring"] / 1e3 for r in rows], mk, color=col, mfc="none", mew=1.2)
        a.plot([], [], color=col, marker=mk, mfc="none", mew=1.2, label=f"{d}°")
    a.set_xlabel("Horizontal offset (m)")
    a.set_ylabel("Restoring force (kN)")
    a.plot([], [], color=fs.INK2, lw=1.0, label="Catenary")
    a.plot([], [], "o", color=fs.INK2, mfc="none", mew=1.2, label="OpenFAWE")
    a.legend(loc="upper left", fontsize=9, handlelength=1.6)
    fs.panel_letter(a, "a", x=0.0, y=1.03)
    # (b) farm mooring replay
    b = fig.add_subplot(gs[0, 1])
    names = [f"A{i}" for i in range(1, 5)] + [f"F{i}" for i in range(1, 8)]
    keys = [f"ANCHTEN{i}" for i in range(1, 5)] + [f"FAIRTEN{i}" for i in range(1, 8)]
    vals = [100 * f4a[k]["max_relative_to_mean"] for k in keys]
    b.bar(range(len(keys)), vals, color=[C["blue"]] * 4 + [C["orange"]] * 7, width=0.7)
    b.set_xticks(range(len(keys)))
    b.set_xticklabels(names)
    b.set_xlabel("Anchor (A) and fairlead (F) tension")
    b.set_ylabel("Greatest difference (% of mean)")
    fs.panel_letter(b, "b", x=0.0, y=1.03)
    # (c) two coupled platforms with a shared line
    c = fig.add_subplot(gs[1, :])
    groups = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw", "Tension"]
    variants = [("still", "Still water", C["blue"]), ("waves-wf1", "Waves, same phase", C["orange"]),
                ("waves-wf2", "Waves, phase by station", C["aqua"])]
    w = 0.26
    for j, (v, name, col) in enumerate(variants):
        mot = f4b["variants"][v]["motions"]
        ys = [100 * max(mot[f"T{u}_Ptfm{g}"]["rel"] for u in (1, 2)) for g in groups[:-1]]
        ys.append(100 * max(t.get("rel", 0.0) for t in f4b["variants"][v]["tensions"].values()))
        c.bar(np.arange(len(groups)) + (j - 1) * w, ys, width=w, color=col, label=name)
    c.axhline(100 * f4b["bounds"]["motion"], color=fs.INK, lw=0.9, ls=(0, (4, 2)), label="Bound")
    c.set_xticks(range(len(groups)))
    c.set_xticklabels(groups)
    c.set_ylabel("Greatest difference (%)")
    c.legend(loc="upper left", ncol=4)
    c.set_ylim(0, 2.6)
    fs.panel_letter(c, "c", x=0.0, y=1.03)
    fs.save(fig, str(OUT / "fig_verif_mooring_bars"))


def steps():
    h7 = json.load(open(D / "h7-1.json"))
    phase_of = {m: p for p, ms in fs.PHASES for m in ms}
    phases = [p for p, _ in fs.PHASES]
    qty = [("Ground energy", ["ground_energy_J"], C["blue"]), ("Mean tension", ["tension_mean_N"], C["orange"]),
           ("Maximum tension", ["tension_max_N"], C["aqua"]),
           ("Platform motion std.", ["surge_std_m", "heave_std_m", "pitch_std_rad"], C["violet"])]
    fig, axs = plt.subplots(1, 2, figsize=(fs.DOUBLE, 72 * fs.MM), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, key, letter in [(axs[0], "step", "a"), (axs[1], "couple", "b")]:
        modes = h7[key]["modes"]
        w = 0.2
        for j, (name, ks, col) in enumerate(qty):
            ys = []
            for p in phases:
                r = 0.0
                for m, mm in modes.items():
                    if phase_of.get(m) != p:
                        continue
                    for k in ks:
                        a, b = mm["a"][k], mm["b"][k]
                        if a:
                            r = max(r, abs(b - a) / abs(a))
                ys.append(max(r, 1e-12))
            ax.bar(np.arange(len(phases)) + (j - 1.5) * w, ys, width=w, color=col, label=name)
        ax.axhline(1e-2, color=fs.INK, lw=0.9, ls=(0, (4, 2)), label="Smallest bound")
        ax.set_yscale("log")
        ax.set_ylim(1e-10, 1e-1)
        ax.set_xticks(range(len(phases)))
        ax.set_xticklabels(["Perch", "Ascent", "Trans.\nin", "Cross-\nwind", "Trans.\nout", "Descent"])
        fs.panel_letter(ax, letter, x=0.0, y=1.03)
    axs[0].set_ylabel("Greatest relative difference")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=5, columnspacing=1.2)
    fs.save(fig, str(OUT / "fig_verif_steps_bars"))


if __name__ == "__main__":
    fs.apply()
    structure()
    mooring()
    steps()
