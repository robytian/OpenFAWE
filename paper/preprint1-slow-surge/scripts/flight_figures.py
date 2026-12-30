"""Figures 2 to 5: buoy tilt, loop means, one averaged loop, spectra.

    python paper/preprint1-slow-surge/scripts/flight_figures.py [2 3 4 5]
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as S

RUNS = [("r1", "R1 still water", S.C["blue"]), ("r2", "R2 regular waves", S.C["orange"]),
        ("r3", "R3 irregular waves", S.C["aqua"]), ("r4", "R4 fixed base", S.C["violet"]),
        ("r1l", "R1L land crosswind parameters", S.C["red"])]


def flight(run):
    d = json.loads((S.DATA/"flights"/f"c1-{run}-loops.json").read_text())
    d["series"] = S.read_csv_gz(S.DATA/"flights"/f"c1-{run}-every10.csv.gz")
    return d


def fig2():
    """Tilt of the buoy in hover and crosswind: two simulations and the statistics of flight FCW-01."""
    src = [("f3c-still-r3-buoy", "Simulation, still water", S.C["blue"]),
           ("f3c-waves-r3-buoy", "Simulation, Makani sea state", S.C["aqua"]),
           ("fcw01-buoy", "FCW-01 flight log", S.C["orange"])]
    groups = [("hover", "Hover"), ("crosswind", "Crosswind")]
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 2.5))
    for j, (name, label, col) in enumerate(src):
        g = json.loads((S.DATA/"buoy"/f"{name}.json").read_text())["groups"]
        x = np.arange(len(groups)) + (j - 1)*0.27
        axs[0].bar(x, [np.degrees(g[k]["tilt_mean_rad"]) for k, _ in groups], width=0.25, color=col, label=label,
                   yerr=[np.degrees(g[k]["tilt_std_rad"]) for k, _ in groups], capsize=2, error_kw=dict(lw=0.7))
        axs[1].bar(x, [g[k]["pitch_spectrum"]["peak_hz"] for k, _ in groups], width=0.25, color=col, label=label)
    for ax in axs:
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([t for _, t in groups])
    axs[0].set_ylabel("Total tilt (deg)")
    axs[0].set_ylim(bottom=0)
    axs[1].set_ylabel("Pitch spectral peak (Hz)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2)
    S.layout(fig, axs)
    S.save(fig, "fig02")


def fig3(D):
    """Loop means of ground power, anchor tension and loop time. The first loops after the entry are left out."""
    fig, axs = plt.subplots(2, 2, figsize=(S.DOUBLE, 4.2))
    for run, label, col in RUNS:
        laps = D[run]["laps"]
        n = np.array([q["lap"] for q in laps])
        keep = n >= (2 if run == "r1l" else 3)
        kw = dict(color=col, marker="o", ms=2.8, lw=0.9, label=label)
        for ax, key, sc in ((axs[0, 1] if run == "r1l" else axs[0, 0], "mean_ground_power_W", 1e-3),
                            (axs[1, 0], "mean_tension_N", 1e-3), (axs[1, 1], "duration_s", 1.0)):
            ax.plot(n[keep], np.array([q[key] for q in laps])[keep]*sc, **kw)
    for ax, lab in zip(axs.ravel(), ["Mean ground power (kW)", "Mean ground power (kW)", "Mean anchor tension (kN)",
                                     "Loop time (s)"]):
        ax.set_ylabel(lab)
        ax.set_xlabel("Loop")
        ax.set_xlim(0.5, 23.5)
    h = [Line2D([], [], color=c, marker="o", ms=3, lw=0.9, label=l) for _, l, c in RUNS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, columnspacing=1.2)
    S.layout(fig, axs, w_pad=2.0)
    S.save(fig, "fig03")


def phase_average(s, laps, key, bins=40, scale=1.0):
    """Mean and standard deviation over the loops of a channel at equal fractions of the loop."""
    acc = [[] for _ in range(bins)]
    for q in laps:
        sel = (s["k"] >= q["first_k"]) & (s["k"] <= q["last_k"])
        ph = (s["k"][sel] - q["first_k"])/(q["last_k"] - q["first_k"] + 1)
        for j, v in zip(np.minimum((ph*bins).astype(int), bins - 1), s[key][sel]*scale):
            acc[j].append(v)
    return (np.arange(bins) + 0.5)/bins, np.array([np.mean(a) for a in acc]), np.array([np.std(a) for a in acc])


def fig4(D):
    """One crosswind loop, averaged over loops 3 to 20."""
    fig, axs = plt.subplots(2, 2, figsize=(S.DOUBLE, 4.2))
    panels = [("ground_power_W", 1e-3, "Ground power (kW)", True), ("anchor_tension_N", 1e-3, "Anchor tension (kN)", True),
              ("pitch_rad", 180/np.pi, "Platform pitch (deg)", False), ("platform_x_g_m", 1.0, "Platform surge (m)", False)]
    for run, label, col in RUNS[:4]:
        laps = [q for q in D[run]["laps"] if q["lap"] >= 3]
        for ax, (key, sc, _, with_fixed) in zip(axs.ravel(), panels):
            if run == "r4" and not with_fixed:
                continue
            ph, m, sd = phase_average(D[run]["series"], laps, key, scale=sc)
            ax.plot(ph, m, color=col, label=label)
            if run == "r3":
                ax.fill_between(ph, m - sd, m + sd, color=col, alpha=0.18, lw=0)
    for ax, (_, _, lab, _) in zip(axs.ravel(), panels):
        ax.set_ylabel(lab)
        ax.set_xlabel("Loop phase")
        ax.set_xlim(0, 1)
    h = [Line2D([], [], color=c, label=l) for _, l, c in RUNS[:4]]
    h.append(Patch(facecolor=S.C["aqua"], alpha=0.18, label="R3 one standard deviation over loops"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2)
    S.layout(fig, axs, w_pad=2.0)
    S.save(fig, "fig04")


def fig5(D):
    """Spectra of the platform motion and the anchor tension in mode CrosswindNormal."""
    fig, axs = plt.subplots(2, 2, figsize=(S.DOUBLE, 4.2))
    panels = [("platform_x_g_m", 1.0, "Surge PSD (m$^2$/Hz)", False), ("platform_z_g_m", 1.0, "Heave PSD (m$^2$/Hz)", False),
              ("pitch_rad", 180/np.pi, "Pitch PSD (deg$^2$/Hz)", False), ("anchor_tension_N", 1e-3, "Tension PSD (kN$^2$/Hz)", True)]
    top = [0.0]*4
    for run, label, col in RUNS[:4]:
        s, fp = D[run]["series"], D[run]["first_period"]
        cw = (s["k"] >= fp["CrosswindNormal"]) & (s["k"] < fp["CrosswindPrepTransOut"])
        for i, (ax, (key, sc, _, with_fixed)) in enumerate(zip(axs.ravel(), panels)):
            if run == "r4" and not with_fixed:
                continue
            f, p = S.psd(s[key][cw]*sc, 0.1)
            sel = (f > 0) & (f <= 0.5)
            ax.semilogy(f[sel], p[sel], color=col, label=label)
            top[i] = max(top[i], float(p[sel].max()))
    for i, (ax, (_, _, lab, _)) in enumerate(zip(axs.ravel(), panels)):
        ax.set_ylabel(lab)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_xlim(0, 0.5)
        ax.set_ylim(top[i]*1e-5, top[i]*3)
    h = [Line2D([], [], color=c, label=l) for _, l, c in RUNS[:4]]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.2)
    S.layout(fig, axs, w_pad=2.0)
    S.save(fig, "fig05")


if __name__ == "__main__":
    want = sys.argv[1:] or ["2", "3", "4", "5"]
    S.apply()
    D = {r: flight(r) for r, _, _ in RUNS} if set(want) - {"2"} else {}
    for w in want:
        fig2() if w == "2" else {"3": fig3, "4": fig4, "5": fig5}[w](D)
