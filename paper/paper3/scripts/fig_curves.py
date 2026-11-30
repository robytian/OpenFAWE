"""Curve figures of paper 3 added on 2026-11-24 (owner: arrays and recovery need curves, fewer bar charts).

Data (all on the first PC under fig/data):
  verif/main-20261124/o2i-3ef0bb35/oe1-j1/j2-series.csv.gz   OE-1, irregular waves, ours against OpenFAST
  verif/main-20261124/f4a-r-prime.csv.gz, f4b-*-*.csv.gz      farm mooring replay, coupled shared line
  verif/main-20261124/h7-{e,e2,c}-cd.csv.gz                   coupling time steps
  verif/main-20261124/oe2/oe2-series.csv.gz                   OE-2, platform with and without the kite
  recovery/*-every10.csv.gz                                   extracted by this session from runs-node3
  arrays/main-20261124/*.csv.gz, farm-node3-*.jsonl.gz, wake-l2/  main session, 2026-11-24
"""
import gzip
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

D = Path(__file__).resolve().parents[1] / "data"
OUT = Path(__file__).resolve().parents[1] / "out"
C = fs.C
MODE_NAMES = {0: 'PilotHover', 1: 'Perched', 2: 'HoverAscend', 3: 'HoverPayOut', 15: 'HoverPrepTransformGsUp',
              13: 'HoverTransformGsUp', 4: 'HoverFullLength', 5: 'HoverAccel', 6: 'TransIn', 7: 'CrosswindNormal',
              8: 'CrosswindPrepTransOut', 9: 'HoverTransOut', 16: 'HoverPrepTransformGsDown',
              14: 'HoverTransformGsDown', 10: 'HoverReelIn', 11: 'HoverDescend'}
PHASE_OF = {m: p for p, ms in fs.PHASES for m in ms}
PHASE_LABELS = ["Perch", "Ascent", "Trans.\nin", "Cross-\nwind", "Trans.\nout", "Descent"]
CW_BAND = fs.GRID


def band(ax, t0, t1, colour=CW_BAND):
    ax.axvspan(t0, t1, color=colour, lw=0, zorder=0)


def main_csv(name):
    d = pd.read_csv(D / "arrays" / "main-20261124" / f"{name}.csv.gz")
    d["offset"] = np.hypot(d.base_x_m, d.base_y_m)
    d["moor_h"] = np.hypot(d.mooring_fx_N, d.mooring_fy_N) / 1e3
    d["pitch_deg"] = -np.degrees(d.pitch_rad)  # OpenFAST PtfmPitch, the records use the g frame (z down)
    d["phase"] = d["mode"].map(PHASE_OF)
    return d


def rec_csv(name):
    d = pd.read_csv(D / "recovery" / f"{name}-every10.csv.gz")
    d["offset"] = np.hypot(d.x, d.y)
    d["moor_h"] = np.hypot(d.Fmx, d.Fmy) / 1e3
    d["pitch_deg"] = -np.degrees(d.pitch)  # OpenFAST PtfmPitch
    d["mode_name"] = d["mode"].map(MODE_NAMES)
    return d


def cw_span(d, col="mode", names=("CrosswindNormal",)):
    t = d.loc[d[col].isin(names), d.columns[1]]
    return float(t.min()), float(t.max())


def legend_top(fig, ax, ncol, y=1.0, **kw):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, columnspacing=1.3, **kw)


# ----------------------------------------------------------------- chapter 3
def oe1():
    d = pd.read_csv(D / "verif" / "main-20261124" / "o2i-3ef0bb35" / "oe1-j2-series.csv.gz")
    rows = [("PtfmSurge", "Surge (m)", 1.0, "PSD (m²/Hz)"), ("PtfmHeave", "Heave (m)", 1.0, "PSD (m²/Hz)"),
            ("PtfmPitch", "Pitch (°)", 180 / np.pi, "PSD (°²/Hz)"),
            ("fair1_N", "Fairlead 1 tension (kN)", 1e-3, "PSD (kN²/Hz)")]
    series = [("openfast", "OpenFAST", fs.INK, "solid", 1.4), ("ours_moordyn_f", "OpenFAWE, MoorDyn-F", C["blue"], (0, (4, 2)), 1.0),
              ("ours_moordyn_c", "OpenFAWE, MoorDyn-C", C["orange"], (0, (1, 1.4)), 1.2)]
    fig, axs = plt.subplots(4, 2, figsize=(fs.DOUBLE, 150 * fs.MM), gridspec_kw={"width_ratios": [1.7, 1], "hspace": 0.35, "wspace": 0.25})
    w = (d.t_s >= 700) & (d.t_s <= 800)
    j = (d.t_s >= 200)
    for i, (q, lab, sc, plab) in enumerate(rows):
        for key, name, col, ls, lw in series:
            c = f"{q}_{key}" if not q.startswith("fair") else f"{q}_{key}"
            axs[i, 0].plot(d.t_s[w], d[c][w] * sc, color=col, ls=ls, lw=lw, label=name)
            x = (d[c][j] * sc).to_numpy(); f, p = welch(x - x.mean(), fs=10.0, nperseg=4096)
            axs[i, 1].semilogy(f, p, color=col, ls=ls, lw=lw)
            top = p[f <= 0.3].max()
            axs[i, 1].set_ylim(top * 1e-5, top * 5)
        axs[i, 0].set_ylabel(lab)
        axs[i, 1].set_xlim(0, 0.3)
        axs[i, 1].set_ylabel(plab)
        axs[i, 1].minorticks_off()
        fs.panel_letter(axs[i, 0], "aceg"[i], x=0.0, y=1.03)
        fs.panel_letter(axs[i, 1], "bdfh"[i], x=0.0, y=1.03)
        if i < 3:
            axs[i, 0].set_xticklabels([])
            axs[i, 1].set_xticklabels([])
    axs[3, 0].set_xlabel("Time (s)")
    axs[3, 1].set_xlabel("Frequency (Hz)")
    legend_top(fig, axs[0, 0], 3, y=0.9)
    fs.save(fig, str(OUT / "fig_verif_irregular"))


def vmoor():
    """Mooring against FAST.Farm (owner 2026-11-24 16:51: the buoy restoring-force panel is dropped)."""
    fa = pd.read_csv(D / "verif" / "main-20261124" / "f4a-r-prime.csv.gz")
    mb = pd.read_csv(D / "verif" / "main-20261124" / "f4b-waves-wf2-motions.csv.gz")
    tb = pd.read_csv(D / "verif" / "main-20261124" / "f4b-waves-wf2-tensions.csv.gz")
    fig = plt.figure(figsize=(fs.DOUBLE, 118 * fs.MM))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.28)
    b = fig.add_subplot(gs[0, :])
    w = (fa.Time >= 400) & (fa.Time <= 600)
    for ch, col in [("FAIRTEN1", C["blue"]), ("FAIRTEN7", C["orange"])]:
        b.plot(fa.Time[w], fa[f"{ch}_fast_farm"][w] / 1e3, color=fs.INK, lw=1.4)
        b.plot(fa.Time[w], fa[f"{ch}_ours"][w] / 1e3, color=col, lw=1.0, ls=(0, (4, 2)))
    b.plot([], [], color=fs.INK, lw=1.4, label="FAST.Farm")
    b.plot([], [], color=C["blue"], ls=(0, (4, 2)), label="Fairlead 1, OpenFAWE")
    b.plot([], [], color=C["orange"], ls=(0, (4, 2)), label="Fairlead 7, OpenFAWE")
    b.set_ylim(1750, 3500)
    b.legend(loc="upper right", fontsize=9, ncol=3)
    b.set_xlabel("Time (s)")
    b.set_ylabel("Tension (kN)")
    b.set_xlim(400, 600)
    fs.panel_letter(b, "a", x=0.0, y=1.03)
    c = fig.add_subplot(gs[1, 0])
    w = (mb.Time >= 400) & (mb.Time <= 600)
    for u, col in [("T1", C["blue"]), ("T2", C["orange"])]:
        c.plot(mb.Time[w], mb[f"{u}_PtfmSurge_fast_farm"][w], color=fs.INK, lw=1.4)
        c.plot(mb.Time[w], mb[f"{u}_PtfmSurge_ours"][w], color=col, lw=1.0, ls=(0, (4, 2)))
    c.plot([], [], color=fs.INK, lw=1.4, label="FAST.Farm")
    c.plot([], [], color=C["blue"], ls=(0, (4, 2)), label="Platform 1, OpenFAWE")
    c.plot([], [], color=C["orange"], ls=(0, (4, 2)), label="Platform 2, OpenFAWE")
    c.set_ylim(-1.9, 4.6)
    c.legend(loc="upper right", fontsize=9)
    c.set_xlabel("Time (s)")
    c.set_ylabel("Surge (m)")
    fs.panel_letter(c, "b", x=0.0, y=1.03)
    e = fig.add_subplot(gs[1, 1])
    w = (tb.Time >= 400) & (tb.Time <= 600)
    for ch, col in [("FAIRTEN3", C["aqua"]), ("FAIRTEN6", C["violet"])]:
        e.plot(tb.Time[w], tb[f"{ch}_fast_farm"][w] / 1e3, color=fs.INK, lw=1.4)
        e.plot(tb.Time[w], tb[f"{ch}_ours"][w] / 1e3, color=col, lw=1.0, ls=(0, (4, 2)))
    e.plot([], [], color=fs.INK, lw=1.4, label="FAST.Farm")
    e.plot([], [], color=C["aqua"], ls=(0, (4, 2)), label="Fairlead 3, OpenFAWE")
    e.plot([], [], color=C["violet"], ls=(0, (4, 2)), label="Fairlead 6, OpenFAWE")
    e.legend(loc="center right", fontsize=9)
    e.set_xlabel("Time (s)")
    e.set_ylabel("Tension (kN)")
    fs.panel_letter(e, "c", x=0.0, y=1.03)
    fs.save(fig, str(OUT / "fig_verif_mooring"))


def vsteps():
    base = D / "verif" / "main-20261124"
    e, e2, c = (pd.read_csv(base / f"h7-{n}-cd.csv.gz") for n in ("e", "e2", "c"))
    n = min(len(e), len(e2), len(c))
    e, e2, c = e[:n], e2[:n], c[:n]
    t = e.t_s
    cw = cw_span(e, names=("CrosswindNormal", "CrosswindPrepTransOut"))
    rows = [("anchor_tension_N", 1e-3, "Anchor tension (kN)", 1e-3, "Difference (kN)"),
            ("base_x_m", 1.0, "Surge (m)", 1e3, "Difference (mm)"),
            ("pitch_rad", -180 / np.pi, "Pitch (°)", -180 / np.pi * 1e3, "Difference (10$^{-3}$ °)")]
    fig, axs = plt.subplots(3, 2, figsize=(fs.DOUBLE, 115 * fs.MM), sharex=True, gridspec_kw={"hspace": 0.25, "wspace": 0.3})
    for i, (q, sc, lab, dsc, dlab) in enumerate(rows):
        a, b = axs[i, 0], axs[i, 1]
        for ax in (a, b):
            band(ax, *cw)
        a.plot(t, e[q] * sc, color=fs.INK, lw=0.8, label="Reference, 1 ms and 10 ms")
        a.plot(t, e2[q] * sc, color=C["blue"], lw=0.6, ls=(0, (4, 2)), label="Tether step 0.5 ms")
        a.plot(t, c[q] * sc, color=C["orange"], lw=0.6, ls=(0, (1, 1.5)), label="Coupling step 5 ms")
        b.plot(t, (e2[q] - e[q]) * dsc, color=C["blue"], lw=0.7, label="Tether step 0.5 ms")
        b.plot(t, (c[q] - e[q]) * dsc, color=C["orange"], lw=0.7, label="Coupling step 5 ms")
        a.set_ylabel(lab)
        b.set_ylabel(dlab)
        fs.panel_letter(a, "ace"[i], x=0.0, y=1.03)
        fs.panel_letter(b, "bdf"[i], x=0.0, y=1.03)
    axs[2, 0].set_xlabel("Time (s)")
    axs[2, 1].set_xlabel("Time (s)")
    legend_top(fig, axs[0, 0], 3, y=0.93)
    fs.save(fig, str(OUT / "fig_verif_steps"))


# ----------------------------------------------------------------- chapter 4
def oe2():
    d = pd.read_csv(D / "verif" / "main-20261124" / "oe2" / "oe2-series.csv.gz")
    cw = cw_span(d)
    rows = [("surge_m", "Surge (m)"), ("heave_m", "Heave (m)"), ("pitch_deg", "Pitch (°)"),
            ("fair1_kN", "Fairlead 1 tension (kN)")]
    fig, axs = plt.subplots(4, 1, figsize=(fs.DOUBLE, 130 * fs.MM), sharex=True, gridspec_kw={"hspace": 0.18})
    for i, (q, lab) in enumerate(rows):
        a = axs[i]
        band(a, *cw)
        a.plot(d.t_s, d[f"{q}_no_kite"], color=fs.MUTED, lw=0.6, label="N4, without the kite")
        a.plot(d.t_s, d[f"{q}_kite"], color=C["blue"], lw=0.6, label="N4, with the kite")
        a.set_ylabel(lab)
        fs.panel_letter(a, "abcd"[i], x=0.0, y=1.02)
    axs[-1].set_xlabel("Time (s)")
    h, l = axs[0].get_legend_handles_labels()
    h.append(Patch(color=CW_BAND, lw=0)); l.append("Crosswind")
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=3)
    fs.save(fig, str(OUT / "fig_kite_platform"))


REC_ROWS = [("airspeed", 1.0, "Airspeed\n(m/s)"), ("T_anchor", 1e-3, "Anchor\ntension (kN)"),
            ("offset", 1.0, "Platform\noffset (m)"), ("pitch_deg", 1.0, "Pitch (°)"),
            ("moor_h", 1.0, "Mooring\nforce (kN)")]


def recovery_a():
    runs = [("se3-w1", "Normal wind", fs.INK, "solid"), ("a-eog", "EOG", C["blue"], "solid"),
            ("a-edc", "EDC", C["orange"], "solid"), ("a-ewsv", "EWS, vertical", C["aqua"], (0, (4, 2))),
            ("a-ewsh", "EWS, horizontal", C["violet"], (0, (1, 1.4)))]
    fig, axs = plt.subplots(len(REC_ROWS), 1, figsize=(fs.DOUBLE, 165 * fs.MM), sharex=True, gridspec_kw={"hspace": 0.32})
    for name, lab, col, ls in runs:
        d = rec_csv(name)
        w = (d.t >= 560) & (d.t <= 900)
        for i, (q, sc, ylab) in enumerate(REC_ROWS):
            axs[i].plot(d.t[w], d[q][w] * sc, color=col, ls=ls, lw=0.9, label=lab)
    for i, (q, sc, ylab) in enumerate(REC_ROWS):
        axs[i].axvline(600, color=fs.INK2, lw=0.7, ls=(0, (2, 2)))
        axs[i].set_ylabel(ylab)
        fs.panel_letter(axs[i], "abcde"[i], x=0.0, y=1.02)
    axs[-1].set_xlabel("Time (s)")
    axs[-1].set_xlim(560, 900)
    fig.align_ylabels(axs)
    legend_top(fig, axs[0], 5, y=0.9)
    fs.save(fig, str(OUT / "fig_recovery_events"))


def recovery_b():
    from matplotlib.lines import Line2D
    val = {r["run"]: r for r in json.load(open(D / "validity-node3.json"))["runs"]}
    style = {"seated": ("o", C["blue"], True, "Valid recovery, seated"),
             "seat_timeout": ("s", C["orange"], False, "Not seated within the time-out"),
             "time_limit": ("D", C["violet"], False, "Flight time limit reached"),
             "stall": ("X", C["red"], True, "Stalled in a hover mode")}
    runs = [(f"b-10-{v}", f"$V_{{cg}}$ = {v} m/s", col) for v, col in
            zip(range(6), [fs.INK, C["blue"], C["aqua"], C["yellow"], C["orange"], C["red"]])]
    rows = [("airspeed", 1.0, "Airspeed\n(m/s)"), ("T_anchor", 1e-3, "Anchor\ntension (kN)"),
            ("offset", 1.0, "Platform\noffset (m)")]
    fig = plt.figure(figsize=(fs.DOUBLE, 115 * fs.MM))
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[0.62, 1.75], hspace=0.32, wspace=0.32)
    env = fig.add_subplot(gs[:, 0])
    for u in (8, 10, 12):
        for v in range(6):
            r = val.get(f"node3-b-{u}-{v}")
            if r is None:
                continue
            mk, col, fill, _ = style[r["end"]["reason"]]
            env.plot(u, v, marker=mk, ms=7, ls="none", color=col, mfc=col if fill else "white", mec=col, mew=1.3)
    env.set_xticks([8, 10, 12]); env.set_xlim(7, 13); env.set_ylim(-0.6, 5.6)
    env.set_xlabel("Wind speed (m/s)"); env.set_ylabel("Gust amplitude $V_{cg}$ (m/s)")
    fs.panel_letter(env, "a", x=0.0, y=1.01)
    axs = [fig.add_subplot(gs[i, 1]) for i in range(len(rows))]
    for name, lab, col in runs:
        d = rec_csv(name)
        w = (d.t >= 560) & (d.t <= 1150)
        for i, (q, sc, ylab) in enumerate(rows):
            axs[i].plot(d.t[w], d[q][w] * sc, color=col, lw=0.8, label=lab)
    for i, (q, sc, ylab) in enumerate(rows):
        axs[i].axvline(600, color=fs.INK2, lw=0.7, ls=(0, (2, 2)))
        axs[i].set_ylabel(ylab)
        axs[i].set_xlim(560, 1150)
        fs.panel_letter(axs[i], "bcd"[i], x=0.0, y=1.02)
        if i < len(rows) - 1:
            axs[i].set_xticklabels([])
    axs[-1].set_xlabel("Time (s)")
    fig.align_ylabels(axs)
    hand = [Line2D([], [], marker=m, ls="none", color=c, mfc=c if f else "white", mec=c, mew=1.3, ms=6, label=l)
            for m, c, f, l in style.values()]
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(hand + h, [x.get_label() for x in hand] + l, loc="lower center", bbox_to_anchor=(0.5, 0.9),
               ncol=4, columnspacing=1.1, handlelength=1.8)
    fs.save(fig, str(OUT / "fig_recovery_ecd"))


def recovery_c():
    runs = [("c-nwp-w1", "Normal wind", fs.INK, "solid"), ("c-ewm-w1", "EWM, waves 1", C["blue"], "solid"),
            ("c-ewm-w2", "EWM, waves 2", C["orange"], (0, (4, 2)))]
    rows = [("offset", 1.0, "Platform\noffset (m)"), ("pitch_deg", 1.0, "Pitch (°)"),
            ("moor_h", 1.0, "Mooring\nforce (kN)"), ("lock_F", 1e-3, "Lock\nforce (kN)")]
    fig, axs = plt.subplots(len(rows), 1, figsize=(fs.DOUBLE, 135 * fs.MM), sharex=True, gridspec_kw={"hspace": 0.3})
    for name, lab, col, ls in runs:
        d = rec_csv(name)
        for i, (q, sc, ylab) in enumerate(rows):
            axs[i].plot(d.t, d[q] * sc, color=col, ls=ls, lw=0.7, label=lab)
    for i, (q, sc, ylab) in enumerate(rows):
        axs[i].set_ylabel(ylab)
        fs.panel_letter(axs[i], "abcd"[i], x=0.0, y=1.02)
    axs[-1].set_xlabel("Time (s)")
    axs[-1].set_xlim(0, 650)
    fig.align_ylabels(axs)
    legend_top(fig, axs[0], 3, y=0.9)
    fs.save(fig, str(OUT / "fig_recovery_storm"))


ARR = [("t-s", "A0, single unit", fs.INK, "solid", 1.0), ("t-l3-u1", "A1, unit 1", C["blue"], "solid", 0.9),
       ("t-l3-u2", "A1, unit 2 (middle)", C["orange"], "solid", 0.9),
       ("t-l3-u3", "A1, unit 3", C["aqua"], "solid", 0.9)]


def arrays_still():
    data = {n: main_csv(n) for n, *_ in ARR}
    cw = cw_span(data["t-s"], names=("CrosswindNormal", "CrosswindPrepTransOut"))
    rows = [("offset", 1.0, "Platform\noffset (m)"), ("moor_h", 1.0, "Mooring\nforce (kN)"),
            ("pitch_deg", 1.0, "Pitch (°)"), ("anchor_tension_N", 1e-3, "Anchor\ntension (kN)")]
    fig, axs = plt.subplots(len(rows), 2, figsize=(fs.DOUBLE, 150 * fs.MM), gridspec_kw={"width_ratios": [1.75, 1], "hspace": 0.3, "wspace": 0.22})
    win = (560, 640)
    for i, (q, sc, lab) in enumerate(rows):
        band(axs[i, 0], *cw)
        axs[i, 0].axvspan(*win, color="#c9c8c0", lw=0, zorder=0.5)
        for n, name, col, ls, lw in ARR:
            d = data[n]
            axs[i, 0].plot(d.t_s, d[q] * sc, color=col, ls=ls, lw=0.6 * lw, label=name)
            w = (d.t_s >= win[0]) & (d.t_s <= win[1])
            axs[i, 1].plot(d.t_s[w], d[q][w] * sc, color=col, ls=ls, lw=lw)
        axs[i, 0].set_ylabel(lab)
        axs[i, 0].set_xlim(0, 1320)
        axs[i, 1].set_xlim(*win)
        fs.panel_letter(axs[i, 0], "aceg"[i], x=0.0, y=1.03)
        fs.panel_letter(axs[i, 1], "bdfh"[i], x=0.0, y=1.03)
        if i < len(rows) - 1:
            axs[i, 0].set_xticklabels([])
            axs[i, 1].set_xticklabels([])
    axs[-1, 0].set_xlabel("Time (s)")
    axs[-1, 1].set_xlabel("Time (s)")
    fig.align_ylabels(axs[:, 0])
    h, l = axs[0, 0].get_legend_handles_labels()
    h += [Patch(color=CW_BAND, lw=0), Patch(color="#c9c8c0", lw=0)]
    l += ["Crosswind", "Window of the right column"]
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=3, columnspacing=1.3)
    fs.save(fig, str(OUT / "fig_array_still"))


def phase_stats(d, q, how="mean"):
    out = []
    for p, _ in fs.PHASES:
        s = d.loc[d.phase == p, q]
        out.append(s.mean() if how == "mean" else s.std() if how == "std" else s.max())
    return out


def arrays_states():
    runs = [("t-s", "Single unit", fs.INK, "o"), ("t-l2-u1", "Two units, unit 1", C["violet"], "v"),
            ("t-l2-u2", "Two units, unit 2", C["magenta"], "^"), ("t-l3-u1", "Three units, unit 1", C["blue"], "s"),
            ("t-l3-u2", "Three units, unit 2", C["orange"], "D"), ("t-l3-u3", "Three units, unit 3", C["aqua"], "P")]
    data = {n: main_csv(n) for n, *_ in runs}
    panels = [("offset", "mean", "Mean offset (m)"), ("moor_h", "mean", "Mean mooring force (kN)"),
              ("pitch_deg", "std", "Pitch std. (°)"), ("ground_power_W", "mean", "Mean ground power (kW)")]
    fig, axs = plt.subplots(2, 2, figsize=(fs.DOUBLE, 115 * fs.MM), gridspec_kw={"hspace": 0.42, "wspace": 0.28})
    x = np.arange(len(fs.PHASES))
    for k, (q, how, lab) in enumerate(panels):
        a = axs.flat[k]
        for n, name, col, mk in runs:
            y = phase_stats(data[n], q, how)
            if q == "ground_power_W":
                y = [v / 1e3 for v in y]
            a.plot(x, y, marker=mk, ms=4.5, color=col, lw=1.0, mfc="none" if n != "t-s" else col, label=name)
        a.set_xticks(x)
        a.set_xticklabels(PHASE_LABELS)
        a.set_ylabel(lab)
        fs.panel_letter(a, "abcd"[k], x=0.0, y=1.03)
    legend_top(fig, axs[0, 0], 3, y=0.93)
    fs.save(fig, str(OUT / "fig_array_phases"))


def farm_tensions(run, lines):
    t, vals = [], {l: [] for l in lines}
    with gzip.open(D / "arrays" / "main-20261124" / f"farm-node3-{run}.jsonl.gz", "rt") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r["k"] % 10:
                continue
            t.append(r["t"])
            for l in lines:
                vals[l].append(max(r["tensions"][l]))
    return np.array(t), {l: np.array(v) / 1e3 for l, v in vals.items()}


def arrays_waves():
    runs = [("t-sw", "A0, single unit", fs.INK, 1.0), ("t-l3w-u1", "A1, unit 1", C["blue"], 0.9),
            ("t-l3w-u2", "A1, unit 2 (middle)", C["orange"], 0.9), ("t-l3w-u3", "A1, unit 3", C["aqua"], 0.9)]
    data = {n: main_csv(n) for n, *_ in runs}
    cw = cw_span(data["t-sw"], names=("CrosswindNormal", "CrosswindPrepTransOut"))
    fig = plt.figure(figsize=(fs.DOUBLE, 135 * fs.MM))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.75, 1], hspace=0.42, wspace=0.25)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 0]); e = fig.add_subplot(gs[1, 1])
    g = fig.add_subplot(gs[2, :])
    band(a, *cw)
    win = (600, 660)
    a.axvspan(*win, color="#c9c8c0", lw=0, zorder=0.5)
    for n, name, col, lw in runs:
        d = data[n]
        a.plot(d.t_s, d.offset, color=col, lw=0.6 * lw, label=name)
        w = (d.t_s >= win[0]) & (d.t_s <= win[1])
        b.plot(d.t_s[w], d.base_x_m[w], color=col, lw=lw)
        j = d.phase == "Crosswind"
        for ax, qq in ((c, "base_x_m"), (e, "pitch_deg")):
            x = d[qq][j].to_numpy(); f, p = welch(x - x.mean(), fs=10.0, nperseg=2048)
            ax.loglog(f[1:], p[1:], color=col, lw=lw)
            top = p[1:].max()
            lo, hi = ax.get_ylim() if ax.lines[:-1] else (np.inf, 0)
            ax.set_ylim(min(lo, top * 1e-6), max(hi, top * 5))
    a.set_xlim(0, 1320); a.set_xlabel("Time (s)"); a.set_ylabel("Platform offset (m)")
    b.set_xlabel("Time (s)"); b.set_ylabel("Surge (m)")
    for ax in (c, e):
        ax.set_xlim(2e-3, 0.5); ax.set_xlabel("Frequency (Hz)")
    c.set_ylabel("Surge PSD (m²/Hz)"); e.set_ylabel("Pitch PSD (°²/Hz)")
    t1, v1 = farm_tensions("l3w", ["7", "8", "9", "10"])
    t0, v0 = farm_tensions("l3-shared", ["7", "8", "9", "10"])
    keep = t0 < t0.max() - 2.0
    t0 = t0[keep]; v0 = {k: v[keep] for k, v in v0.items()}
    band(g, *cw)
    g.plot(t1, v1["7"], color=C["blue"], lw=0.5, label="Shared line, waves")
    g.plot(t0, v0["7"], color=fs.INK, lw=1.0, label="Shared line, still water")
    g.set_xlim(0, 1320); g.set_xlabel("Time (s)"); g.set_ylabel("Fairlead tension (kN)")
    g.legend(loc="upper left", ncol=1)
    for ax, L in zip((a, b, c, e, g), "abcde"):
        fs.panel_letter(ax, L, x=0.0, y=1.03)
    h, l = a.get_legend_handles_labels()
    h += [Patch(color=CW_BAND, lw=0), Patch(color="#c9c8c0", lw=0)]; l += ["Crosswind", "Window of (b)"]
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=3, columnspacing=1.2)
    fs.save(fig, str(OUT / "fig_array_waves"))


def arrays_vortex():
    runs = [("v-sw", "A0, single unit", fs.INK, 1.1), ("v-l2w-u1", "A3, unit 1 (upwind)", C["blue"], 0.9),
            ("v-l2w-u2", "A3, unit 2 (downwind)", C["orange"], 0.9)]
    data = {n: main_csv(n) for n, *_ in runs}
    on = pd.read_csv(D / "arrays" / "main-20261124" / "wake-l2" / "on-unit-2.csv.gz")
    off = pd.read_csv(D / "arrays" / "main-20261124" / "wake-l2" / "off-unit-2.csv.gz")
    fig, axs = plt.subplots(3, 2, figsize=(fs.DOUBLE, 120 * fs.MM), gridspec_kw={"hspace": 0.3, "wspace": 0.3})
    win = (360, 440)
    cw = cw_span(data["v-sw"])  # vortex flights: crosswind mode only, as in the whole-flight table
    left = [("offset", 1.0, "Platform offset (m)"), ("moor_h", 1.0, "Mooring force (kN)"), ("aero_lift_N", 1e-3, "Lift (kN)")]
    for i, (q, sc, lab) in enumerate(left):
        a = axs[i, 0]
        band(a, *cw)
        for n, name, col, lw in runs:
            d = data[n]
            w = (d.t_s >= win[0]) & (d.t_s <= win[1])
            a.plot(d.t_s[w], d[q][w] * sc, color=col, lw=lw, label=name)
        a.set_ylabel(lab)
        a.set_xlim(*win)
        fs.panel_letter(a, "ace"[i], x=0.0, y=1.03)
    axs[2, 0].set_xlabel("Time (s)")
    wl = (on.t_s >= 467.7) & (on.t_s <= 488.7)
    right = [("lift_N", 1e-3, "Lift (kN)"), ("drag_N", 1e-3, "Drag (kN)"), ("shadow_power_W", 1e-3, "Power (kW)")]
    for i, (q, sc, lab) in enumerate(right):
        a = axs[i, 1]
        a.plot(off.t_s[wl], off[q][wl] * sc, color=C["violet"], lw=1.0, label="A3 downwind unit, interference off")
        a.plot(on.t_s[wl], on[q][wl] * sc, color=C["orange"], lw=1.0, ls=(0, (4, 2)), label="A3 downwind unit, interference on")
        a.set_ylabel(lab)
        fs.panel_letter(a, "bdf"[i], x=0.0, y=1.03)
    axs[2, 1].set_xlabel("Time (s)")
    for i in range(2):
        axs[i, 0].set_xticklabels([])
        axs[i, 1].set_xticklabels([])
    fig.align_ylabels(axs[:, 0]); fig.align_ylabels(axs[:, 1])
    h, l = axs[0, 0].get_legend_handles_labels()
    h2, l2 = axs[0, 1].get_legend_handles_labels()
    h.append(Patch(color=CW_BAND, lw=0)); l.append("Crosswind")
    fig.legend(h + h2, l + l2, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=3, columnspacing=1.1)
    fs.save(fig, str(OUT / "fig_array_vortex"))


if __name__ == "__main__":
    fs.apply()
    which = sys.argv[1:] or ["oe1", "vmoor", "vsteps", "oe2", "recovery_a", "recovery_b", "recovery_c",
                             "arrays_still", "arrays_states", "arrays_waves", "arrays_vortex"]
    for w in which:
        globals()[w]()
        print(w, "ok")
