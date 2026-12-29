"""Figures 2-10 of the article and S1-S4 of the Supplementary material, drawn from data/ and written to out/.

Run from anywhere: python paper/paper2/scripts/figures.py [figure_3 figure_S1 ...]. Nothing is recomputed here. Grey, table-based
flight; blue, vortex-method flight.
"""
import csv, json, os, pathlib, sys
from collections import defaultdict
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import figstyle as fs
import annual_operation as ao
import annual_curves as D

os.chdir(pathlib.Path(__file__).resolve().parents[1])    # paper/paper2
OUT = "out"
GREY, BLUE, ORANGE, AQUA, VIOLET, RED, YEL = "#8f8d86", *[fs.C[k] for k in ("blue", "orange", "aqua", "violet", "red", "yellow")]
SITES = dict(IE_BangorErris=("Bangor Erris", BLUE, "o"), NO_Karmoy_METCentre=("Karmøy", ORANGE, "s"),
             PT_PortoSanto=("Porto Santo", AQUA, "^"), CN_XiaoQingDao_Rushan=("Rushan", VIOLET, "D"))
W = fs.DOUBLE


def style():
    fs.apply()
    plt.rcParams.update({"font.serif": ["Times New Roman", "Liberation Serif"], "axes.edgecolor": "k", "xtick.color": "k", "ytick.color": "k",
                         "axes.labelcolor": "k", "text.color": "k", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "axes.labelpad": 2, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
                         "legend.handletextpad": .5, "legend.columnspacing": 1.4, "legend.borderaxespad": .2, "legend.labelspacing": .25})


def letter(ax, l, dx=-30, dy=2):
    """Panel letter at a fixed offset in points from the top-left corner of the axes."""
    ax.annotate(f"({l})", xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points", fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(f, n):
    os.makedirs(OUT, exist_ok=True); f.savefig(f"{OUT}/{n}.pdf"); f.savefig(f"{OUT}/{n}.png", dpi=220); plt.close(f)


def rows(p): return list(csv.DictReader(open(p, encoding="utf-8")))


VORTEX = ("HoverAccel", "TransIn", "CrosswindNormal", "CrosswindPrepTransOut", "HoverTransOut")


VORTEX = ("HoverAccel", "TransIn", "CrosswindNormal", "CrosswindPrepTransOut", "HoverTransOut")
# Table S2, vertical forces carried by the rotors in the hover modes, in units of the weight: weight, tether, airframe
HOVER = [("4", 1, .18, .08), ("5", 1, .28, .04), ("6", 1, .28, .04), ("7", 1, .26, .04), ("13", 1, .28, .05), ("14", 1, .28, .04), ("15", 1, .16, .05)]
# Table S8, ground-energy difference in five wind conditions (MJ): hover wait, other modes
WIND5 = [("8 m/s", 22.75, 13.90), ("10 m/s", 12.79, 18.62), ("12 m/s", -7.33, 18.52), ("Shear", -11.87, 23.23), ("Turb.", -74.87, 22.33)]


def figure_2():
    meta = json.load(open("data/figures_main/render_phases.json")); im = [plt.imread(f"data/figures_main/render_phase_{k}.png") for k in range(1, 7)]; h, w = im[0].shape[:2]
    H = W * (2 * h / (3 * w)) * .93 + 1.42; f = plt.figure(figsize=(W, H)); fb = 1.42 / H
    g = f.add_gridspec(2, 3, left=0, right=1, top=1, bottom=fb + .015, wspace=.0, hspace=.0)
    for k in range(6):
        ax = f.add_subplot(g[k // 3, k % 3]); ax.imshow(im[k], interpolation="lanczos"); ax.set_axis_off()
        ax.text(.02, .97, f"({'abcdef'[k]})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
        if k == 0: x, y = meta["panels"][0]["wind_label"]; ax.text(x, y - 18, r"$\mathbf{U}_\infty$", ha="center", va="bottom", fontsize=10)
    def load(n):
        d = pd.read_csv(f"data/attitude/{n}"); return d.t_s.values, d.height_m.values, d.P_g_W.values / 1e3, d.cum_ground_J.values / 1e6, d["mode"].values
    a, b = load("s0b-e4-attitude.csv"), load("bp7-attitude.csv"); inv = np.flatnonzero(np.isin(b[4], VORTEX))
    g = f.add_gridspec(1, 3, left=.062, right=.995, top=fb - .035, bottom=.31 / H, wspace=.27)
    for j, (k, lab) in enumerate(((1, "Height (m)"), (2, r"$P_g$ (kW)"), (3, r"$E_g$ (MJ)"))):
        ax = f.add_subplot(g[0, j]); ax.axvspan(b[0][inv[0]], b[0][inv[-1]], color=BLUE, alpha=.08, lw=0)
        ax.plot(a[0], a[k], color=GREY, lw=1.2, label="Table-based"); ax.plot(b[0], b[k], color=BLUE, lw=.6, label="Vortex method")
        ax.set(xlim=(0, 1450), xlabel="Time (s)", ylabel=lab); ax.set_xticks([0, 400, 800, 1200]); letter(ax, "ghi"[j], dx=-31, dy=1)
        if j == 1: ax.set_ylim(-1300, 700)
        if j == 2: ax.legend(loc="lower left")
    save(f, "Figure_2")


def figure_3():
    """Field comparison: lift around the loop, lift ratio, motor power, loop power against the wind."""
    f = plt.figure(figsize=(W, 4.75)); L, Rr = .062, .995; S = (("CL_flight", "Flight-derived", "k", "^", "-"), ("CL_simulator", "Makani simulator", ORANGE, "o", (0, (3, 1.6))), ("CL_ours", "Present lifting-surface model", BLUE, "s", "-"))
    t = f.add_gridspec(2, 5, left=L, right=Rr, top=.915, bottom=.49, wspace=.34, hspace=.36); by = defaultdict(list); [by[r["flight"]].append(r) for r in rows("data/fl6p/fl6p-cl-by-loop-angle.csv")]
    for k, n in enumerate(sorted(by)):
        ax = f.add_subplot(t[k // 5, k % 5]); b = sorted(by[n], key=lambda r: int(r["bin"])); x = [float(r["loop_angle_centre_deg"]) for r in b]
        for key, _, c, m, ls in S: ax.plot(x, [float(r[key]) for r in b], color=c, ls=ls, lw=1, marker=m, ms=2.6, mew=0)
        ax.set(xlim=(0, 360), xticks=[0, 180, 360]); ax.set_title(n, fontsize=8.5, pad=2)
        if k % 5 == 0: ax.set_ylabel(r"$C_L$")
        if k >= 5: ax.set_xlabel("Loop angle (°)")
        else: ax.set_xticklabels([])
        if k == 0: letter(ax, "a", dx=-31, dy=6)
    f.legend([Line2D([], [], color=c, ls=ls, lw=1, marker=m, ms=4, mew=0) for _, _, c, m, ls in S], [s[1] for s in S], loc="upper center", ncol=3, bbox_to_anchor=(.53, 1.005), handlelength=2.4)
    d = json.load(open("data/res/s1b-fl6-prime-summary.json")); R = d["rows"]; x = np.arange(1, 11); o, s = [np.array([r[k] for r in R]) * 100 for k in ("ours_ratio_minus_one", "simulator_ratio_minus_one")]
    g = f.add_gridspec(1, 4, left=L, right=Rr, top=.365, bottom=.093, wspace=.42, width_ratios=[1, 1, 1, 1.25]); ax = f.add_subplot(g[0]); ax.plot(x, s, "o", color=ORANGE, ms=4, mew=0); ax.plot(x, o, "s", color=BLUE, ms=4, mew=0)
    ax.axhline(d["median_of_absolute_ratios"] * 100, color=BLUE, lw=.8, ls=(0, (3, 2))); ax.axhline(d["report_median_of_absolute_ratios_simulator"] * 100, color=ORANGE, lw=.8, ls=(0, (3, 2))); ax.set(ylim=(0, 30), xlabel="Flight CW-", ylabel=r"$\sum L/\sum L_\mathrm{flight}-1$ (%)"); letter(ax, "b")
    pw = [r for r in rows("data/pw/pw-per-flight.csv") if r["variant"] == "k"]; fl = sorted({r["flight"] for r in pw}); cx, dx = f.add_subplot(g[1]), f.add_subplot(g[2]); lim = (-620, 220); cx.plot(lim, lim, color="k", lw=.7, ls="--", zorder=1)
    for j, (p, lab, m, c) in enumerate((("hover", "Hover", "s", VIOLET), ("crosswind", "Crosswind", "o", AQUA))):
        q = {r["flight"]: r for r in pw if r["part"] == p}; me, mo = [np.array([float(q[z][k]) for z in fl]) for k in ("measured_mean_kW", "model_mean_kW")]
        cx.scatter(me, mo, s=18, marker=m, color=c, edgecolor="white", lw=.4, zorder=3, label=lab); xx = x + (j - .5) * .3; dx.scatter(xx, mo - me, s=15, marker=m, color=c, edgecolor="white", lw=.4, zorder=3); dx.vlines(xx, 0, mo - me, color=c, lw=1)
    cx.set(xlim=lim, ylim=lim, xlabel="Measured (kW)", ylabel="Model (kW)"); cx.set_xticks([-600, -300, 0]); cx.set_yticks([-600, -300, 0]); cx.legend(loc="upper left", handletextpad=.1); letter(cx, "c")
    dx.axhline(0, color="k", lw=.6); dx.set(xlabel="Flight CW-", ylabel=r"Model $-$ measured (kW)"); letter(dx, "d")
    for q in (ax, dx): q.set_xticks(x); q.set_xticklabels([str(i) if i % 3 == 1 else "" for i in x]); q.set_xlim(.3, 10.7)
    e = f.add_subplot(g[3]); F = pd.read_csv("data/annual/field_points.csv"); h = [e.errorbar(F.wind, F.p50, yerr=[F.p50 - F.p5, F.p95 - F.p50], fmt="^", ms=3, mew=0, color="k", lw=.6, capsize=1.3, label="Field loops")]
    v = D.g; e.plot(v, D.CUR["M600 as flown"], color=ORANGE, lw=1.2, ls=(0, (3, 1.6)), label="Makani simulator"); e.plot(np.arange(6, 15), np.interp(np.arange(6, 15), v, D.Ps), "s-", color=GREY, lw=1.1, ms=3, mew=0, label="Table-based"); e.plot([8, 10, 12], [r["P_bar_kW"] for r in json.load(open("data/cycle/cycle-vortex-flights.json"))["rows"]], "D", color=BLUE, ms=3.6, mew=0, label="Vortex method")
    e.axhline(0, color="k", lw=.5); e.set(xlim=(5.8, 15), ylim=(-320, 290), xlabel="Wind speed (m/s)", ylabel="Loop power (kW)"); e.set_xticks([6, 8, 10, 12, 14]); e.legend(loc="lower right", fontsize=7.2, handlelength=1.6); letter(e, "e"); save(f, "Figure_3")


def figure_4():
    """Energy of one flight."""
    m = json.load(open("data/s8-bp6/s8-modes.json")); T, V = m["tables"], m["vortex"]; y = np.arange(16)[::-1]; f = plt.figure(figsize=(W, 3.45)); g = f.add_gridspec(2, 3, left=.056, right=.995, top=.945, bottom=.115, wspace=.32, hspace=.48, width_ratios=[1.15, 1, 1]); ax = f.add_subplot(g[:, 0])
    for r, s, c, l in ((T, .2, GREY, "Table-based"), (V, -.2, BLUE, "Vortex method")): ax.barh(y + s, [q["ground_energy_J"] / 1e6 for q in r], height=.36, color=c, label=l)
    ax.axvline(0, color="k", lw=.6); ax.set_yticks(y); ax.set_yticklabels(range(1, 17)); ax.set(ylim=(-.6, 15.6), xlim=(-178, 48), ylabel="Flight mode", xlabel=r"$E_g$ (MJ)"); ax.set_xticks([-150, -100, -50, 0]); ax.legend(loc="upper left"); letter(ax, "a", dx=-25)
    bx = f.add_subplot(g[0, 1]); z = np.zeros(7); a = np.array([h[1:] for h in HOVER])
    for j, (l, c) in enumerate((("Weight", GREY), ("Tether pull", AQUA), ("Airframe", YEL))): bx.bar(range(7), a[:, j], bottom=z, width=.66, color=c, label=l); z += a[:, j]
    bx.set(xlabel="Flight mode", ylabel="Force / weight", ylim=(0, 1.85)); bx.set_xticks(range(7), [h[0] for h in HOVER]); bx.set_yticks([0, .5, 1, 1.5]); bx.legend(loc="upper right", ncol=3, handlelength=.8, columnspacing=.6, handletextpad=.3, fontsize=7.4); letter(bx, "b")
    ch = json.load(open("data/cycle/cycle-vortex-10ms.json"))["crosswind_mean_kW"]; k = ["aero_shaft", "motor_and_conduction_losses", "tether_loss", "ground"]; cx = f.add_subplot(g[1, 1]); x = np.arange(4)
    cx.bar(x - .2, [ch[i][1] for i in k], .36, color=GREY); cx.bar(x + .2, [ch[i][0] for i in k], .36, color=BLUE); cx.set_xticks(x, ["Shaft", "Motor\nloss", "Tether\nloss", "Ground"], fontsize=7.6); cx.set(ylabel="Mean power (kW)", ylim=(0, 125)); letter(cx, "c")
    L = json.load(open("data/s8-bp6/s8-loops.json")); d, e = f.add_subplot(g[0, 2]), f.add_subplot(g[1, 2])
    for key, c in (("tables", GREY), ("vortex", BLUE)):
        q = L[key]["loops"]; n = np.arange(1, len(q) + 1); d.plot(n, [i["mean_ground_power_W"] / 1e3 for i in q], "o-", color=c, ms=2.6, mew=0, lw=1); e.plot(n, [i["tension_N"]["max"] / 1e3 for i in q], "s--", color=c, ms=2.4, mew=0, lw=.8); e.plot(n, [i["tension_N"]["mean"] / 1e3 for i in q], "o-", color=c, ms=2.4, mew=0, lw=1)
    d.set(xlabel="Loop", ylabel="Loop power (kW)", ylim=(0, 110), xlim=(0, 23)); letter(d, "d"); e.set(xlabel="Loop", ylabel="Bridle tension (kN)", ylim=(60, 150), xlim=(0, 23)); letter(e, "e"); e.legend([Line2D([], [], color="k", marker="s", ls="--", ms=2.6, lw=.8, mew=0), Line2D([], [], color="k", marker="o", ms=2.6, lw=1, mew=0)], ["Maximum", "Mean"], loc="center", bbox_to_anchor=(.5, .5)); save(f, "Figure_4")


def figure_5():
    d = json.load(open("data/cycle/cycle-results.json"))["item1"]["rows"]; vf = json.load(open("data/cycle/cycle-vortex-flights.json"))["rows"]; U = [r["V_m_s"] for r in d]; uv = [r["U_m_s"] for r in vf]
    f = plt.figure(figsize=(W, 3.95)); g = f.add_gridspec(2, 4, left=.062, right=.995, top=.95, bottom=.165, wspace=.42, hspace=.44); A = [[f.add_subplot(g[i, j]) for j in range(4)] for i in range(2)]
    kw = dict(color=GREY, lw=1.2, marker="o", ms=3.4, mew=0); st = dict(marker="*", ms=8, color=BLUE, ls="none", mec="white", mew=.4, zorder=5)
    nz = lambda v, k: np.nan if v in (None, "") else v / k
    for ax, k1, k2, s, l, yl, c in ((A[0][0], "P_bar_W", "P_bar_kW", 1e3, r"$\bar P$ (kW)", None, "a"), (A[0][1], "E_oh_J", "E_oh_MJ", 1e6, r"$E_\mathrm{oh}$ (MJ)", (-650, -400), "b"), (A[0][2], "T_star_s", "T_star_h", 3600, r"$T^*$ (h)", (0, 3), "c")):
        ax.plot(U, [nz(r[k1], s) for r in d], **kw); ax.plot(uv, [nz(r[k2], 1) for r in vf], **st); ax.set(xlabel="Wind speed (m/s)", ylabel=l, xlim=(5.6, 14.4)); ax.set_xticks([6, 8, 10, 12, 14]); letter(ax, c)
        if yl: ax.set_ylim(yl)
        if c == "b": ax.set_yticks([-600, -550, -500, -450])
        if c == "a": ax.axhline(0, color="k", lw=.5, zorder=0)
    A[0][2].set_xlim(8.6, 14.4)
    ax = A[0][3]; ax.axhline(0, color="k", lw=.5, zorder=0); hd = []
    for t, ls in (("1h", (0, (1.2, 1.4))), ("3h", (0, (4, 2))), ("8h", "-")):
        ax.plot(U, [r[f"P_cycle_{t}_W"] / 1e3 for r in d], color=GREY, lw=1.1, ls=ls); ax.plot(uv, [r["P_cycle_kW"][t] for r in vf], **st); hd.append(Line2D([], [], color=GREY, lw=1.1, ls=ls, label=t.replace("h", " h")))
    ax.legend(handles=hd, loc="upper left", handlelength=2.2); ax.set(xlabel="Wind speed (m/s)", ylabel=r"$\bar P_\mathrm{fl}$ (kW)", xlim=(5.6, 14.4)); ax.set_xticks([6, 8, 10, 12, 14]); letter(ax, "d")
    w = pd.read_csv("data/flights/fig15_wind_conditions_data.csv").set_index("flight"); cs = [("Uniform", "uniform"), (r"$\alpha_s$ = 1/7", "shear 1/7"), (r"$\alpha_s$ = 0.2", "shear 0.2"), (r"$\rho$ = 1.225", "rho 1.225"), ("Turbulent", "turbulence")]; y = np.arange(5)[::-1]
    for ax, k, l, c in ((A[1][0], "crosswind_MJ", "Crosswind energy (MJ)", "e"), (A[1][1], "landing_MJ", "Landing energy (MJ)", "f")):
        for p, s, col in (("V", .2, BLUE), ("T", -.2, GREY)): ax.barh(y + s, [w[k].get(f"{p}, {q}", np.nan) for _, q in cs], height=.36, color=col)
        ax.set_yticks(y, [q[0] for q in cs] if c == "e" else [""] * 5); ax.set_xlabel(l); letter(ax, c, dx=-30 if c == "e" else -12)
    A[1][0].set_yticklabels([q[0] for q in cs], fontsize=7.5)
    lp = [r for r in rows("data/b2three/b2-laps-three-realizations.csv") if r["first_lap_excluded"] == "no"]; cu = rows("data/b2three/uniform-Pbar-curve.csv"); ax = A[1][2]
    for k, m, c in (("F1", "o", VIOLET), ("F1b", "s", ORANGE), ("F1c", "^", AQUA)): z = [r for r in lp if r["realization"] == k]; ax.scatter([float(r["met_wind_mean_m_s"]) for r in z], [float(r["lap_ground_power_kW"]) for r in z], s=12, marker=m, color=c, lw=0)
    q = [(float(r["V_m_s"]), float(r["Pbar_uniform_kW"])) for r in cu if 8 <= float(r["V_m_s"]) <= 12]; ax.plot(*zip(*q), color="k", lw=.9, ls="--"); ax.set(xlim=(8.4, 12.1), xlabel="Loop wind speed (m/s)", ylabel="Loop power (kW)"); ax.set_xticks([9, 10, 11, 12]); letter(ax, "g")
    f3 = rows("data/b2-f3/b2-f3-laps-vs-bp6.csv")[1:]; f1 = [r for r in rows("data/b2three/b2-laps-three-realizations.csv") if r["realization"] == "F1"][1:]; ax = A[1][3]; n = [int(r["lap"]) for r in f3]
    ax.plot(n, [float(r["lap_ground_power_kW"]) for r in f1], "o-", color=GREY, ms=2.6, mew=0, lw=1); ax.plot(n, [float(r["F3_ground_kW"]) for r in f3], "o-", color=BLUE, ms=2.6, mew=0, lw=1)
    ax.axhline(56.6, color=GREY, lw=.8, ls="--"); ax.axhline(87.9, color=BLUE, lw=.8, ls="--"); ax.set(xlabel="Loop", ylabel="Loop power (kW)", xlim=(1, 24)); letter(ax, "h")
    f.legend([Line2D([], [], **kw), Line2D([], [], **st), Line2D([], [], color="k", lw=.9, ls="--"), Line2D([], [], color=VIOLET, marker="o", ls="none", ms=3.6, mew=0), Line2D([], [], color=ORANGE, marker="s", ls="none", ms=3.6, mew=0), Line2D([], [], color=AQUA, marker="^", ls="none", ms=3.8, mew=0)],
             ["Table-based", "Vortex method", "Uniform wind", "Field 1", "Field 2", "Field 3"], loc="lower center", ncol=6, bbox_to_anchor=(.53, 0))
    save(f, "Figure_5")


def figure_6():
    """Crosswind loops of the two flights and stored wake states of the vortex-method flight (render_wake_states.py)."""
    from matplotlib.cm import ScalarMappable; from matplotlib.colors import Normalize, LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("wake", ["#cfdcef", "#8fb2e2", "#2a78d6", "#0b2d6b"]); meta = {m["file"]: m for m in json.load(open("data/figures_main/render_wake_states.json"))["states"]}
    f = plt.figure(figsize=(W, 4.75)); P = []
    for n in ("E4", "Bprime"): P.append(np.array([[float(r["x_g_m"]), -float(r["y_g_m"]), float(r["height_m"])] for r in rows(f"data/s8-bp6/s8-trajectory3d-{n}.csv") if r["mode"] == "CrosswindNormal"]))
    c = np.vstack(P).mean(0); e3 = c / np.linalg.norm(c); e1 = np.cross([0, 0, 1.], e3); e1 /= np.linalg.norm(e1); e2 = np.cross(e3, e1)
    ax = f.add_axes([.065, .585, .27, .385]); ax.plot(P[0] @ e1, P[0] @ e2, color=GREY, lw=1.5); ax.plot(P[1] @ e1, P[1] @ e2, color=BLUE, lw=.7); ax.set_aspect("equal"); ax.set(xlabel=r"$\xi_1$ (m)", ylabel=r"$\xi_2$ (m)", xlim=(-235, 150), ylim=(-165, 240)); ax.set_xticks([-200, -100, 0, 100]); letter(ax, "a", dx=-30, dy=-4)
    Z = [("render_wake_0044979.png", "b", [.36, .51, .31, .49]), ("render_wake_0044979_side.png", "c", [.685, .51, .31, .49]), ("render_wake_0038759.png", "d", [.0, .085, .325, .415]), ("render_wake_0039261.png", "e", [.335, .085, .325, .415]), ("render_wake_0091389.png", "f", [.67, .085, .325, .415])]
    for n, l, p in Z:
        q = f.add_axes(p); m = meta[n]; q.imshow(plt.imread("data/figures_main/" + n), interpolation="lanczos"); q.set_axis_off(); q.set_anchor("C"); q.text(0, 1, f"({l})", transform=q.transAxes, fontsize=10, fontweight="bold", va="top"); wx, wy = m["wind_label"]
        q.text(wx - 40 if m["view"] == "wide" else wx, wy if m["view"] == "wide" else wy - 14, r"$\mathbf{U}_\infty$", ha="right" if m["view"] == "wide" else "center", va="center" if m["view"] == "wide" else "bottom", fontsize=9)
    k = f.add_axes([.70, .052, .22, .018]); b = f.colorbar(ScalarMappable(Normalize(0, 20), cm), cax=k, orientation="horizontal", extend="max"); b.outline.set_linewidth(.5); b.ax.tick_params(labelsize=7.5, length=2, pad=1); f.text(.69, .061, r"$|\Gamma|$ (m²/s)", ha="right", va="center", fontsize=8.5)
    f.legend([Line2D([], [], color=GREY, lw=1.5), Line2D([], [], color=BLUE, lw=.9), Line2D([], [], color="#e34948", lw=1.6, alpha=.8)], ["Table-based (a), flight path (b, c)", "Vortex method (a)", "Rotor rings"], loc="lower left", bbox_to_anchor=(.0, .022), ncol=3); save(f, "Figure_6")


NAMES = {"c0": "Baseline", "w15": "Winch 1.5 m/s", "w25r": "Winch 2.5 m/s", "w30r": "Winch 3.0 m/s", "h075": "Hover speed × 0.75", "h150": "Hover speed × 1.5", "g2": "Transform gates × 2", "st5": "Staging time 5 s",
         "f30": "Reel-in after 30 s", "f60": "Reel-in after 60 s", "t28": "Transition 28 m/s", "t36": "Transition 36 m/s"}
KIND = {"c": ("k", "s"), "w": (BLUE, "o"), "h": (AQUA, "D"), "g": (YEL, "P"), "s": (YEL, "P"), "f": (ORANGE, "^"), "t": (VIOLET, "v")}


def figure_7():
    d = pd.read_csv("data/flights/fig17_operating_settings_data.csv").sort_values("E_oh_MJ").reset_index(drop=True); a = pd.read_csv("data/annual/annual_settings.csv"); y = np.arange(12)
    f = plt.figure(figsize=(W, 2.45)); g = f.add_gridspec(1, 3, left=.165, right=.995, top=.93, bottom=.16, wspace=.2, width_ratios=[1, 1, 1]); ax, bx, cx = [f.add_subplot(g[j]) for j in range(3)]
    p = bx.get_position(); bx.set_position([p.x0 + .035, p.y0, p.width - .035, p.height])
    for i, r in d.iterrows():
        c, m = KIND[r.run[0]]; ax.plot(r.E_oh_MJ, i, m, color=c, ms=5, mew=0); bx.plot(r.T_oh_s, r.E_oh_MJ, m, color=c, ms=5, mew=0)
    ax.axvline(-538.59, color="k", lw=.7, ls="--", zorder=0); ax.set_yticks(y, [NAMES[k] for k in d.run]); ax.set(xlabel=r"$E_\mathrm{oh}$ (MJ)", ylim=(-.6, 11.6)); letter(ax, "a", dx=-78)
    bx.set(xlabel=r"$T_\mathrm{oh}$ (s)", ylabel=r"$E_\mathrm{oh}$ (MJ)"); letter(bx, "b", dx=-33)
    for s, (l, c, m) in SITES.items(): q = a[a.site == s].set_index("run"); cx.plot([q.change_pct[k] for k in d.run], y, m, color=c, ms=3.8, mew=0, label=l)
    cx.axvline(0, color="k", lw=.7, ls="--", zorder=0); cx.set_yticks(y, [""] * 12); cx.set(xlabel="Change of net annual energy (%)", ylim=(-.6, 11.6)); cx.legend(loc="lower right", handletextpad=.1); letter(cx, "c", dx=-12)
    save(f, "Figure_7")


def figure_8():
    f = plt.figure(figsize=(W, 4.05)); g = f.add_gridspec(2, 1, left=0, right=1, top=1, bottom=0)
    t = f.add_gridspec(1, 3, left=.062, right=.935, top=.95, bottom=.605, wspace=.30, width_ratios=[1, 2.1, 1.02]); b = f.add_gridspec(1, 4, left=.062, right=.995, top=.445, bottom=.09, wspace=.40)
    a = f.add_subplot(t[0]); v = np.linspace(7, 20, 1301); P, E = np.interp(v, ao.VT, ao.PT), np.interp(v, ao.VT, ao.ET); h = np.abs(E / P) / 3.6; v0 = ao.Case(np.array([10.])).cut
    a.plot(v[v < v0 - .03], h[v < v0 - .03], color=RED, label="Equal-cost lull"); a.plot(v[v > v0 + .03], h[v > v0 + .03], color=BLUE, label="Break-even"); a.set(yscale="log", xlim=(7, 20), ylim=(.2, 30), xlabel="Wind speed (m/s)", ylabel="Duration (h)")
    a.yaxis.set_major_locator(FixedLocator([.3, 1, 3, 10, 30])); a.yaxis.set_major_formatter(FixedFormatter(["0.3", "1", "3", "10", "30"])); a.yaxis.set_minor_locator(NullLocator()); a.legend(loc="upper right"); letter(a, "a")
    z = np.load("data/annual/example_paths.npz"); i = int(np.searchsorted(z["time"], np.datetime64("2019-09-01T00").astype("datetime64[h]").astype(int))); w = slice(i, i + 336); d = np.arange(336) / 24; B = f.add_subplot(t[1])
    B.plot(d, z["v"][w], color="k", lw=.9); B.axhline(9.1, color=BLUE, lw=.8, ls="--"); B.axhline(8.5, color=BLUE, lw=.8, ls=":"); B.set(xlim=(0, 14), ylim=(-1.2, 15), xlabel="Time (days)", ylabel="Wind speed (m/s)"); B.set_yticks([5, 10, 15])
    for y, k, c in ((2.3, "PP", GREY), (1.1, "TT", BLUE), (-.1, "PF", AQUA)):
        s = z[k][w].astype(int); e = np.diff(np.r_[0, s, 0]); [B.barh(y, (q - p) / 24, left=p / 24, height=.8, color=c, lw=0) for p, q in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1))]; B.text(14.08, y, k, va="center", ha="left", fontsize=8, clip_on=False)
    letter(B, "b"); print("example launches", {k: int((z[k][w] & ~np.r_[z[k][i - 1], z[k][w][:-1]]).sum()) for k in ("PP", "TT", "PF")})
    M = pd.read_csv("data/annual/annual_operation_threshold_maps.csv"); r = pd.read_csv("data/annual/annual_operation_results.csv"); r = r[r.case == "baseline"]
    pf = {s: r[(r.site == s) & (r.rule == "foresight")].net.iloc[0] for s in SITES}; q = 100 * sum(M[s] / pf[s] for s in SITES) / 4; X = M.assign(q=q).pivot(index="vC", columns="vL", values="q"); C = f.add_subplot(t[2])
    lv = [85, 90, 94, 96, 97, 98, 98.5, 99, 99.5]; cs = C.contourf(X.columns, X.index, X.values, levels=lv, cmap="YlGnBu", extend="min"); C.plot(9.1, 8.5, "*", color=RED, ms=9, mec="white", mew=.5); C.plot([7, 12], [7, 12], color="k", lw=.7)
    C.set(xlim=(7, 12), ylim=(7, 12), xlabel=r"$v_L$ (m/s)", ylabel=r"$v_C$ (m/s)"); C.set_xticks([8, 10, 12]); C.set_yticks([8, 10, 12]); letter(C, "c"); p = C.get_position(); cax = f.add_axes([p.x1 + .008, p.y0, .010, p.height]); cb = f.colorbar(cs, cax=cax); cb.set_ticks([90, 94, 96, 98, 99]); cb.outline.set_linewidth(.5); cb.ax.tick_params(labelsize=7.5, length=2, pad=1.5); print("map max", X.max().max())
    Y = pd.read_csv("data/annual/annual_by_year.csv"); D = f.add_subplot(b[0])
    for j, (k, c) in enumerate((("PP", GREY), ("TT", BLUE), ("PF", AQUA))):
        n = [Y[(Y.site == s) & (Y.rule == k)].launches for s in SITES]; x = np.arange(4) + (j - 1) * .27; D.bar(x, [q.mean() for q in n], .24, color=c, label=k); D.errorbar(x, [q.mean() for q in n], yerr=[[q.mean() - q.min() for q in n], [q.max() - q.mean() for q in n]], fmt="none", ecolor="k", elinewidth=.7, capsize=1.3)
    D.set(ylabel="Launches per year", ylim=(0, 390)); D.set_xticks(range(4), ["BE", "KA", "PS", "RU"]); D.legend(loc="upper center", ncol=3, handlelength=.9, columnspacing=.8); letter(D, "d")
    q = pd.read_csv("data/annual/annual_endurance.csv"); q = q[q.max_flight_h <= 96]; F, G, K = [f.add_subplot(b[j]) for j in (1, 2, 3)]
    for s, (l, c, m) in SITES.items():
        u = q[q.site == s]; k = dict(color=c, marker=m, ms=3, mew=0, lw=1, label=l); F.plot(u.max_flight_h, 100 * u.share, **k); G.plot(u.max_flight_h, 100 * u.rel, **k); u = Y[(Y.site == s) & (Y.rule == "TT")]; K.plot(u.year, u.net / 1e3, **k)
    F.set(ylabel="Overhead share (%)", ylim=(0, 70)); G.set(ylabel="Relative net energy (%)", ylim=(0, 104)); F.legend(loc="upper right"); letter(F, "e"); letter(G, "f"); K.set(xlabel="Year", ylabel="Net energy (GWh/year)", ylim=(0, 1.3)); K.set_xlim(2017.4, 2025.6); K.set_xticks([2018, 2020, 2022, 2024]); letter(K, "g")
    for x in (F, G): x.set(xscale="log", xlabel="Longest allowed flight (h)"); x.xaxis.set_major_locator(FixedLocator([1, 3, 12, 24, 96])); x.xaxis.set_major_formatter(FixedFormatter(["1", "3", "12", "24", "96"])); x.xaxis.set_minor_locator(NullLocator())
    save(f, "Figure_8")


def figure_9():
    """Closed forms: launches and annual loss against the hourly accounts, launches against the cut-in speed, share against the launch energy."""
    q = pd.read_csv("data/annual/closed_form_test.csv"); v = pd.read_csv("data/annual/closed_form_cut_in.csv"); K = pd.read_csv("data/annual/closed_form_overhead.csv")
    f = plt.figure(figsize=(W, 4.1)); g = f.add_gridspec(2, 2, left=.082, right=.985, top=.95, bottom=.10, wspace=.27, hspace=.42); a, b, c, e = [f.add_subplot(g[i // 2, i % 2]) for i in range(4)]; CT = {1: BLUE, 2: ORANGE, 4: AQUA, 8: VIOLET, 16: RED}; MT = {1: "s", 2: "^", 4: "D", 8: "v", 16: "o"}
    for ax, kk, yl, l in ((a, "n", "Launches per year,\nclosed form / hourly", "a"),):
        for t in CT:
            u = q[q.Ts == t].sort_values(["site", "v0"]); x = t * np.geomspace(.80, 1.25, len(u)); ax.plot(x, u[kk + "2"], MT[t], color=CT[t], ms=3, mfc="none", mew=.6); ax.plot(x, u[kk + "3"], MT[t], color=CT[t], ms=3.2, mew=0)
        ax.axhline(1, color="k", lw=.7); ax.set(xscale="log", xlabel=r"$T_s$ (h)", ylabel=yl, ylim=(.4, 1.6)); ax.xaxis.set_major_locator(FixedLocator(list(CT))); ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in CT])); ax.xaxis.set_minor_locator(NullLocator()); letter(ax, l, dx=-40)
    h = pd.read_csv("data/annual/rules_holdout.csv"); RU = (("single", "At cut-in"), ("cube", "Cube root"), ("independent", "Independent"), ("persistent", "Persistent"), ("searched", "Searched"))
    for j, (k_, _) in enumerate(RU):
        for i, t in enumerate(CT): u = np.sort(h[h.Ts == t][k_].values); b.plot(j + (i - 2) * .15 + np.linspace(-.05, .05, len(u)), u, MT[t], color=CT[t], ms=2.8, mew=0)
        b.plot([j - .4, j + .4], [h[k_].median()] * 2, color="k", lw=1.6)
    b.axhline(0, color="k", lw=.7); b.set_yscale("symlog", linthresh=1, linscale=.6); b.set(ylim=(-.45, 130), xlim=(-.55, 4.55), ylabel="Loss against the best\npair, 2022\u20132025 (%)"); b.yaxis.set_major_locator(FixedLocator([0, 1, 10, 100])); b.yaxis.set_major_formatter(FixedFormatter(["0", "1", "10", "100"])); b.yaxis.set_minor_locator(NullLocator()); b.set_xticks(range(5), [l for _, l in RU], fontsize=7.4); letter(b, "b", dx=-40)
    b.legend([Line2D([], [], marker=MT[t], ls="", color=CT[t], ms=3.4, mew=0) for t in CT], [f"{t} h" for t in CT], title=r"$T_s$", loc="upper right", handletextpad=.1, ncol=2, columnspacing=.6, title_fontsize=8)
    a.legend([Line2D([], [], marker="o", ls="", ms=3.6, color="k", mew=0), Line2D([], [], marker="o", ls="", ms=3.6, mfc="none", color="k", mew=.7)], ["With persistence", "Without"], loc="lower left", handletextpad=.1)
    d = pd.read_csv("data/annual/annual_curves.csv"); MD = {"sea": ("o", "M600, this study"), "t300": ("^", "M600, 300 m tether"), "mx2": ("s", "MX2 design")}
    for s, (l, col, m) in SITES.items():
        u = v[v.site == s[:2]]; c.plot(u.v0, u.n, color=col, lw=1.2, label=l)
        for n, (mk, _) in MD.items(): z = d[(d.key == n) & (d.site == s[:2])].iloc[0]; c.plot(z.v0, z.launches - z.out, mk, color=col, ms=4.5, mec="white", mew=.4)
        u = K[K.site == s[:2]]; e.plot(u.hours, u.share, color=col, lw=1.2)
    h1 = c.legend(loc="upper center", ncol=4, handlelength=1.2, columnspacing=1.1); c.add_artist(h1); c.legend([Line2D([], [], marker=m, ls="", color="k", ms=4) for m, _ in MD.values()], [l for _, l in MD.values()], loc="lower left", handletextpad=.1); c.set(xlabel="Cut-in wind speed (m/s)", ylabel="Launches per year", xlim=(4.4, 10.5), ylim=(0, 285)); letter(c, "c", dx=-40)
    e.axvspan(.0069, .0127, color=YEL, alpha=.35, lw=0); e.axvline(.2249, color="k", lw=.9, ls="--"); e.set(xscale="log", yscale="log", xlim=(.004, .66), ylim=(.03, 20), xlabel="Launch and landing energy per rated power (h)", ylabel="Overhead share (%)")
    e.xaxis.set_major_locator(FixedLocator([.01, .1, .5])); e.xaxis.set_major_formatter(FixedFormatter(["0.01", "0.1", "0.5"])); e.yaxis.set_major_locator(FixedLocator([.1, 1, 10])); e.yaxis.set_major_formatter(FixedFormatter(["0.1", "1", "10"])); e.legend([Patch(fc=YEL, alpha=.35), Line2D([], [], color="k", lw=.9, ls="--")], ["Linear take-off", "Hover, M600"], loc="lower left", bbox_to_anchor=(.33, .02)); letter(e, "d", dx=-40); save(f, "Figure_9")


def figure_10():
    """Shorter tether (a-d) and annual operation with five power curves (e-h)."""
    q = pd.read_csv("data/annual/m600_300m_tether_flights.csv"); q = q[q.rho == 1.225]; con, ra = q[q.loop == "cone"], q[q.loop == "raised"]; r4 = pd.read_csv("data/annual/overhead_scaled_300m.csv"); d = pd.read_csv("data/annual/annual_curves.csv"); M = pd.read_csv("data/annual/annual_curves_monthly.csv"); g_ = D.g; L600 = con.dropna(subset=["P600"])
    f = plt.figure(figsize=(W, 4.05)); gs = f.add_gridspec(2, 4, left=.062, right=.992, top=.90, bottom=.10, wspace=.43, hspace=.66); a, b, c, e, p, n_, t, m = [f.add_subplot(gs[i // 4, i % 4]) for i in range(8)]
    C3 = (("425.8 m", BLUE, "-"), ("300 m, smaller loop", RED, "-"), ("300 m, same radius", VIOLET, "--"))
    for (l, col, ls), (Lt, R, el) in zip(C3, ((425.8, 137., 31.), (300., 95.8, 31.0), (300., 136.5, 44.3))):
        k = np.sqrt(Lt ** 2 - R ** 2); el = np.radians(el); u, v = np.array([np.cos(el), np.sin(el)]), np.array([-np.sin(el), np.cos(el)]); T_, B_ = k * u + R * v, k * u - R * v
        a.plot([T_[0], 0, B_[0]], [T_[1], 0, B_[1]], color=col, lw=.7, ls=ls); a.plot([T_[0], B_[0]], [T_[1], B_[1]], color=col, lw=2.4, solid_capstyle="round")
    a.set(xlim=(0, 435), ylim=(0, 345), xlabel="Downwind distance (m)", ylabel="Height (m)"); a.set_xticks([0, 200, 400]); a.set_yticks([0, 100, 200, 300])
    b.plot(L600.wind, L600.P600, "-o", color=BLUE, ms=2.6, lw=1.2); b.plot(con.wind, con.P, "-^", color=RED, ms=2.8, lw=1.2); b.plot(ra.wind, ra.P, "--s", color=VIOLET, ms=2.6, lw=1.2); b.axhline(0, color="k", lw=.5); b.set(xlabel="Wind speed (m/s)", ylabel="Loop power (kW)", xlim=(5.5, 18.5), ylim=(-230, 470))
    c.fill_between(r4.wind, -r4.light, -r4.same, color=RED, alpha=.22, lw=0); c.plot(L600.wind, -L600.E600, "-o", color=BLUE, ms=2.6, lw=1.2); c.plot(con.wind, -con.E, "-^", color=RED, ms=2.8, lw=1.2); c.plot(ra.wind, -ra.E, "--s", color=VIOLET, ms=2.6, lw=1.2); c.set(xlabel="Wind speed (m/s)", ylabel=r"$-E_\mathrm{oh}$ (MJ)", xlim=(5.5, 18.5), ylim=(300, 560))
    for x_, y_, st, col in ((L600.wind, L600.Tst600, "-o", BLUE), (con.wind, con.Tst, "-^", RED), (ra.wind, ra.Tst, "--s", VIOLET)): k = y_.notna(); e.plot(x_[k], y_[k], st, color=col, ms=2.6, lw=1.2)
    e.set(yscale="log", xlabel="Wind speed (m/s)", ylabel="Break-even $T^*$ (h)", xlim=(8, 18.5), ylim=(.2, 15)); e.yaxis.set_major_locator(FixedLocator([.3, 1, 3, 10])); e.yaxis.set_major_formatter(FixedFormatter(["0.3", "1", "3", "10"])); e.yaxis.set_minor_locator(NullLocator())
    for ax in (b, c, e): ax.set_xticks([6, 10, 14, 18] if ax is not e else [10, 14, 18])
    f.legend([Line2D([], [], color=col, ls=ls, lw=1.4, marker=mk, ms=3) for (_, col, ls), mk in zip(C3, "o^s")] + [Patch(fc=RED, alpha=.22)], ["425.8 m tether", "300 m tether, loop scaled with the tether", "300 m tether, same loop radius", "Similarity estimate, 300 m"], loc="upper center", ncol=4, fontsize=7, handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(.525, 1.005))
    N = (("sim", "M600 as flown", "M600, Makani simulator, test site", "k"), ("site", "M600 this study, site density", "M600, this study, test site", GREY), ("sea", "M600 this study", "M600, this study, sea level", BLUE), ("t300", "M600 300 m", "M600, 300 m tether, sea level", RED), ("mx2", "MX2", "MX2 design, sea level", ORANGE))
    S = ["IE", "NO", "PT", "CN"]; sl = ["BE", "KA", "PS", "RU"]
    for j, (key, nm, l, col) in enumerate(N):
        p.plot(g_, D.CUR[nm], color=col, lw=1.2, label=l); z = d[d.key == key].set_index("site").loc[S]; x = np.arange(4) + (j - 2) * .165
        n_.bar(x, z.net / 1e3, .15, color=col, lw=0); t.bar(x, z.hours / 87.66, .15, color=col, lw=0)
        if key in ("t300", "mx2"):
            z = d[d.key == key + "_low"].set_index("site").loc[S]
            for ax, y in ((n_, z.net / 1e3), (t, z.hours / 87.66)): ax.plot(x, y, "D", color="w", mec="k", mew=.6, ms=2.8, ls="")
    p.axhline(0, color="k", lw=.5); p.set(xlim=(4, 20), ylim=(-420, 1100), xlabel="Wind speed (m/s)", ylabel="Loop power (kW)"); p.set_xticks([5, 10, 15, 20])
    n_.set_ylabel("Net energy (GWh/year)"); t.set_ylabel("Time in flight (%)"); t.set_ylim(0, 100)
    for ax in (n_, t): ax.set_xticks(range(4), sl, fontsize=7.5)
    n_.legend([Line2D([], [], marker="D", ls="", mfc="w", mec="k", mew=.6, ms=3)], ["Wind at 165 m"], loc="upper right", handletextpad=.1, fontsize=7)
    for key, col in (("sea", BLUE), ("t300_low", RED), ("mx2_low", ORANGE)):
        for s_, ls in (("IE", "-"), ("PT", "--")): z = M[(M.key == key) & (M.site == s_)]; m.plot(z.month, z.kW, color=col, ls=ls, marker="o", ms=1.9, mew=0, lw=1)
    m.set(xlabel="Month", ylabel="Mean net power (kW)", xlim=(.5, 12.5), ylim=(0, 800)); m.set_xticks([1, 4, 7, 10]); m.legend([Line2D([], [], color="k", lw=1), Line2D([], [], color="k", lw=1, ls="--")], ["BE", "PS"], loc="upper right", ncol=2, columnspacing=.8, handlelength=1.6, fontsize=7)
    f.legend(*p.get_legend_handles_labels(), loc="center", ncol=5, bbox_to_anchor=(.525, .492), fontsize=7, handlelength=1.3, columnspacing=1.0)
    for ax, l in zip((a, b, c, e, p, n_, t, m), "abcdefgh"): letter(ax, l, dx=-30, dy=1)
    save(f, "Figure_10")


def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def figure_S1():
    """Vortex model. The three schematics are those of fig02_vortex.py, the section data come from openfawe.aero.platform_sections.FlapTables."""
    import fig02_vortex as v; v.OUT = "data/figures_main/"; meta = json.load(open("data/figures_main/render_vortex_system.json")); w, h = meta["size"]
    top = (h + 130) / w; wa = .72; hr = 1.72; bt = .30; H = W * wa * top + hr + bt; f = plt.figure(figsize=(W, H)); y0 = (hr + bt) / H; ha = wa * top * W / H; fv, phi = .05, .2
    meta["boxes"] = {k: v_ for k, v_ in meta["boxes"].items()}; ax = f.add_axes([0, y0, wa, ha]); v.panel_render(ax, meta); ax.text(0, .985, "(a)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
    for t in ax.texts:
        if t.get_text() in ("(b)", "(c)"): t.set_text({"(b)": "(d)", "(c)": "(e)"}[t.get_text()])
    b = f.add_axes([.005, (bt + .02) / H, .235, (hr - .10) / H]); v.panel_a(b); b.text(-.02, 1.03, "(d)", transform=b.transAxes, fontsize=10, fontweight="bold", va="top", ha="left")
    c = f.add_axes([.225, (bt + .02) / H, .345, (hr - .10) / H]); v.panel_b(c); c.text(.03, 1.03, "(e)", transform=c.transAxes, fontsize=10, fontweight="bold", va="top")
    for q in (ax, b, c):
        for t in q.texts:
            if not t.get_text().startswith("("): t.set_fontsize(8.5)
    D = [f.add_axes([.795, y0 + ha * .60, .20, ha * .345]), f.add_axes([.795, y0 + ha * .10, .20, ha * .345]), f.add_axes([.63, (bt + .36) / H, .145, (hr - .62) / H]), f.add_axes([.85, (bt + .36) / H, .145, (hr - .62) / H])]
    s = np.linspace(0, .2, 400); D[0].plot(s, smooth((s - fv) / fv), color="k", lw=1.1); D[0].set(xlim=(0, .2), xlabel=r"$\sigma_i$"); D[0].set_xticks([0, fv, 2 * fv, .2]); D[0].set_xticklabels(["0", r"$f$", r"$2f$", "0.2"])
    a = np.linspace(0, 180, 721); D[1].plot(a, smooth(1 + np.cos(np.radians(a)) / phi), color="k", lw=1.1); D[1].axvline(np.degrees(np.arccos(-phi)), color="k", lw=.6, ls=":"); D[1].set(xlim=(0, 180), xlabel=r"$\alpha^0_i$ (°)"); D[1].set_xticks([0, 90, 180])
    for q in D[:2]: q.set_ylim(-.05, 1.1); q.set_yticks([0, .5, 1]); q.set_ylabel(r"Factor of $W_i$")
    d = pd.read_csv("data/figures_main/fig03_sections_data.csv"); hd = []
    for n, l, col in (("oref", "Outer wing", BLUE), ("ref", "Inner wing", AQUA), ("f8", "Horizontal tail", ORANGE), ("approx_blade_rj8", "Vertical tail", VIOLET), ("mp6d", "Pylons", fs.C["magenta"])):
        q = d[d.airfoil == n]; hd += D[2].plot(q.alpha_deg, q.Cl, color=col, lw=1, label=l); D[3].plot(q.alpha_deg, q.Cd, color=col, lw=1)
    for q, l in zip(D[2:], (r"$C_l$", r"$C_d$")): q.set(xlim=(-180, 180), xlabel=r"$\alpha$ (°)", ylabel=l); q.set_xticks([-180, -90, 0, 90, 180])
    for q, l in zip(D, "bcfg"): letter(q, l, dx=-28, dy=1)
    f.legend(hd, [q.get_label() for q in hd], loc="lower center", ncol=5, bbox_to_anchor=(.5, 0)); save(f, "Figure_S1")


def figure_S2():
    """Order of computation in one control period (build_fig05_control.js, redrawn without equation numbers)."""
    from matplotlib.patches import Rectangle, Circle
    f = plt.figure(figsize=(W, W * 94 / 190)); ax = f.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 190), ylim=(0, 85)); ax.set_axis_off(); FILL = "#e4ebf7"
    def box(x, y, w, h, t, no=None, fill=False, dash=False):
        ax.add_patch(Rectangle((x, y), w, h, fc=FILL if fill else "white", ec="k", lw=.9, ls=(0, (4, 2.5)) if dash else "-", zorder=3)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5, linespacing=1.35, zorder=4)
        if no: ax.add_patch(Circle((x, y + h), 2.3, fc="white", ec="k", lw=.8, zorder=5)); ax.text(x, y + h - .1, str(no), ha="center", va="center", fontsize=8, zorder=6)
    def line(*p, arrow=True):
        p = np.array(p, float); ax.plot(p[:, 0], p[:, 1], color="k", lw=.9, zorder=2, solid_joinstyle="miter")
        if arrow: ax.annotate("", xy=p[-1], xytext=p[-2], arrowprops=dict(arrowstyle="-|>", color="k", lw=.9, shrinkA=0, shrinkB=0, mutation_scale=8), zorder=2)
    def lab(x, y, t, **k): ax.text(x, y, t, fontsize=9, **{**dict(ha="center", va="center"), **k})
    def dot(x, y): ax.plot(x, y, "o", color="k", ms=3, zorder=4)
    box(4, 40, 28, 23, "Flight controller\n$\\Delta t$ = 0.01 s\nideal sensors", 3); box(39, 48, 8, 7, "$z^{-1}$"); box(53, 32.5, 8, 7, "$z^{-1}$")
    box(66, 61, 37, 13, "Servos\nfirst order, rate limit", 3, True); box(66, 30, 37, 25, "Power system\ncapacitors, motors,\nrotor speeds\nRK4, 40 × 0.25 ms", 1, True); box(66, 11.5, 37, 11, r"Energy  $E_g=\int V_gI\,\mathrm{d}t$", 5, True)
    box(113, 42, 29, 26, "Aerodynamics\nwhole-kite tables or\nvortex step method\nonce per $\\Delta t$", 2); box(113, 17, 29, 15, "Free wake\none row per $\\Delta t$", 5, dash=True); box(147, 51.5, 9, 7, "ZOH"); box(161, 40, 25, 28, "Kite, tether,\nground station\nRK4 with RKMK\n10 × 1 ms", 4, True)
    line((32, 51.5), (39, 51.5)); lab(35.5, 54, r"$\mathbf{u}_k$"); line((47, 51.5), (50, 51.5), arrow=False); dot(50, 51.5); line((50, 36), (50, 80), (173, 80), (173, 68)); lab(112, 82.3, "ground-station command", fontsize=None) if False else ax.text(112, 82.4, "ground-station command", ha="center", va="center", fontsize=8.5)
    line((50, 67.5), (66, 67.5)); dot(50, 67.5); lab(57, 70, r"$\delta_c$"); line((50, 47), (66, 47)); dot(50, 47); lab(58, 49.5, r"$\tau_c$"); line((50, 36), (53, 36)); line((61, 36), (66, 36)); lab(63.4, 38.8, r"$\Omega_c$")
    line((103, 67.5), (108, 67.5), (108, 62), (113, 62)); lab(105.5, 70, r"$\delta$"); line((103, 50), (113, 50)); lab(108, 52.5, r"$\Omega$"); line((84.5, 30), (84.5, 22.5)); lab(88.5, 26.2, r"$V_g,I$")
    line((127.5, 76.5), (127.5, 68)); lab(130.5, 74, r"$\mathbf{U}$"); line((165, 76.5), (165, 68)); lab(168, 74, r"$\mathbf{U}$"); line((142, 55), (147, 55)); line((156, 55), (161, 55)); lab(144.8, 60.4, r"$\mathbf{F}_b,\mathbf{M}_b$", ha="left", va="center", fontsize=9) if False else ax.text(151.5, 61, r"$\mathbf{F}_b,\mathbf{M}_b$", ha="center", va="center", fontsize=9)
    line((121, 42), (121, 32)); lab(118, 37, r"$\mathbf{\Gamma}_k$"); line((134, 32), (134, 42)); lab(138, 37, r"$\mathbf{W}_k$")
    line((186, 54), (188.5, 54), (188.5, 5), (152, 5)); lab(184, 7.6, r"$\mathbf{s}_{k+1}$"); box(144, 1.5, 8, 7, "$z^{-1}$"); line((144, 5), (18, 5), (18, 40)); lab(136, 7.6, r"$\mathbf{s}_k$"); line((160, 5), (160, 24.5), (142, 24.5)); dot(160, 5)
    line((108, 5), (108, 45.5), (113, 45.5)); dot(108, 5); line((108, 34), (103, 34)); dot(108, 34)
    yl = -2.2; hs = [Patch(fc=FILL, ec="k", lw=.8), Patch(fc="white", ec="k", lw=.8), Patch(fc="white", ec="k", lw=.8, ls="--")]
    ax.set_ylim(-9, 85); ax.legend(hs, ["Integrated in sub-steps", "Evaluated once per period", "Vortex-method modes only"], loc="lower center", ncol=3, bbox_to_anchor=(.5, 0), handlelength=2.2); save(f, "Figure_S2")


def figure_S3():
    f = plt.figure(figsize=(6.3, 3.4)); g0 = f.add_gridspec(2, 2, left=.085, right=.99, top=.95, bottom=.12, wspace=.3, hspace=.5); st = json.load(open("data/res/s1a-static.json"))["rows"]; al = [r["alpha_deg"] for r in st]
    for j, (ko, kd, yl, lim) in enumerate((("CL", "CL_with_offsets", r"$C_L$", None), ("CD_total", "CD_with_offsets", r"$C_D$", (0, .28)), ("lift_to_drag", "lift_to_drag", r"$L/D$", (9, 14)))):
        ax = f.add_subplot(g0[j // 2, j % 2]); ax.plot(al, [r["database"][kd] for r in st], "o--", color=ORANGE, ms=3.6, mew=0, lw=1, label="Makani database"); ax.plot(al, [r["ours"][ko] for r in st], "s-", color=BLUE, ms=3.6, mew=0, lw=1, label="Present model")
        if j == 1: ax.plot(al, [r["ours"]["CD_lifting_surfaces"] for r in st], "s:", color=BLUE, ms=3.6, mfc="white", mew=.8, lw=1, label="Lifting surfaces only")
        ax.set(xlabel=r"$\alpha$ (°)", ylabel=yl); ax.set_xticks([0, 2, 4, 6]); letter(ax, "abc"[j], dy=1)
        if lim: ax.set_ylim(lim)
        if j == 1: ax.legend(loc="lower right")
    d = json.load(open("data/res/s1b-fl6-prime-summary.json")); R = d["rows"]; x = np.arange(1, 11); sl = np.array([r["FL3b"]["slope_per_rad"] for r in R]); ci = np.array([r["FL3b"]["interval_95_per_rad"] for r in R]); bx = f.add_subplot(g0[1, 1]); bx.errorbar(x, sl, yerr=[sl - ci[:, 0], ci[:, 1] - sl], fmt="s", color=BLUE, ms=3.8, mew=0, elinewidth=.9, capsize=2)
    bx.set(ylim=(0, 10), xlim=(.3, 10.7), xlabel="Flight CW-", ylabel=r"$\partial\Delta C_L/\partial\alpha$ (1/rad)"); bx.set_xticks(x); letter(bx, "d"); save(f, "Figure_S3")


def figure_S4():
    m = json.load(open("data/s8-bp6/s8-modes.json")); T, V = m["tables"], m["vortex"]; mo = range(7, 14); rate = [.5 * (V[i]["mean_ground_power_W"] - T[i]["mean_ground_power_W"]) * (V[i]["duration_s"] + T[i]["duration_s"]) / 1e6 for i in mo]; du = [.5 * (V[i]["duration_s"] - T[i]["duration_s"]) * (V[i]["mean_ground_power_W"] + T[i]["mean_ground_power_W"]) / 1e6 for i in mo]; xx = np.arange(8, 15)
    f = plt.figure(figsize=(6.3, 2.2)); g = f.add_gridspec(1, 2, left=.085, right=.99, top=.92, bottom=.20, wspace=.28); r, s = f.add_subplot(g[0]), f.add_subplot(g[1]); r.bar(xx - .2, rate, .36, color=RED, label="Rate part"); r.bar(xx + .2, du, .36, color=ORANGE, label="Duration part"); r.axhline(0, color="k", lw=.6); r.set_xticks(xx); r.set(xlabel="Flight mode", ylabel=r"$\Delta E_g$ (MJ)", ylim=(-2, 24)); r.legend(loc="upper left", handlelength=1); letter(r, "a")
    x = np.arange(5); s.bar(x - .2, [i[2] for i in WIND5], .36, color=AQUA, label="Other modes"); s.bar(x + .2, [i[1] for i in WIND5], .36, color=VIOLET, label="Hover wait"); s.axhline(0, color="k", lw=.6); s.set_xticks(x, ["8 m/s", "10 m/s", "12 m/s", "Shear", "Turbulence"], fontsize=7.5); s.set(xlabel="Wind condition", ylabel=r"$\Delta E_g$ (MJ)", ylim=(-82, 32)); s.legend(loc="lower left", handlelength=1); letter(s, "b"); save(f, "Figure_S4")


ALL = [f"figure_{k}" for k in (*range(2, 11), "S1", "S2", "S3", "S4")]
if __name__ == "__main__":
    style()
    for n in sys.argv[1:] or ALL: globals()[n]()
