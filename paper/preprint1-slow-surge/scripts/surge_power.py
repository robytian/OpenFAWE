"""Figures 6 and 7 and the numbers of Tables 3 and 4: slow surge of the platform and mean power of the loops.

    python paper/preprint1-slow-surge/scripts/surge_power.py

Writes fig06, fig07 and results.json into out/ and prints the two tables. Signs: surge x is positive against the wind,
so a pull along the wind moves the platform to negative x and u = dx/dt is positive when it moves upwind.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import least_squares

import style as S

RUNS = [("r1", "R1 still water", S.C["blue"], "o"), ("r2", "R2 regular waves", S.C["orange"], "s"),
        ("r3", "R3 irregular waves", S.C["aqua"], "^")]
WIND = 10.0               # m/s
T_FREE = json.loads((S.DATA/"platform"/"o2.json").read_text())["cases"]["decay-surge"]["period_ours"]   # 124.17 s
T_FREE = round(T_FREE, 2)
X_HOVER = -0.17           # mean surge in hover, m
X_STATIC, ZETA = -1.90, 0.12   # static offset (m) and damping ratio of the common step response
T_LOOP = 20.9             # loop time of R1 to R3, s

J = {r: json.loads((S.DATA/"flights"/f"c1-{r}-loops.json").read_text()) for r in ("r1", "r2", "r3", "r4", "r1l")}
D = {r: S.read_csv_gz(S.DATA/"flights"/f"c1-{r}-every10.csv.gz") for r in ("r1", "r2", "r3", "r1l")}
B = {r: S.read_csv_gz(S.DATA/"platform"/f"b-c1-{r}.csv.gz") for r in ("r1", "r2", "r3")}
M = S.read_csv_gz(S.DATA/"platform"/"c-mooring-series.csv.gz")


def line(x, y):
    """Least-squares line with the standard errors of slope and offset."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.vstack([x, np.ones(len(x))]).T
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    e = y - A@b
    cov = e@e/(len(y) - 2)*np.linalg.inv(A.T@A)
    return dict(slope=b[0], slope_se=cov[0, 0]**.5, offset=b[1], offset_se=cov[1, 1]**.5,
                r=np.corrcoef(x, y)[0, 1], n=len(x))


def loops(r):
    """Means of every loop: ground power P, rotor shaft power Ps, surge velocity u, surge x, tether power Pt, mooring force."""
    rows = []
    for q in J[r]["laps"]:
        a, b, T = q["first_k"], q["last_k"] + 1, q["duration_s"]
        row = dict(lap=q["lap"], t=(a + b)/200, T=T, Ps=q["energy_J"]["table_shaft_J"]/T/1e3,
                   P=q["mean_ground_power_W"]/1e3, tension=q["mean_tension_N"]/1e3)
        if r in D:
            k, x = D[r]["k"], D[r]["platform_x_g_m"]
            row["u"] = (np.interp(b, k, x) - np.interp(a, k, x))/T
            row["x"] = x[(k >= a) & (k < b)].mean()
        if r in B:
            w = B[r]["work_tether_J"]
            row["Pt"] = (np.interp(b, B[r]["k"], w) - np.interp(a, B[r]["k"], w))/T/1e3
        if r == "r3":
            s = (M["k"] >= a) & (M["k"] < b)
            row["Fm"] = M["Fx_flight"][s].mean()/1e3 if s.any() else np.nan
        rows.append(row)
    return {k: np.array([q[k] for q in rows], float) for k in rows[0]}


L = {r: loops(r) for r in J}
P4 = dict(zip(L["r4"]["lap"].astype(int), L["r4"]["P"]))
PS4 = dict(zip(L["r4"]["lap"].astype(int), L["r4"]["Ps"]))


def dP(r):
    """Ground power of each loop minus that of the same loop on the fixed base."""
    return L[r]["P"] - np.array([P4[int(i)] for i in L[r]["lap"]])


def dPs(r):
    return L[r]["Ps"] - np.array([PS4[int(i)] for i in L[r]["lap"]])


def step(t, t0, xb, x0, Tn, z):
    """Surge of the moored platform, at rest at x0, under a pull that sets in at t0 and has the static offset xb."""
    w = 2*np.pi/Tn
    wd = w*np.sqrt(1 - z*z)
    tau = np.clip(t - t0, 0, None)
    return x0 + (xb - x0)*(1 - np.exp(-z*w*tau)*(np.cos(wd*tau) + z/np.sqrt(1 - z*z)*np.sin(wd*tau)))


def crosswind(r):
    fp = J[r]["first_period"]
    return fp["CrosswindNormal"]/100, fp["CrosswindPrepTransOut"]/100


def slow(r):
    """Surge averaged over one loop time."""
    n = int(round(L[r]["T"][7:].mean()/0.1))
    n += 1 - n % 2
    x = D[r]["platform_x_g_m"]
    m = np.full(len(x), np.nan)
    c = np.concatenate([[0], np.cumsum(x)])
    m[n//2:len(x) - n//2] = (c[n:] - c[:-n])/n
    return D[r]["t_s"], m


def pooled(f, first=5):
    """Line through the loops of R1 to R3 together."""
    xs, ys = zip(*[[v[L[r]["lap"] >= first] for v in f(r)] for r, *_ in RUNS])
    return line(np.concatenate(xs), np.concatenate(ys))


def analyse():
    num = {}
    # mooring stiffness from the loop means of mooring force and surge of R3
    q = L["r3"]
    ok = np.isfinite(q["Fm"]) & (q["lap"] >= 2)
    K = np.polyfit(q["x"][ok], q["Fm"][ok], 1)
    num["mooring"] = dict(stiffness_kN_m=-K[0], force_at_zero_surge_kN=K[1])
    for r in ("r1", "r2", "r3", "r1l"):
        q = L[r]
        first = 5 if r != "r1l" else 10
        s = q["lap"] >= first
        ts, te = crosswind(r)
        t, m = slow(r)
        w = (t > ts + 11) & (t < te - 11)
        p = least_squares(lambda p: m[w] - step(t[w], p[0], p[1], X_HOVER, p[2], p[3]), [ts, -1.9, 124, 0.1]).x
        Fx = np.polyval(K, q["x"][s].mean())
        d = dict(loops=f"{first}-{int(q['lap'][-1])}", surge_period_s=p[2], damping_ratio=p[3],
                 mean_surge_m=q["x"][s].mean(), Fx_kN=Fx, V_Fx_kW=WIND*Fx, P_kW=q["P"][s].mean(),
                 P_on_u=line(q["u"][s], q["P"][s]))
        if r != "r1l":
            d.update(dP_kW=dP(r)[s].mean(), Pt_kW=q["Pt"][s].mean())
        # amplitude of the slow power swing over exp(-zeta w t): Fx^2 w_n / K
        d["power_amplitude_kW"] = Fx**2*2*np.pi/T_FREE/(-K[0])
        num[r] = d
    q4 = L["r4"]
    num["r4"] = dict(loops="5-20", P_kW=q4["P"][q4["lap"] >= 5].mean())
    num["fits_R1_to_R3"] = dict(Pt_on_u=pooled(lambda r: (L[r]["u"], L[r]["Pt"])), dP_on_u=pooled(lambda r: (L[r]["u"], dP(r))),
                                dPr_on_Pt=pooled(lambda r: (L[r]["Pt"], dPs(r))), dP_on_Pt=pooled(lambda r: (L[r]["Pt"], dP(r))))
    num["loops"] = {r: {k: [round(float(x), 3) for x in v] for k, v in L[r].items()} for r in L}
    return num


def fig6(Fx, Pl):
    """Surge averaged over one loop time, and the power of the loops relative to the fixed base, against time."""
    ts, _ = crosswind("r1")
    pars = (ts, X_STATIC, X_HOVER, T_FREE, ZETA)
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 2.55))
    ax = axs[0]
    ax.plot(D["r1"]["t_s"], D["r1"]["platform_x_g_m"], color="#b9d2f1", lw=0.7)
    for r, _, col, _ in RUNS:
        t, m = slow(r)
        s = (t >= 300) & (t <= 820)
        ax.plot(t[s], m[s], color=col, lw=1.2)
    tt = np.arange(300, 821, 0.5)
    ax.plot(tt, step(tt, *pars), color="k", ls="--", lw=1.1)
    ax.set(xlim=(300, 820), ylim=(-4.4, 0.6), xlabel="Time (s)", ylabel="Platform surge (m)")
    ax = axs[1]
    fine = np.arange(300, 821, 0.1)
    xf = step(fine, *pars)
    tc = np.arange(ts + T_LOOP/2, 810, 0.5)
    u = (np.interp(tc + T_LOOP/2, fine, xf) - np.interp(tc - T_LOOP/2, fine, xf))/T_LOOP
    ax.axhline(0, color="k", lw=0.5)
    for r, _, col, mk in RUNS:
        s = L[r]["lap"] >= 2
        ax.plot(L[r]["t"][s], dP(r)[s], color=col, marker=mk, ms=3.6, lw=0.6)
    ax.plot(tc, Fx*u - Pl, color="k", ls="--", lw=1.1)
    ax.set(xlim=(300, 820), xlabel="Time (s)", ylabel=r"$\Delta P$ (kW)")
    h = [Line2D([], [], color=c, marker=m, ms=3.6, lw=1.2, label=l) for _, l, c, m in RUNS]
    h += [Line2D([], [], color="#b9d2f1", lw=1.2, label="R1, unfiltered"),
          Line2D([], [], color="k", ls="--", lw=1.1, label="Step response")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.955), ncol=5, columnspacing=1.2)
    S.layout(fig, axs, w_pad=2.0, letter_x=-0.13)
    S.save(fig, "fig06")


def fig7(Fx, Pl, FL):
    """Tether power, ground power and surge velocity of the loops, with the lines of the power balance."""
    fig, axs = plt.subplots(1, 3, figsize=(S.DOUBLE, 2.45))
    ug, pg, ul = np.array([-0.06, 0.06]), np.array([-5, 12]), np.array([-0.03, 0.03])
    axs[0].plot(ug, -Fx*ug + Pl, "k--", lw=1.0)
    axs[1].plot(pg, -pg, "k--", lw=1.0)
    for r, _, col, mk in RUNS:
        q = L[r]
        s, e = q["lap"] >= 5, (q["lap"] >= 2) & (q["lap"] < 5)
        axs[0].plot(q["u"][s], q["Pt"][s], ls="none", marker=mk, ms=4, color=col)
        axs[1].plot(q["Pt"][s], dP(r)[s], ls="none", marker=mk, ms=4, color=col)
        axs[1].plot(q["Pt"][e], dP(r)[e], ls="none", marker=mk, ms=4, mfc="none", mew=0.9, color=col)
    q = L["r1l"]
    s = q["lap"] >= 10
    axs[2].plot(ul, q["P"][s].mean() + FL*(ul - q["u"][s].mean()), "k--", lw=1.0)
    axs[2].plot(q["u"][s], q["P"][s], ls="none", marker="D", ms=3.8, color=S.C["red"])
    axs[0].set(xlabel=r"$u$ (m/s)", ylabel=r"$P_t$ (kW)", xlim=(-0.06, 0.06), xticks=[-0.04, 0, 0.04], ylim=(-4, 6),
               yticks=[-4, -2, 0, 2, 4, 6])
    axs[1].set(xlabel=r"$P_t$ (kW)", ylabel=r"$\Delta P$ (kW)", xlim=(-5, 12), ylim=(-12, 5), xticks=[-4, 0, 4, 8, 12],
               yticks=[-12, -8, -4, 0, 4])
    axs[2].set(xlabel=r"$u$ (m/s)", ylabel="$P$ (kW)", xlim=(-0.03, 0.03), xticks=[-0.02, 0, 0.02], ylim=(138, 145))
    h = [Line2D([], [], color=c, marker=m, ms=4, ls="none", label=l) for _, l, c, m in RUNS]
    h += [Line2D([], [], color=S.C["red"], marker="D", ms=3.8, ls="none", label="R1L land parameters"),
          Line2D([], [], color="k", ls="--", lw=1.0, label="Power balance")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.955), ncol=5, columnspacing=1.2, handletextpad=0.4)
    S.layout(fig, axs, w_pad=1.4, letter_x=-0.2)
    S.save(fig, "fig07")


def tables(num):
    print("\nTable 3\ncase  loops   Ts (s)  zeta   x (m)  Fx (kN)  V Fx (kW)  P (kW)  dP (kW)  Pt (kW)  amplitude (kW)")
    for r in ("r1", "r2", "r3", "r4", "r1l"):
        d = num[r]
        f = lambda k, n: f"{d[k]:.{n}f}" if k in d else "-"   # noqa: E731
        print(f"{r.upper():5s} {d['loops']:6s} {f('surge_period_s', 1):>7s} {f('damping_ratio', 2):>6s} "
              f"{f('mean_surge_m', 2):>7s} {f('Fx_kN', 1):>8s} {f('V_Fx_kW', 0):>10s} {f('P_kW', 2):>7s} {f('dP_kW', 2):>8s} "
              f"{f('Pt_kW', 2):>8s} {f('power_amplitude_kW', 2):>15s}")
    print("\nTable 4\nfit           slope            offset (kW)      r")
    rows = list(num["fits_R1_to_R3"].items()) + [("P_on_u, R1L", num["r1l"]["P_on_u"])]
    for k, d in rows:
        print(f"{k:12s} {d['slope']:7.2f} +- {d['slope_se']:5.2f} {d['offset']:8.2f} +- {d['offset_se']:.2f} {d['r']:7.2f}")


if __name__ == "__main__":
    S.apply()
    num = analyse()
    Fx, Pl = round(num["r1"]["Fx_kN"], 1), num["fits_R1_to_R3"]["Pt_on_u"]["offset"]
    fig6(Fx, Pl)
    fig7(Fx, Pl, num["r1l"]["Fx_kN"])
    (S.OUT/"results.json").write_text(json.dumps(S.plain(num), indent=1) + "\n")
    tables(num)
