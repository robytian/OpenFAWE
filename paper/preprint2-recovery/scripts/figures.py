"""Figures 2 to 8: recovery of the floating kite in extreme wind and sea states.

    python paper/preprint2-recovery/scripts/figures.py [2 3 4 5 6 7 8]
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as S

RETURN_S = 600.0          # return command in cases A and B
FLIGHTS = [("se3-w1", "Normal return"), ("a-eog", "EOG"), ("a-edc", "EDC"), ("a-ewsv", "EWS vertical"),
           ("a-ewsh", "EWS horizontal"), ("b-8-0", "ECD 8 m/s, 0 m/s"), ("b-8-2", "ECD 8 m/s, 2 m/s"),
           ("b-8-4", "ECD 8 m/s, 4 m/s"), ("b-10-0", "ECD 10 m/s, 0 m/s"), ("b-10-1", "ECD 10 m/s, 1 m/s"),
           ("b-10-2", "ECD 10 m/s, 2 m/s"), ("b-12-0", "ECD 12 m/s, 0 m/s")]
MODE_COL = {7: S.C["orange"], 8: S.C["red"], 9: S.C["magenta"], 16: S.C["yellow"], 14: S.C["violet"],
            10: S.C["aqua"], 11: S.C["blue"]}
RECOVERY_MODES = [8, 9, 16, 14, 10, 11]
QUANT = [("tension_anchor_N", 1e-3, "Anchor tension"), ("airspeed_m_s", 1.0, "Airspeed"),
         ("platform_offset_m", 1.0, "Platform offset"), ("platform_pitch_rad", 180/np.pi, "Pitch"),
         ("mooring_horizontal_force_N", 1e-3, "Mooring force")]
OUTCOME = json.loads((S.DATA/"outcomes.json").read_text())["runs"]
PEAK = json.loads((S.DATA/"peaks-after-return.json").read_text())["runs"]


def series(name):
    return S.read_csv_gz(S.DATA/"recovery"/f"{name}-every10.csv.gz")


def peak(run, q, scale=1.0):
    return abs(PEAK[run][q]["value"])*scale


def fig2():
    """Flight modes after the return command."""
    fig, ax = plt.subplots(figsize=(S.DOUBLE, 3.0))
    end = 0.0
    for i, (name, _) in enumerate(FLIGHTS):
        s = series(name)
        sel = s["t"] >= RETURN_S - 1e-9
        t = s["t"][sel] - RETURN_S
        y = len(FLIGHTS) - 1 - i
        for t0, t1, code in S.mode_spans(t, s["mode"][sel]):
            ax.broken_barh([(t0, t1 - t0)], (y - 0.36, 0.72), facecolors=MODE_COL[code], edgecolor="none")
        end = max(end, float(t[-1]))
    ax.set_yticks(range(len(FLIGHTS)))
    ax.set_yticklabels([l for _, l in FLIGHTS][::-1])
    ax.set_xlabel("Time after the return command (s)")
    ax.set_xlim(0, end)
    ax.set_ylim(-0.6, len(FLIGHTS) - 0.4)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [Patch(facecolor=MODE_COL[c], label=S.MODE_NAMES[c]) for c in RECOVERY_MODES]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, columnspacing=1.0, handlelength=1.2)
    S.save(fig, "fig02")


def fig3():
    """Peaks after the return command over those of the reference flight.

    The reference has the same controller and wind speed: the normal return for case A, the flight without a gust for
    case B."""
    rows = [("a-eog", "se3-w1"), ("a-edc", "se3-w1"), ("a-ewsv", "se3-w1"), ("a-ewsh", "se3-w1"), ("b-8-2", "b-8-0"),
            ("b-8-4", "b-8-0"), ("b-10-1", "b-10-0"), ("b-10-2", "b-10-0")]
    m = np.array([[peak(n, q)/peak(ref, q) for q, _, _ in QUANT] for n, ref in rows])
    fig, ax = plt.subplots(figsize=(S.SINGLE*1.25, 2.8))
    im = ax.imshow(m, cmap="RdBu_r", aspect="auto",
                   norm=TwoSlopeNorm(vmin=min(0.8, float(m.min())), vcenter=1.0, vmax=float(m.max())))
    ax.set_xticks(range(len(QUANT)))
    ax.set_xticklabels([l for _, _, l in QUANT], rotation=35, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([dict(FLIGHTS)[n] for n, _ in rows])
    ax.axhline(3.5, color="k", lw=0.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03).set_label("Peak after the return command / reference")
    S.save(fig, "fig03")


def fig4():
    """Anchor tension and horizontal mooring force in each recovery mode (boxes: quartiles, whiskers: 5 to 95 %)."""
    runs = [("se3-w1", "Normal return", "k"), ("a-edc", "EDC", S.C["orange"]),
            ("b-10-0", "ECD 10 m/s, 0 m/s", S.C["blue"]), ("b-10-2", "ECD 10 m/s, 2 m/s", S.C["red"])]
    fig, axs = plt.subplots(2, 1, figsize=(S.DOUBLE, 4.4))
    for j, (name, _, col) in enumerate(runs):
        s = series(name)
        sel = s["t"] >= RETURN_S - 1e-9
        mode = s["mode"][sel]
        for ax, v in zip(axs, (s["T_anchor"][sel]/1e3, np.hypot(s["Fmx"][sel], s["Fmy"][sel])/1e3)):
            ax.boxplot([v[mode == c] for c in RECOVERY_MODES], positions=np.arange(6) + (j - 1.5)*0.21, widths=0.17,
                       whis=(5, 95), showfliers=False, patch_artist=True, medianprops=dict(color="k", lw=0.8),
                       whiskerprops=dict(color=col, lw=0.8), capprops=dict(color=col, lw=0.8),
                       boxprops=dict(edgecolor=col, facecolor="white", lw=0.8))
    axs[0].set_yscale("log")
    for ax, lab in zip(axs, ["Anchor tension (kN)", "Horizontal mooring force (kN)"]):
        ax.set_xticks(range(6))
        ax.set_xticklabels(["CrosswindPrep-\nTransOut", "HoverTransOut", "HoverPrep-\nTransformGsDown",
                            "HoverTransform-\nGsDown", "HoverReelIn", "HoverDescend"])
        ax.set_ylabel(lab)
    h = [Patch(facecolor="white", edgecolor=c, label=l) for _, l, c in runs]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    S.layout(fig, axs, h_pad=1.2, letter_x=-0.09)
    S.save(fig, "fig04")


def fig5():
    """Peaks after the return command against the gust amplitude, seated recoveries of case B."""
    fig, axs = plt.subplots(2, 2, figsize=(S.DOUBLE, 4.2))
    q4 = [QUANT[0] + ("kN",), QUANT[1] + ("m/s",), QUANT[2] + ("m",), QUANT[4] + ("kN",)]
    for ws, col in ((8, S.C["blue"]), (10, S.C["orange"]), (12, S.C["aqua"])):
        vs = [v for v in range(6) if OUTCOME.get(f"b-{ws}-{v}", {}).get("recovered")]
        for ax, (q, sc, _, _) in zip(axs.ravel(), q4):
            ax.plot(vs, [peak(f"b-{ws}-{v}", q, sc) for v in vs], color=col, marker="o", ms=4, label=f"{ws} m/s")
    for ax, (_, _, lab, unit) in zip(axs.ravel(), q4):
        ax.set_xlabel("ECD gust amplitude $V_{cg}$ (m/s)")
        ax.set_ylabel(f"{lab} ({unit})")
        ax.set_xticks(range(0, 5))
        ax.set_xlim(-0.3, 4.3)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    S.layout(fig, axs, w_pad=2.0)
    S.save(fig, "fig05")


def fig6():
    """The same recoveries with the vortex method and with the coefficient tables (case V)."""
    events = [("10-2", "ECD 10 m/s, 2 m/s"), ("10-1", "ECD 10 m/s, 1 m/s"), ("8-4", "ECD 8 m/s, 4 m/s")]
    ret = 445.0
    fig, axs = plt.subplots(2, 2, figsize=(S.DOUBLE, 4.2))
    for ax, (e, _) in zip(axs.ravel(), events):
        for kind, col, name in (("t", S.C["blue"], "Tables"), ("v", S.C["orange"], "Vortex method")):
            s = series(f"c2r2-{kind}-{e}")
            sel = (s["t"] >= ret - 10) & (s["t"] <= ret + 80)
            ax.plot(s["t"][sel] - ret, s["T_anchor"][sel]/1e3, color=col, lw=0.8, label=name)
        ax.set_xlabel("Time after the return command (s)")
        ax.set_ylabel("Anchor tension (kN)")
        ax.set_xlim(-10, 80)
    ax, x, w = axs[1, 1], np.arange(len(QUANT)), 0.26
    for j, (e, lab) in enumerate(events):
        rel = [100*(peak(f"c2r2-v-{e}", q)/peak(f"c2r2-t-{e}", q) - 1) for q, _, _ in QUANT]
        ax.bar(x + (j - 1)*w, rel, width=w*0.92, color=S.SERIES[j + 2], label=lab)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Tension", "Airspeed", "Offset", "Pitch", "Mooring"])
    ax.set_ylabel("Vortex against tables (%)")
    h, l = axs[0, 0].get_legend_handles_labels()
    h2, l2 = ax.get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, columnspacing=1.0)
    S.layout(fig, axs, w_pad=2.0)
    S.save(fig, "fig06")


def fig7():
    """Recoveries in extreme turbulence with the original controller and with the variant hw (case T)."""
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 2.9))
    rows = []
    for ctl, lab in (("makani", "Makani controller"), ("hw", "Variant hw")):
        for seed in (1, 2):
            for k in (60000, 60700, 61400):
                run = f"etm-{ctl}-{k}-w{seed}"
                if run in OUTCOME:
                    rows.append((f"{lab}, {k/100:.0f} s, seed {seed}", run, ctl))
    for i, (_, run, ctl) in enumerate(rows):
        o, y = OUTCOME[run], len(rows) - 1 - i
        t1 = o["to_hover_trans_out_s"]
        axs[0].barh(y, t1, color=S.C["blue"], height=0.7)
        axs[0].barh(y, o["recovery_s"] - t1, left=t1, color=S.C["aqua" if o["recovered"] else "orange"], height=0.7)
        axs[1].plot(PEAK[run]["platform_offset_m"]["value"], PEAK[run]["tension_anchor_N"]["value"]/1e3, ls="none",
                    marker="o" if ctl == "makani" else "s", ms=5, mfc=S.C["aqua"] if o["recovered"] else "white",
                    mec=S.C["blue" if ctl == "makani" else "violet"])
    axs[0].set_yticks(range(len(rows)))
    axs[0].set_yticklabels([r[0] for r in rows][::-1])
    axs[0].set_xlabel("Time after the return command (s)")
    axs[0].tick_params(axis="y", length=0)
    axs[1].set_xlabel("Largest platform offset after return (m)")
    axs[1].set_ylabel("Largest anchor tension after return (kN)")
    dot = lambda mk, mec, mfc, lab: Line2D([], [], ls="none", marker=mk, mec=mec, mfc=mfc, label=lab)   # noqa: E731
    h = [Patch(facecolor=S.C["blue"], label="Return command to HoverTransOut"),
         Patch(facecolor=S.C["aqua"], label="HoverTransOut to seated"),
         Patch(facecolor=S.C["orange"], label="HoverTransOut onwards, not seated"),
         dot("o", S.C["blue"], "white", "Makani controller"), dot("s", S.C["violet"], "white", "Variant hw"),
         dot("o", "k", S.C["aqua"], "Seated")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0)
    S.layout(fig, axs, w_pad=2.0, letter_x=-0.45)
    S.save(fig, "fig07")


def fig8():
    """Exceedance probability of lock force, mooring force and platform offset with the kite locked (case C)."""
    runs = [("c-ewm-w1", "EWM, wave realisation 1", S.C["red"]), ("c-ewm-w2", "EWM, wave realisation 2", S.C["orange"]),
            ("c-nwp-w1", "NWP, wave realisation 1", S.C["blue"])]
    fig, axs = plt.subplots(1, 3, figsize=(S.DOUBLE, 2.5))
    for name, lab, col in runs:
        s, deck = series(name), series(f"{name}-deck")
        # platform offset: horizontal displacement of the deck point under the ground station
        for ax, v in zip(axs, (s["lock_F"]/1e3, np.hypot(s["Fmx"], s["Fmy"])/1e3, np.hypot(deck["dx"], deck["dy"]))):
            v = np.sort(v[np.isfinite(v)])[::-1]
            ax.semilogy(v, np.arange(1, len(v) + 1)/len(v), color=col, label=lab)
    for ax, lab in zip(axs, ["Lock force (kN)", "Horizontal mooring force (kN)", "Platform offset (m)"]):
        ax.set_xlabel(lab)
        ax.set_ylabel("Exceedance probability")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    S.layout(fig, axs, w_pad=1.5, letter_x=-0.3)
    S.save(fig, "fig08")


if __name__ == "__main__":
    S.apply()
    for w in sys.argv[1:] or "2345678":
        globals()[f"fig{w}"]()
