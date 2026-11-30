"""Fig. 3: closure weights and full-circle section
data of the lifting-surface model, merged from figA2_weights.py (old Fig. 3) and fig03_polars.py (old Fig. 4).

(a) span-flow weight W^s(sigma_i) and (b) reverse-flow weight W^r(alpha^0_i) of Eq. (12), f = 0.05, phi = 0.2
    (src/aero/vsm.py 586-588, wing.py 263-281); the curves are the formulas, not results.
(c)-(f) section data of the five M600 airfoils at zero flap as used in the vortex-method modes, Eq. (13), built with
    the repository's own code at b1d96f3 (openfawe.aero.platform_sections.FlapTables: Makani XFOIL tables blended over
    0.1 rad into the NACA 0012 full-circle table outside [0, 25] deg on the wing and [-10, 10] deg on the tails and
    pylons; Makani analysis/aero/airfoil.py _AddPostStallData), read at flap 0. Markers: the XFOIL knots of the source
    tables. Bands: where the blend weight lies between 0 and 1.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parents[1] / "src"))
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
from openfawe.aero.platform_sections import FlapTables, STALL_DEG  # noqa: E402
from openfawe.aero.polars import load_makani_airfoil  # noqa: E402

DIR = str(ROOT.parents[1] / "cases/polars/makani") + "/"
OUT = ROOT / "out"
NAMES = [("oref", "outer wing"), ("ref", "inner wing"), ("f8", "horizontal tail"), ("approx_blade_rj8", "vertical tail"),
         ("mp6d", "pylons")]
COL = [fs.C["blue"], fs.C["aqua"], fs.C["orange"], fs.C["violet"], fs.C["magenta"]]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def main():
    fs.apply()
    fig = plt.figure(figsize=(fs.DOUBLE, 0.86 * fs.DOUBLE))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.34, 1.0], hspace=0.22, left=0.075, right=0.985, top=0.975,
                             bottom=0.115)
    gw = outer[0].subgridspec(1, 2, wspace=0.30)
    gp = outer[1].subgridspec(2, 2, width_ratios=[1.6, 1.0], hspace=0.12, wspace=0.22)

    # (a), (b) closure weights
    ax_a = fig.add_subplot(gw[0])
    ax_b = fig.add_subplot(gw[1])
    s = np.linspace(0, 0.2, 400)
    f = 0.05
    ax_a.plot(s, smooth((s - f) / f), color=fs.INK)
    ax_a.set_xlabel(r"$\sigma_i$", labelpad=1)
    ax_a.set_ylabel(r"$W^s$")
    ax_a.set_xlim(0, 0.2)
    ax_a.set_ylim(-0.05, 1.1)
    ax_a.set_yticks([0, 0.5, 1])
    ax_a.set_xticks([0, f, 2 * f, 0.2])
    ax_a.set_xticklabels(["0", r"$f$", r"$2f$", "0.2"])
    a = np.linspace(0, 180, 721)
    phi = 0.2
    ax_b.plot(a, smooth(1 + np.cos(np.radians(a)) / phi), color=fs.INK)
    ax_b.set_xlabel(r"$\alpha^0_i$ ($^\circ$)", labelpad=1)
    ax_b.set_ylabel(r"$W^r$")
    ax_b.set_xlim(0, 180)
    ax_b.set_ylim(-0.05, 1.1)
    ax_b.set_yticks([0, 0.5, 1])
    ax_b.set_xticks([0, 90, 180])
    ax_b.axvline(np.degrees(np.arccos(-phi)), color=fs.MUTED, lw=0.6, ls=(0, (2, 2)))

    # (c)-(f) section data
    axs = np.array([[fig.add_subplot(gp[r, c]) for c in range(2)] for r in range(2)])
    tables = FlapTables(DIR)
    receipt = {}
    for (name, label), col in zip(NAMES, COL):
        blend = tables.blended[name]
        cl, cd, _ = blend.lookup(blend.alpha_rad, 0.0)
        al = np.degrees(blend.alpha_rad)
        src = load_makani_airfoil(DIR + f"{name}.json")
        scl, scd, _ = src.lookup(src.alpha_rad, 0.0)
        sa = np.degrees(src.alpha_rad)
        for row, (y, sy) in enumerate([(cl, scl), (cd, scd)]):
            axs[row, 0].plot(al, y, color=col, lw=1.0, label=label)
            axs[row, 1].plot(al, y, color=col, lw=1.0)
            axs[row, 1].plot(sa, sy, "o", color=col, ms=1.8, mew=0)
        receipt[name] = dict(sha256=src.source_sha256, stall_deg=STALL_DEG[name])
    for row in range(2):
        axs[row, 0].set_xlim(-180, 180)
        axs[row, 0].set_xticks(np.arange(-180, 181, 60))
        axs[row, 1].set_xlim(-30, 40)
        for ax in axs[row]:
            ax.axhline(0, color=fs.AXIS, lw=0.5, zorder=0)
    w = np.degrees(0.1)
    for ax in axs[:, 1]:
        ax.axvspan(25, 25 + w, color=fs.C["blue"], alpha=0.10, lw=0)
        ax.axvspan(-w, 0, color=fs.C["blue"], alpha=0.10, lw=0)
        ax.axvspan(10, 10 + w, color=fs.MUTED, alpha=0.10, lw=0)
        ax.axvspan(-10 - w, -10, color=fs.MUTED, alpha=0.10, lw=0)
    axs[0, 0].set_ylabel(r"$C_l$")
    axs[1, 0].set_ylabel(r"$C_d$")
    axs[1, 0].set_xlabel(r"$\alpha$ ($^\circ$)")
    axs[1, 1].set_xlabel(r"$\alpha$ ($^\circ$)")
    axs[0, 0].set_xticklabels([])
    axs[0, 1].set_xticklabels([])
    axs[1, 1].set_ylim(-0.02, 0.6)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(l), frameon=False)
    fs.panel_letter(ax_a, "a", x=-0.17, y=1.0)
    fs.panel_letter(ax_b, "b", x=-0.17, y=1.0)
    for ax, letter in zip(axs.ravel(), "cdef"):
        fs.panel_letter(ax, letter, x=-0.12 if ax in axs[:, 0] else -0.18, y=1.0)
    OUT.mkdir(exist_ok=True)
    fs.save(fig, str(OUT / "fig03_sections"))
    json.dump(receipt, open(OUT / "fig03_sections.receipt.json", "w"), indent=1)


if __name__ == "__main__":
    main()
