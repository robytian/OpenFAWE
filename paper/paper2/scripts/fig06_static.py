"""Fig. 6: static aerodynamics of the present lifting-surface model against Makani's low-incidence database.

Source: data/res/s1a-static.json (OF-0010 revision 17, S1a; commit b2ca0a85, tree clean): 40 m/s, rho 1.026,
zero sideslip, flaps and rates; our CL and CD of the lifting surfaces (one vortex system with the pylons, full-circle
sections, straight wake 2000 m), parasitic 0.075 added; database with its offsets (Makani simulator).
No wording inside the figure except axes, legend and panel letters.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/res/s1a-static.json"
OUT = ROOT / "out"


def main():
    fs.apply()
    raw = SRC.read_bytes()
    d = json.loads(raw)
    rows = d["rows"]
    a = np.array([r["alpha_deg"] for r in rows])
    cl = np.array([r["ours"]["CL"] for r in rows])
    cds = np.array([r["ours"]["CD_lifting_surfaces"] for r in rows])
    cdt = np.array([r["ours"]["CD_total"] for r in rows])
    ld = np.array([r["ours"]["lift_to_drag"] for r in rows])
    dcl = np.array([r["database"]["CL_with_offsets"] for r in rows])
    dcd = np.array([r["database"]["CD_with_offsets"] for r in rows])
    dld = np.array([r["database"]["lift_to_drag"] for r in rows])

    fig, axs = plt.subplots(1, 3, figsize=(fs.DOUBLE, 0.34 * fs.DOUBLE))
    ours = dict(color=fs.C["blue"], marker="s", ms=5, lw=1.3)
    db = dict(color=fs.C["orange"], marker="o", ms=5, lw=1.3)

    ax = axs[0]
    ax.plot(a, cl, label="vortex method", **ours)
    ax.plot(a, dcl, label="Makani database", **db)
    ax.set_xlabel(r"$\alpha$ ($^\circ$)")
    ax.set_ylabel(r"$C_L$")

    ax = axs[1]
    ax.plot(a, cds, color=fs.C["blue"], ls="--", marker="s", ms=4, mfc="white", lw=1.1, label="vortex method, lifting surfaces only")
    ax.plot(a, cdt, label="vortex method", **ours)
    ax.plot(a, dcd, label="Makani database", **db)
    ax.set_xlabel(r"$\alpha$ ($^\circ$)")
    ax.set_ylabel(r"$C_D$")
    ax.set_ylim(0, 0.28)

    ax = axs[2]
    ax.plot(a, ld, label="vortex method", **ours)
    ax.plot(a, dld, label="Makani database", **db)
    ax.set_xlabel(r"$\alpha$ ($^\circ$)")
    ax.set_ylabel(r"$L/D$")
    ax.set_ylim(9, 14)

    for ax, L in zip(axs, "abc"):
        ax.set_xticks(range(0, 7))
        fs.panel_letter(ax, L, x=-0.22)
    fig.tight_layout(w_pad=1.2)
    h, l = [], []
    for a_ in axs:
        for hh, ll in zip(*a_.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(l), frameon=False)
    OUT.mkdir(exist_ok=True)
    fs.save(fig, str(OUT / "fig06_static"))
    (OUT / "fig06_static.receipt.json").write_text(json.dumps(dict(
        source="openfawe-accel docs/tasks/OF-0010-platform20261022/results/s1a-static.json",
        sha256=hashlib.sha256(raw).hexdigest(), commit=d["provenance"]["git_commit"]), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
