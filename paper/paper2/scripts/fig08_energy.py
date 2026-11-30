"""Fig. 9: electrical energy of one whole flight at 10 m/s, vortex-method flight (B'-6) with the
table-based flight (E4) as reference, replacing fig09_energy.py (which showed E4 with the two shear cases).

(a) ground energy int V_g I dt of each flight mode (positive = delivered to the ground), both flights.
    Data: data/s8-bp6/s8-modes.json (OF-0010 revision 24 S8, field 'ground_energy_J' of 'vortex' and 'tables').
(b) mean power in CrosswindNormal from the rotor shaft to the ground: aerodynamic shaft power, motor and conduction
    losses, tether conductor loss, ground power, both flights.
    Data: data/cycle/cycle-vortex-10ms.json, 'crosswind_mean_kW' (revision 25 addendum 6), [vortex, tables].
Nothing is recomputed.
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
OUT = ROOT / "out"
MODES = ROOT / "data/s8-bp6/s8-modes.json"
CHAIN = ROOT / "data/cycle/cycle-vortex-10ms.json"
GREY = "#8f8d86"


def main():
    fs.apply()
    d = json.loads(MODES.read_text(encoding="utf-8"))
    names = [r["mode"] for r in d["tables"]]
    assert names == [r["mode"] for r in d["vortex"]] and len(names) == 16
    eT = np.array([r["ground_energy_J"] for r in d["tables"]]) / 1e6
    eV = np.array([r["ground_energy_J"] for r in d["vortex"]]) / 1e6
    ch = json.loads(CHAIN.read_text(encoding="utf-8"))["crosswind_mean_kW"]

    fig = plt.figure(figsize=(fs.DOUBLE, 0.50 * fs.DOUBLE))
    ax = fig.add_axes([0.075, 0.13, 0.50, 0.83])
    y = np.arange(16)[::-1]
    w = 0.38
    ax.barh(y + w / 2, eV, height=w * 0.92, color=fs.C["blue"], lw=0, label="vortex-method flight")
    ax.barh(y - w / 2, eT, height=w * 0.92, color=GREY, lw=0, label="table-based flight")
    ax.axvline(0, color=fs.INK2, lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([str(i + 1) for i in range(16)])
    ax.set_ylabel("flight mode")
    ax.set_xlabel(r"$E_g$ (MJ)")
    ax.set_ylim(-0.6, 15.6)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    fs.panel_letter(ax, "a", x=-0.12, y=1.0)

    bx = fig.add_axes([0.665, 0.20, 0.325, 0.76])
    keys = [("aero_shaft", r"$P_\mathrm{shaft}$"), ("motor_and_conduction_losses", "motor and\nconduction loss"),
            ("tether_loss", "tether\nloss"), ("ground", r"$P_g$")]
    x = np.arange(len(keys))
    vV = [ch[k][0] for k, _ in keys]
    vT = [ch[k][1] for k, _ in keys]
    bx.bar(x - 0.19, vV, width=0.36, color=fs.C["blue"], lw=0)
    bx.bar(x + 0.19, vT, width=0.36, color=GREY, lw=0)
    bx.set_xticks(x)
    bx.set_xticklabels([lab for _, lab in keys], fontsize=8.5)
    bx.set_ylabel("mean power in CrosswindNormal (kW)")
    bx.set_ylim(0, 130)
    fs.panel_letter(bx, "b", x=-0.22, y=1.0)
    OUT.mkdir(exist_ok=True)
    fs.save(fig, str(OUT / "fig08_energy"))
    rec = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (MODES, CHAIN)}
    rec["net_MJ"] = dict(vortex=float(eV.sum()), tables=float(eT.sum()))
    (OUT / "fig08_energy.receipt.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
