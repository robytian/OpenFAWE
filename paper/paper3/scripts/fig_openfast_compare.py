"""Platform chain against OpenFAST itself (OC3 Hywind, platform DOFs only): RAOs and their
relative differences for O-2 (MoorDyn-F, WAMIT files), O-2C (MoorDyn-C, WAMIT files) and
O-2N (MoorDyn-C, OpenFAWE's Nemoh files; reference = OpenFAST with the same Nemoh files)."""
import json, os, numpy as np, matplotlib.pyplot as plt
import figstyle as fs
fs.apply()
D = os.path.join(os.path.dirname(__file__), "..", "data")
o2 = json.load(open(os.path.join(D, "o2.json")))
o2c = json.load(open(os.path.join(D, "o2c.json")))["judged"]
o2n = json.load(open(os.path.join(D, "o2n.json")))["judged"]
T = [10, 15, 20, 25, 30]
def get(src, dof, new):
    ref, ours = [], []
    for t in T:
        r = src["rao"][dof][f"waves-T{t}"]
        ref.append(r["rao_ref"] if new else r["rao_of"]); ours.append(r["rao"] if new else r["rao_ours"])
    return np.array(ref), np.array(ours)
chains = [("MoorDyn-F, WAMIT", o2, False, fs.C["blue"], "o"),
          ("MoorDyn-C, WAMIT", o2c, True, fs.C["orange"], "s"),
          ("MoorDyn-C, Nemoh", o2n, True, fs.C["aqua"], "^")]
dofs = [("surge", r"Surge RAO (m m$^{-1}$)", 1.0), ("heave", r"Heave RAO (m m$^{-1}$)", 1.0),
        ("pitch", r"Pitch RAO (deg m$^{-1}$)", 180 / np.pi)]
fig, axs = plt.subplots(2, 3, figsize=(fs.DOUBLE, 0.50 * fs.DOUBLE), sharex=True,
                        gridspec_kw={"height_ratios": [1.5, 1]})
for j, (dof, lab, sc) in enumerate(dofs):
    ax, axd = axs[0, j], axs[1, j]
    ref, _ = get(o2, dof, False)
    ax.plot(T, ref * sc, color=fs.INK2, lw=0.9, ls=(0, (3, 2)), marker="o", ms=5.5, mfc="white",
            mec=fs.INK2, mew=0.9, label="OpenFAST, WAMIT files", zorder=2)
    refn, _ = get(o2n, dof, True)
    ax.plot(T, refn * sc, color=fs.MUTED, lw=0.9, ls=(0, (1, 1.5)), marker="D", ms=5.0, mfc="white",
            mec=fs.MUTED, mew=0.9, label="OpenFAST, Nemoh files", zorder=2)
    for k, (name, src, new, col, mk) in enumerate(chains):
        r, o = get(src, dof, new)
        ax.plot(T, o * sc, ls="none", marker=mk, ms=3.0, color=col, label=f"OpenFAWE: {name}", zorder=3)
        axd.plot(np.array(T) + (k - 1) * 0.6, 100 * (o / r - 1), ls="none", marker=mk, ms=3.6, color=col)
    axd.axhline(0, color=fs.MUTED, lw=0.6)
    ax.set_ylabel(lab); axd.set_ylabel("Difference (%)")
    axd.set_xlabel("Wave period (s)"); axd.set_xticks(T)
    fs.panel_letter(ax, "abc"[j], x=-0.26); fs.panel_letter(axd, "def"[j], x=-0.26)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.4)
fig.tight_layout(w_pad=1.8, h_pad=0.6)
fs.save(fig, os.path.join(os.path.dirname(__file__), "..", "out", "fig_openfast_rao"))
# print the numbers used in the text
for name, src, new, *_ in chains:
    for dof, _, _ in dofs:
        r, o = get(src, dof, new); print(name, dof, np.round(100*(o/r-1), 3))
    for k, v in src["cases"].items():
        if "period_ref" in v or "period_of" in v:
            pr = v.get("period_ref", v.get("period_of")); po = v.get("period", v.get("period_ours"))
            print("  ", k, round(pr, 3), round(po, 3), round(100*v["period_rel"], 4), round(100*v["motion_rel"], 3), "fair", [round(100*x,3) for x in v["fairlead"]["rel"]])
