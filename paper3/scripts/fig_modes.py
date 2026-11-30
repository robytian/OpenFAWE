"""Free-free elastic modes of the M600 structure (KiteFAST model, n = 4, rotor bodies;
OF-0012 add. 17 result 2, cases/structure/m600_modes_n4.npz). Undeformed in grey, mode in blue."""
import json, os, numpy as np, matplotlib.pyplot as plt
import figstyle as fs
fs.apply()
D = os.path.join(os.path.dirname(__file__), "..", "data")
z = np.load(os.path.join(D, "m600_modes_n4.npz"), allow_pickle=True)
tree = json.load(open(os.path.join(D, "m600_tree_n4.json")))
lab = list(z["labels"]); pos = z["positions"].copy()
idx = {l: i for i, l in enumerate(lab)}
edges = [(idx[l], idx[p]) for l, p in zip(tree["labels"], tree["parent"]) if p is not None]
def to_plot(p):  # MIP axes (x fwd, y starboard, z down) -> plot axes with z up
    return np.c_[p[:, 0], p[:, 1], -p[:, 2]]
P0 = to_plot(pos)
modes = [0, 2, 10, 11]
fig = plt.figure(figsize=(fs.DOUBLE, 0.62 * fs.DOUBLE))
gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 0.62], wspace=0.10, hspace=0.18)
for n, (m, let) in enumerate(zip(modes, "abcd")):
    ax = fig.add_subplot(gs[n // 2, n % 2], projection="3d")
    u = to_plot(z["translation"][m])
    s = 2.2 / np.abs(u).max()
    P1 = P0 + s * u
    for a, b in edges:
        ax.plot(*P0[[a, b]].T, color="#c9c7c0", lw=0.9)
        ax.plot(*P1[[a, b]].T, color=fs.C["blue"], lw=1.4)
    ax.view_init(elev=22, azim=-145)
    ax.set_proj_type("ortho")
    lo, hi = P0.min(0) - [1, 1, 2.6], P0.max(0) + [1, 1, 2.6]
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=1.18)
    ax.set_axis_off()
    ax.text2D(0.02, 0.93, f"({let})", transform=ax.transAxes, fontsize=11, fontweight="bold")
f = z["frequency_hz"][:40]; zeta = z["zeta"][:40]
k = np.arange(1, 41)
ax = fig.add_subplot(gs[0, 2])
ax.plot(k, f, ls="none", marker="o", ms=3.4, color=fs.C["blue"])
ax.set_ylabel("Frequency (Hz)"); ax.set_ylim(0, 30); ax.set_xlim(0, 41); ax.tick_params(labelbottom=False)
ax.text(-0.36, 1.02, "(e)", transform=ax.transAxes, fontsize=11, fontweight="bold")
ax = fig.add_subplot(gs[1, 2])
ax.plot(k, zeta, ls="none", marker="s", ms=3.2, color=fs.C["orange"])
ax.set_xlabel("Mode number"); ax.set_ylabel(r"Damping ratio $\zeta_i$"); ax.set_ylim(0, 1.0); ax.set_xlim(0, 41)
ax.text(-0.36, 1.02, "(f)", transform=ax.transAxes, fontsize=11, fontweight="bold")
fs.save(fig, os.path.join(os.path.dirname(__file__), "..", "out", "fig_modes"))
print([round(z["frequency_hz"][m], 3) for m in modes], round(z["frequency_hz"][39], 2), round(zeta[0], 3), round(zeta[39], 3))
