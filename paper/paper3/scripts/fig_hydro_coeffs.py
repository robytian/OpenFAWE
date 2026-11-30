"""Frequency-domain coefficients of the OC3 spar: OpenFAWE's Nemoh pipeline (m3s mesh, receipt
OF-0011 rev. 6 add. 28) against the WAMIT files of the OpenFAST r-test. Dimensional, rho = 1025."""
import numpy as np, matplotlib.pyplot as plt, os
import figstyle as fs
fs.apply()
D = os.path.join(os.path.dirname(__file__), "..", "data")
RHO, G = 1025.0, 9.80665

def read1(path):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) < 5: continue
        per, i, j, a, b = float(p[0]), int(p[1]), int(p[2]), float(p[3]), float(p[4])
        if per <= 0: continue
        out.setdefault((i, j), []).append((2 * np.pi / per, a, b))
    return {k: np.array(sorted(v)) for k, v in out.items()}

def read3(path, beta=0.0):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) < 7: continue
        per, b, i, mod = float(p[0]), float(p[1]), int(p[2]), float(p[3])
        if per <= 0 or abs(b - beta) > 1e-6: continue
        out.setdefault(i, []).append((2 * np.pi / per, mod))
    return {k: np.array(sorted(v)) for k, v in out.items()}

W1, N1 = read1(os.path.join(D, "WAMIT_Spar.1")), read1(os.path.join(D, "OC3Nemoh.1"))
W3, N3 = read3(os.path.join(D, "WAMIT_Spar.3")), read3(os.path.join(D, "OC3Nemoh.3"))
k_of = {1: 3, 3: 3, 5: 5}           # L^k for A_ii (L = 1)
panels = [("A", 1, r"$A_{11}$ (10$^6$ kg)", 1e-6), ("A", 3, r"$A_{33}$ (10$^5$ kg)", 1e-5),
          ("A", 5, r"$A_{55}$ (10$^{10}$ kg m$^2$)", 1e-10),
          ("B", 1, r"$B_{11}$ (10$^5$ N s m$^{-1}$)", 1e-5), ("B", 3, r"$B_{33}$ (10$^3$ N s m$^{-1}$)", 1e-3),
          ("B", 5, r"$B_{55}$ (10$^{8}$ N m s)", 1e-8),
          ("X", 1, r"$|X_1|$ (10$^5$ N m$^{-1}$)", 1e-5), ("X", 3, r"$|X_3|$ (10$^5$ N m$^{-1}$)", 1e-5),
          ("X", 5, r"$|X_5|$ (10$^7$ N)", 1e-7)]
fig, axs = plt.subplots(3, 3, figsize=(fs.DOUBLE, 0.62 * fs.DOUBLE), sharex=True)
for ax, (kind, i, lab, sc), let in zip(axs.flat, panels, "abcdefghi"):
    for src, col, mk, name in [(W1 if kind != "X" else W3, fs.INK2, "o", "WAMIT (OpenFAST r-test)"),
                               (N1 if kind != "X" else N3, fs.C["blue"], None, "Nemoh, OpenFAWE pipeline")]:
        if kind == "X":
            w, m = src[i][:, 0], src[i][:, 1]; y = m * RHO * G
        else:
            arr = src[(i, i)]; w = arr[:, 0]
            y = arr[:, 1] * RHO if kind == "A" else arr[:, 2] * RHO * w
        sel = (w >= 0.05) & (w <= 4.0)
        if mk:
            ax.plot(w[sel][::2], y[sel][::2] * sc, ls="none", marker=mk, ms=3.2, mfc="none", mec=col, mew=0.8, label=name)
        else:
            ax.plot(w[sel], y[sel] * sc, color=col, lw=1.3, label=name)
    ax.set_ylabel(lab); fs.panel_letter(ax, let, x=-0.30)
    ax.set_xlim(0, 4.0)
for ax in axs[-1]: ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=1.6, h_pad=0.8)
fs.save(fig, os.path.join(os.path.dirname(__file__), "..", "out", "fig_hydro_coeffs"))
