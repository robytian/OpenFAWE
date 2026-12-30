"""Fonts, colours and small helpers shared by the figure scripts of this folder.

Times New Roman is used if it is installed; otherwise matplotlib falls back to a Times-like font, and the figures then
differ from the published ones only in the shape of the letters.
"""
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#000000"
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4",
     "green": "#008300", "violet": "#6250d6", "red": "#e34948", "grey": "#898781"}
SERIES = [C["blue"], C["orange"], C["aqua"], C["yellow"], C["magenta"], C["green"], C["violet"], C["red"]]

# flight-mode numbers of the M600 controller as they are written in the records
MODE_NAMES = {0: "PilotHover", 1: "Perched", 2: "HoverAscend", 3: "HoverPayOut", 4: "HoverFullLength",
              5: "HoverAccel", 6: "TransIn", 7: "CrosswindNormal", 8: "CrosswindPrepTransOut", 9: "HoverTransOut",
              10: "HoverReelIn", 11: "HoverDescend", 13: "HoverTransformGsUp", 14: "HoverTransformGsDown",
              15: "HoverPrepTransformGsUp", 16: "HoverPrepTransformGsDown"}

MM = 1/25.4
SINGLE = 90*MM
DOUBLE = 190*MM

FOLDER = Path(__file__).resolve().parents[1]
DATA = FOLDER/"data"
OUT = FOLDER/"out"


def apply():
    have = {f.name for f in mpl.font_manager.fontManager.ttflist}
    serif = [f for f in ("Times New Roman", "TeX Gyre Termes", "Liberation Serif", "Nimbus Roman", "STIXGeneral",
                         "DejaVu Serif") if f in have]
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": serif, "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "legend.labelcolor": INK, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.direction": "in",
        "ytick.direction": "in", "axes.grid": False, "lines.linewidth": 1.1, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.6, "figure.dpi": 150, "savefig.dpi": 600,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def layout(fig, axs, h_pad=1.6, w_pad=2.5, letter_x=-0.17):
    """Tight layout with a strip at the top for the panel letters, then the letters."""
    fig.tight_layout(h_pad=h_pad, w_pad=w_pad, rect=(0, 0, 1, 1 - 0.2/fig.get_figheight()))
    for i, ax in enumerate(np.ravel(axs)):
        ax.text(letter_x, 1.03, f"({chr(97 + i)})", transform=ax.transAxes, fontsize=10, fontweight="bold",
                va="bottom", ha="left")


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT/f"{stem}.png", dpi=400, metadata={"Software": None})
    plt.close(fig)
    print("wrote", (OUT/f"{stem}.pdf").relative_to(FOLDER))


def read_csv_gz(path):
    """A gzipped csv with a header row as a dict of numpy arrays (empty cells become nan)."""
    with gzip.open(path, "rt") as f:
        head = f.readline().strip().split(",")
        rows = [line.rstrip("\n").split(",") for line in f]
    out = {}
    for j, h in enumerate(head):
        col = [r[j] if j < len(r) else "" for r in rows]
        try:
            out[h] = np.array([float(c) if c != "" else np.nan for c in col])
        except ValueError:
            out[h] = np.array(col, dtype=object)
    return out


def psd(x, dt, seg_s=200.0):
    """One-sided Welch spectrum: Hann windows, half overlap, the mean of each segment removed."""
    x = np.asarray(x, float)
    n = min(int(round(seg_s/dt)), len(x))
    w = np.hanning(n)
    scale = dt/np.sum(w**2)
    acc, m = 0.0, 0
    for s in range(0, len(x) - n + 1, n//2):
        seg = x[s:s + n] - np.mean(x[s:s + n])
        p = np.abs(np.fft.rfft(seg*w))**2*scale
        p[1:-1] *= 2
        acc, m = acc + p, m + 1
    return np.fft.rfftfreq(n, dt), acc/m


def mode_spans(t, modes):
    """Spans in which the flight mode does not change: list of (start, end, mode number)."""
    out, start = [], 0
    for i in range(1, len(modes) + 1):
        if i == len(modes) or modes[i] != modes[start]:
            t1 = t[i] if i < len(t) else t[-1] + (t[-1] - t[-2])
            out.append((t[start], t1, int(modes[start])))
            start = i
    return out


def plain(v):
    """Numbers as JSON values with six significant digits."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [plain(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(f"{float(v):.6g}")
    if isinstance(v, np.integer):
        return int(v)
    return v
