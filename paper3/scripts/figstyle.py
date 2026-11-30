"""Common style for the OE paper figures (same rules as papers 1 and 2).

Owner's rules: no wording inside a figure except axis labels, legends, colour bars and panel
letters; everything else goes into the caption; legends never overlap the plots.
Palette: the validated categorical order of the dataviz skill (light mode), as in paper 2.
Owner 11-26 15:39: axes frames, ticks and all text in black (v26).
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

INK = "#000000"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#ffffff"

C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948"}
SERIES = [C["blue"], C["orange"], C["aqua"], C["yellow"], C["magenta"], C["green"], C["violet"], C["red"]]

PHASES = [
    ("Perch", ["PilotHover", "Perched"]),
    ("Ascent and pay-out", ["HoverAscend", "HoverPayOut", "HoverPrepTransformGsUp",
                            "HoverTransformGsUp", "HoverFullLength"]),
    ("Transition in", ["HoverAccel", "TransIn"]),
    ("Crosswind", ["CrosswindNormal", "CrosswindPrepTransOut"]),
    ("Transition out", ["HoverTransOut"]),
    ("Reel-in and descent", ["HoverPrepTransformGsDown", "HoverTransformGsDown", "HoverReelIn",
                             "HoverDescend"]),
]
MODES = [m for _, ms in PHASES for m in ms]

MM = 1 / 25.4
SINGLE = 90 * MM
ONEHALF = 140 * MM
DOUBLE = 190 * MM


def apply():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "legend.labelcolor": INK, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.direction": "in", "ytick.direction": "in", "axes.grid": False,
        "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.3,
        "lines.solid_capstyle": "round", "legend.frameon": False, "legend.handlelength": 1.6,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def panel_letter(ax, letter, x=-0.16, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="bottom", ha="left", color=INK)


def save(fig, path_stem):
    Path(path_stem).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=400)
    plt.close(fig)
