"""Common style for the figures of OpenFAWE-I (matches paper 1: serif text, thin marks, no titles).

Rules: no wording inside a figure except axis labels, legends, colour bars and panel
letters; everything else goes into the caption. Visualisations draw the whole airframe.
Palette: the validated categorical order of the dataviz skill (light mode).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"

C = {  # categorical slots, fixed order
    "blue": "#2a78d6",
    "orange": "#eb6834",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "magenta": "#e87ba4",
    "green": "#008300",
    "violet": "#6250d6",
    "red": "#e34948",
}
SERIES = [C["blue"], C["orange"], C["aqua"], C["yellow"], C["magenta"], C["green"], C["violet"], C["red"]]

# Flight-phase groups of a TurnKey flight (Makani flight modes), with light tints for bands.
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
PHASE_COLOR = {
    "Perch": "#8f8d87",
    "Ascent and pay-out": C["blue"],
    "Transition in": C["yellow"],
    "Crosswind": C["aqua"],
    "Transition out": C["magenta"],
    "Reel-in and descent": C["violet"],
}

MM = 1 / 25.4
SINGLE = 90 * MM     # Elsevier single column
ONEHALF = 140 * MM
DOUBLE = 190 * MM    # Elsevier double column


def mode_to_phase(mode):
    for name, modes in PHASES:
        if mode in modes:
            return name
    return None


def apply():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.3,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def panel_letter(ax, letter, x=-0.14, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="bottom", ha="left", color=INK)


def save(fig, path_stem):
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=400)
    plt.close(fig)
