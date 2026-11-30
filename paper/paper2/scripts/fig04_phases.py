"""Fig. 4: one TurnKey flight in six phases (renders by render_phases.py). Panel letters and the wind symbol
only; all wording in the caption."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"


def main():
    fs.apply()
    meta = json.loads((OUT / "render_phases.json").read_text(encoding="utf-8"))
    imgs = [plt.imread(OUT / f"render_phase_{k}.png") for k in range(1, 7)]
    h, w = imgs[0].shape[:2]
    fig, axs = plt.subplots(2, 3, figsize=(fs.DOUBLE, fs.DOUBLE * 2 * h / (3 * w) * 1.02))
    for k, ax in enumerate(axs.ravel()):
        ax.imshow(imgs[k], interpolation="lanczos")
        ax.set_axis_off()
        ax.text(0.02, 0.98, f"({'abcdef'[k]})", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        if k == 0:
            wx, wy = meta["panels"][k]["wind_label"]
            ax.text(wx, wy - 18, r"$\mathbf{U}_\infty$", ha="center", va="bottom", fontsize=11, color=fs.INK)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.01, hspace=0.01)
    fs.save(fig, str(OUT / "fig04_phases"))


if __name__ == "__main__":
    main()
