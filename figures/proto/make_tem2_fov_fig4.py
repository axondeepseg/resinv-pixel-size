"""Fig. 4 prototype for the TEM2 restructure: the 8 large release images, whole (dotted) vs cut into tiles with the
field of view of a TEM1 image (1801 x 1094 px at 4.93 nm, solid), three methods. Fold 0 only for now (tiles at
4.93-21.3 nm); the final version is five-fold over the full TEM2 grid.

    python3 figures/proto/make_tem2_fov_fig4.py -> figures/proto/fig_tem2_fov_fig4.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG))
import make_conference_figures as mcf  # noqa: E402
from style import GRID, MUTED, STYLE  # noqa: E402

D = FIG / "data"


def curve(d):
    nm = (d.pixel_size_um * 1000).round(2)
    return ((d.dice_axon_native + d.dice_myelin_native) / 2).groupby(nm).mean()


fig, ax = plt.subplots(figsize=(3.6, 2.7), constrained_layout=True)
for model, key, label in (("control", "control", "Single-resolution"), ("control_canonical", "canonical", "Canonical resampling"),
                          ("multires_fine", "multires_fine", "Multi-resolution")):
    st = STYLE[key]
    tiles = curve(pd.read_csv(D / "size_tests" / f"tem2tilesfov_{model}_f0.csv"))
    full = pd.read_csv(D / "tem2release" / f"{model}_f0.csv")
    whole = curve(full[~full.image.str.contains("acq-roi")])
    ax.plot(tiles.index, tiles.values, color=st["color"], ls="-", marker=st["marker"], ms=3, lw=1.3, label=label)
    ax.plot(whole.index, whole.values, color=st["color"], ls=":", marker=st["marker"], ms=3, lw=1.1, mfc="white", alpha=0.9)
ax.axvline(4.93, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
ax.text(4.93 / 1.05, 0.04, "native", fontsize=6.5, color=MUTED, va="bottom", ha="right")
mcf.log_axis(ax, 2.2, 23, [2.36, 4.93, 10, 21.3])
ax.set_ylim(0.0, 1.0); ax.set_xlabel("Test pixel size (nm)"); ax.set_ylabel("Mean Dice")
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
h, l = ax.get_legend_handles_labels()
h += [plt.Line2D([], [], color=MUTED, ls="-", lw=1.3), plt.Line2D([], [], color=MUTED, ls=":", lw=1.1, marker="o", ms=3, mfc="white")]
l += ["TEM1-sized tiles (64)", "whole images (8)"]
ax.legend(h, l, loc="lower left", fontsize=5.6, handlelength=2.4, bbox_to_anchor=(0.0, 0.06))
for ext in ("pdf", "png"):
    fig.savefig(FIG / "proto" / f"fig_tem2_fov_fig4.{ext}", dpi=300)
print("saved")
