"""Table 6 as a figure: same images, small vs large inputs (fold 0, mean Dice of axon and myelin).
(a) TEM1: the 24 test images one by one (solid) vs stitched into 2 mosaics of 11286 x 9144 (dotted).
(b) TEM2 release: the 8 large images cut into 72 tiles of 600 px (solid) vs whole, 4675 px (dotted).

    python3 figures/proto/make_size_figure.py -> figures/fig_size_inputs.{pdf,png}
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
from style import GRID, INK, MUTED, STYLE  # noqa: E402

D = FIG / "data"
METHODS = [("multires_fine", "multires_fine"), ("control_canonical", "canonical"), ("control", "control")]


def curve(path, keep=None, sizes=None):
    d = pd.read_csv(path)
    if keep is not None:
        d = d[keep(d)]
    nm = (d.pixel_size_um * 1000).round(2)
    c = ((d.dice_axon_native + d.dice_myelin_native) / 2).groupby(nm).mean()
    return c.loc[[s for s in sizes if s in c.index]]


fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), constrained_layout=True, sharey=True)
panels = [
    (axes[0], "(a) TEM1: single images vs mosaics", [4.93, 7.0, 10.0, 16.0, 21.3],
     lambda m: (D / "tem1_per_image" / f"{m}_f0.csv", lambda d: ~d.image.str.contains("nyuMouse25")),
     lambda m: (D / "size_tests" / f"tem1mosaic_{m}_f0.csv", None), "single images", "mosaics"),
    (axes[1], "(b) TEM2 release: tiles vs full images", [4.93, 10.0, 16.0, 21.3],
     lambda m: (D / "size_tests" / f"tem2tiles_{m}_f0.csv", None),
     lambda m: (D / "tem2release" / f"{m}_f0.csv", lambda d: ~d.image.str.contains("acq-roi")), "tiles", "full images"),
]
for ax, title, sizes, small, large, lab_s, lab_l in panels:
    for m, key in METHODS:
        if ax is axes[0] and key == "canonical":  # panel (a): single- and multi-resolution only
            continue
        st = STYLE[key]
        for (path, keep), ls, mfc in ((small(m), "-", st["color"]), (large(m), ":", "white")):
            c = curve(path, keep, sizes)
            ax.plot(c.index, c.values, color=st["color"], ls=ls, marker=st["marker"], ms=3.2, lw=1.3, mfc=mfc)
    mcf.log_axis(ax, 4.4, 24, sizes)
    ax.set_ylim(0, 1); ax.set_xlabel("Test pixel size (nm)")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8, loc="left", color=INK)
axes[0].set_ylabel("Mean Dice")
h = [plt.Line2D([], [], color=STYLE[k]["color"], marker=STYLE[k]["marker"], ms=3.2, lw=1.3, label=STYLE[k]["label"])
     for _, k in METHODS]
small = plt.Line2D([], [], color=MUTED, ls="-", lw=1.3, label="small inputs (single images, tiles)")
large = plt.Line2D([], [], color=MUTED, ls=":", lw=1.3, label="large inputs (mosaics, full images)")
blank = plt.Line2D([], [], color="none", label=" ")
# legend fills column by column: methods on the first row, line styles on the second
fig.legend(handles=[h[0], small, h[1], large, h[2], blank], loc="outside lower center", ncol=3, fontsize=7,
           frameon=False)
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"fig_size_inputs.{ext}", dpi=300)
print("saved")
