"""Fig. 4 for the merged TEM2 set (all 31 annotated images, ten mice) with the new main model.

    python3 figures/proto/make_tem2_pooled_fig4.py [fold-list] -> figures/proto/fig_tem2_pooled.{png,pdf}

Solid: single-resolution, canonical resampling and the new main model (mosaic) on all 31 TEM2 images (21 test regions +
10 release images). Dotted: the previous multi-resolution model on the 8 large release images (the failure the fix
removes). Folds default to those available for every model (fold 0 tonight; five folds once the cluster runs are in).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG))
import make_conference_figures as mcf  # noqa: E402
from style import GRID, MUTED, STYLE  # noqa: E402

D = FIG / "data"
NEW = "#3a6fc4"
FOLDS = [int(f) for f in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0]


def files(model, fold):
    if model == "multires_fine_mosaic":
        return [D / "mosaic_runs" / f"tem2_{model}_f{fold}.csv", D / "mosaic_runs" / f"tem2release_{model}_f{fold}.csv"]
    return [D / "tem2" / f"{model}_f{fold}.csv", D / "tem2release" / f"{model}_f{fold}.csv"]


def curve(model, large_only=False):
    per = {}
    for f in FOLDS:
        d = pd.concat([pd.read_csv(p) for p in files(model, f)])
        if large_only:
            d = d[d.image.str.contains("tem2release") | ~d.image.str.contains("acq-roi")]
            d = d[~d.image.str.contains("acq-roi")]
        nm = (d.pixel_size_um * 1000).round(2)
        for k, v in ((d.dice_axon_native + d.dice_myelin_native) / 2).groupby(nm).mean().items():
            per.setdefault(k, []).append(v)
    xs = sorted(per)
    return np.array(xs), np.array([np.mean(per[x]) for x in xs]), np.array([np.std(per[x], ddof=1) if len(per[x]) > 1 else 0 for x in xs])


fig, ax = plt.subplots(figsize=(5.4, 2.8), constrained_layout=True)
for model, color, ls, mk, label, big in (
        ("control", STYLE["control"]["color"], "-", STYLE["control"]["marker"], "Single-resolution (all 31 images)", False),
        ("control_canonical", STYLE["canonical"]["color"], STYLE["canonical"]["ls"], STYLE["canonical"]["marker"], "Canonical resampling (all 31 images)", False),
        ("multires_fine_mosaic", STYLE["multires_fine"]["color"], "-", STYLE["multires_fine"]["marker"], "Multi-resolution (w/ mosaics, all 31 images)", False),
        ("multires_fine_nomosaic", STYLE["multires_fine"]["color"], ":", "o", "Multi-resolution (w/o mosaics, 8 large images)", True)):
    x, m, sd = curve(model, big)
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.12, lw=0)
    ax.plot(x, m, color=color, ls=ls, marker=mk, ms=3, lw=1.3, label=label, mfc="white" if ls == ":" else color)
ax.axvline(4.93, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
ax.text(4.93 / 1.05, 0.04, "native", fontsize=6.5, color=MUTED, va="bottom", ha="right")
mcf.log_axis(ax, 2.2, 23, [2.36, 4.93, 10, 21.3]); ax.set_ylim(0, 1)
ax.set_xlabel("Test pixel size (nm)"); ax.set_ylabel("Mean Dice")
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.legend(*ax.get_legend_handles_labels(), loc="outside right center", ncol=1, fontsize=6, handlelength=2.4, frameon=False)
for ext in ("pdf", "png"):
    fig.savefig(FIG / "proto" / f"fig_tem2_pooled_right.{ext}", dpi=300)
print("saved, folds", FOLDS)
