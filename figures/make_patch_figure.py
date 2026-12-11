"""Appendix: patch-shaped holes in large axons at fine pixel sizes, default vs larger training patch.

    python3 figures/make_patch_figure.py   -> figures/fig_patch_holes.{pdf,png}

Panels from data/fine/panels/ (TEM1 test images, fold 0, built on the compute server by cmp_fine_p2x.py): each strip is
[image | manual | multi-resolution, 768x1152 patch | same data, 1536x2304 patch | where the two differ],
900x900 native pixels around the largest disagreement, shown at half size.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

plt.rcParams.update({"font.family": "serif", "font.size": 8})

HERE = Path(__file__).parent
P = HERE / "data" / "fine" / "panels"
ROWS = [("p2x_holes_1nm_mouse07_s8.png", "1 nm"), ("p2x_holes_132nm_mouse11_s4.png", "1.32 nm")]
COLS = ["Image", "Manual", "Patch 768×1152", "Patch 1536×2304", "Difference"]

fig, axes = plt.subplots(len(ROWS), 5, figsize=(7.2, 3.3), gridspec_kw=dict(wspace=0.03, hspace=0.06))
for i, (f, lab) in enumerate(ROWS):
    strip = np.array(Image.open(P / f).convert("RGB"))
    w = strip.shape[1] // 5
    for j in range(5):
        a = axes[i, j]
        a.imshow(strip[:, j * w:(j + 1) * w], interpolation="lanczos")
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        if i == 0:
            a.set_title(COLS[j], fontsize=8)
    axes[i, 0].set_ylabel(lab, fontsize=8)
fig.legend(handles=[Patch(color=(60 / 255, 200 / 255, 80 / 255), label="larger patch right"),
                    Patch(color=(240 / 255, 170 / 255, 40 / 255), label="default patch right"),
                    Patch(color=(150 / 255, 150 / 255, 150 / 255), label="both wrong")],
           loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_patch_holes.{ext}", dpi=300, bbox_inches="tight")
