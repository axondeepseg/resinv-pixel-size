#!/usr/bin/env python3
"""
Image figures for the ResInv manuscript (no plots, just what the data looks like).

  fig_resolution_teaser.png : one TEM1 field resampled to increasing pixel sizes, every panel
                              shown at the same physical size, with the estimated myelin
                              thickness in pixels. Makes the "what does the network see" point.
  fig_datasets.png          : TEM1 and TEM2 at their native pixel size, same physical field of
                              view, raw and with the manual axon / myelin masks.

Resampling matches evaluate_nnunet.py (bicubic, anti-aliasing when downsampling), so the
teaser shows exactly what the models are fed. Display uses nearest-neighbour so pixels stay
visible. Crop locations are picked automatically (densest myelin in a window) so the figure
is reproducible.

Usage:
    python make_image_figures.py --out-dir figures
"""

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image
from skimage.measure import perimeter
from skimage.transform import resize

Image.MAX_IMAGE_PIXELS = None

TEM1_DIR = Path(os.environ.get("RESINV_TEM1_DIR", "data/TEM1"))          # DANDI 001436
TEM2_DIR = Path(os.environ.get("RESINV_TEM2_ROI_DIR", "data/testset_TEM2"))  # TEM2 test regions
TEM1_IMG = "sub-nyuMouse07_sample-0001_TEM"          # TEM1 test subject
TEM2_IMG = "sub-366A_sample-0001_acq-roi_TEM"        # TEM2 held-out, WT, never trained on
TEM1_PX, TEM2_PX = 2.36, 4.93                        # nm, from the DANDI sidecars

TEASER_SIZES = [2.36, 4.93, 7, 10, 16, 30, 50]       # nm
TEASER_FOV_UM = 1.6
DATASET_FOV_UM = 2.9                                 # TEM2 ROIs are 600 px = 2.96 um


def load(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"))


def load_case(data_dir: Path, name: str, with_uaxon: bool = False):
    subject = name.split("_")[0]
    img = load(data_dir / subject / "micr" / f"{name}.png")
    lab = data_dir / "derivatives" / "labels" / subject / "micr"
    axon = load(lab / f"{name}_seg-axon-manual.png") > 0
    myelin = load(lab / f"{name}_seg-myelin-manual.png") > 0
    if not with_uaxon:
        return img, axon, myelin
    uaxon = load(lab / f"{name}_seg-uaxon-manual.png") > 0
    return img, axon, myelin, uaxon


def densest_window(myelin: np.ndarray, size: int) -> tuple[int, int]:
    """Top-left corner of the size x size window with the most myelin (coarse search)."""
    h, w = myelin.shape
    step = max(size // 4, 1)
    best, best_rc = -1.0, (0, 0)
    for r in range(0, h - size + 1, step):
        for c in range(0, w - size + 1, step):
            s = myelin[r:r + size, c:c + size].mean()
            if s > best:
                best, best_rc = s, (r, c)
    return best_rc


def resample(img: np.ndarray, native_nm: float, target_nm: float) -> np.ndarray:
    scale = native_nm / target_nm
    shape = (max(1, round(img.shape[0] * scale)), max(1, round(img.shape[1] * scale)))
    out = resize(img, shape, order=3, preserve_range=True, anti_aliasing=scale < 1)
    return np.clip(out, 0, 255).astype(np.uint8)


def myelin_thickness_nm(myelin: np.ndarray, px_nm: float) -> float:
    """Ring approximation: thickness ~ 2 * area / perimeter (perimeter counts both boundaries)."""
    return 2.0 * myelin.sum() / perimeter(myelin) * px_nm


def scale_bar(ax, n_px: float, label: str, img_h: int):
    y, x0 = img_h * 0.93, img_h * 0.10
    ax.plot([x0, x0 + n_px], [y, y], color="white", lw=3, solid_capstyle="butt")
    ax.text(x0 + n_px / 2, y - img_h * 0.04, label, color="white", ha="center",
            va="bottom", fontsize=6, fontweight="bold")


def teaser(out: Path):
    img, _, myelin = load_case(TEM1_DIR, TEM1_IMG)
    t_nm = myelin_thickness_nm(myelin, TEM1_PX)
    size = round(TEASER_FOV_UM * 1000 / TEM1_PX)
    r, c = densest_window(myelin, size)
    crop = img[r:r + size, c:c + size]
    print(f"teaser: {TEM1_IMG}, crop {size}px at ({r},{c}), mean myelin thickness ~{t_nm:.0f} nm")

    fig, axes = plt.subplots(1, len(TEASER_SIZES), figsize=(7.2, 1.55))
    for ax, nm in zip(axes, TEASER_SIZES):
        panel = crop if nm == TEM1_PX else resample(crop, TEM1_PX, nm)
        ax.imshow(panel, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{nm:g} nm" + ("\nnative" if nm == TEM1_PX else "\n"), fontsize=7, pad=2)
        ax.set_xlabel(f"myelin ~{t_nm / nm:.1f} px\n{panel.shape[1]} px wide", fontsize=6.5, labelpad=2)
        if nm == TEM1_PX:
            scale_bar(ax, 500 / TEM1_PX, "500 nm", panel.shape[0])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.20, wspace=0.05)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


COLORS = {"myelin": (0.25, 0.45, 1.0, 0.55), "axon": (0.95, 0.25, 0.25, 0.55),
          "uaxon": (1.0, 0.85, 0.1, 0.6)}


def overlay(ax, img, axon, myelin, uaxon=None):
    ax.imshow(img, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    lab = np.zeros(img.shape, dtype=float)
    lab[myelin] = 1; lab[axon] = 2
    if uaxon is not None:
        lab[uaxon] = 3
    cmap = ListedColormap([(0, 0, 0, 0), COLORS["myelin"], COLORS["axon"], COLORS["uaxon"]])
    ax.imshow(lab, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")


def datasets(out: Path):
    # TEM1 has axon + myelin labels; TEM2 also has unmyelinated axons (uaxon).
    cases = [("TEM1", TEM1_DIR, TEM1_IMG, TEM1_PX, "splenium, 2.36 nm", False),
             ("TEM2", TEM2_DIR, TEM2_IMG, TEM2_PX, "corpus callosum, 4.93 nm", True)]
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.95))
    for col, (name, d, img_name, px, desc, with_uaxon) in enumerate(cases):
        img, axon, myelin, *rest = load_case(d, img_name, with_uaxon)
        uaxon = rest[0] if rest else None
        size = min(round(DATASET_FOV_UM * 1000 / px), *img.shape)
        r, c = densest_window(myelin, size)
        sl = (slice(r, r + size), slice(c, c + size))
        print(f"datasets: {name} {img_name}, crop {size}px at ({r},{c})"
              + (f", uaxon {uaxon[sl].mean():.1%} of pixels" if uaxon is not None else ""))
        axes[0, col].imshow(img[sl], cmap="gray", interpolation="nearest", vmin=0, vmax=255)
        overlay(axes[1, col], img[sl], axon[sl], myelin[sl], None if uaxon is None else uaxon[sl])
        axes[0, col].set_title(f"{name}\n{desc}", fontsize=7.5, pad=3)
        scale_bar(axes[0, col], 1000 / px, "1 µm", size)
        for ax in axes[:, col]:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("image", fontsize=7.5)
    axes[1, 0].set_ylabel("manual masks", fontsize=7.5)
    handles = [matplotlib.patches.Patch(color=COLORS[k][:3], label=lbl) for k, lbl in
               [("axon", "axon"), ("myelin", "myelin"), ("uaxon", "unmyelinated axon (TEM2)")]]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6, frameon=False,
               handlelength=1.0, columnspacing=1.0)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.06, wspace=0.04, hspace=0.04)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    teaser(args.out_dir / "fig_resolution_teaser.png")
    datasets(args.out_dir / "fig_datasets.png")
