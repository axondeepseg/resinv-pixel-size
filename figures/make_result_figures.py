"""Image figures of the paper built from model predictions (colours from style.py).

    uv run --no-project --with matplotlib,scikit-image,pillow python figures/make_result_figures.py

fig_teaser_masks.pdf   Fig. 1: one TEM1 test field at five pixel sizes (top), and the masks predicted
                       by the single- and multi-resolution models (fold 0) at each size.
fig_failure_modes.pdf  errors of both models on the native ground-truth grid, as the Dice scores
                       them: correct, missed and extra pixels per class.
fig_teaser_three.pdf   conference Fig. 1: the same field at 2.36 to 28.3 nm, single- and multi-resolution.
fig_tem2_native.pdf    one TEM2 image at its native 4.93 nm: image, manual masks, three methods.

Inputs come from figures/_cache/ (fetched from the compute server, git-ignored); see make_concept_figures.py,
whose loading and resampling helpers are reused so the panels match the prototypes exactly.
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import make_concept_figures as mcf  # noqa: E402
import style  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from skimage.transform import resize  # noqa: E402

rgb = lambda c: np.array(matplotlib.colors.to_rgb(c))  # noqa: E731
AXON, MYELIN, BG = rgb(style.AXON), rgb(style.MYELIN), rgb(style.PANEL_BG)
SIZES = [2.36, 4.93, 7, 16, 28.3]
BOX = (0.3, 0.6, 2.6)  # x0, y0, side in um, on sub-nyuMouse11_sample-0007_TEM


def scale_bar(ax, um, nm_px, n_px, color="white"):
    """Scale bar of `um` micrometres in the bottom-right corner of a panel `n_px` pixels wide."""
    length = um * 1000 / nm_px
    x1 = n_px * 0.95; y = n_px * 0.93
    ax.plot([x1 - length, x1], [y, y], color=color, lw=2, solid_capstyle="butt")
    ax.text(x1 - length / 2, y - n_px * 0.03, f"{um:g} µm", color=color, fontsize=6.5, ha="center", va="bottom")


def mask_rgb(m):
    out = np.empty(m["axon"].shape + (3,)); out[:] = BG
    out[m["myelin"]] = MYELIN
    out[m["axon"]] = AXON
    return out


def teaser():
    img = mcf.test_image()
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.55), gridspec_kw=dict(wspace=0.04, hspace=0.05))
    for j, nm in enumerate(SIZES):
        gc = mcf.crop(img if nm == mcf.NATIVE_NM else mcf.resample(img, mcf.NATIVE_NM / nm), nm, BOX)
        axes[0, j].imshow(gc, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[0, j].set_title(f"{nm:g} nm", fontsize=8.5, color=style.INK, pad=2)
        if j == len(SIZES) - 1:
            scale_bar(axes[0, j], 1, nm, gc.shape[1])
        for i, model in enumerate(("control", "multires"), start=1):
            m = {k: mcf.crop(v, nm, BOX) for k, v in mcf.pred(model, nm).items()}
            axes[i, j].imshow(mask_rgb(m), interpolation="nearest")
            a, _ = mcf.image_dice(model, nm)
            axes[i, j].text(0.04, 0.05, f"{a:.2f}", transform=axes[i, j].transAxes, fontsize=7, color="white")
        for i in range(3):
            mcf.panel_off(axes[i, j])
    for i, lab in enumerate(("Image", "Single-resolution", "Multi-resolution")):
        axes[i, 0].set_ylabel(lab, fontsize=8.5, color=style.INK)
    fig.legend(handles=[Patch(color=AXON, label="axon"), Patch(color=MYELIN, label="myelin")], loc="lower center",
               ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.035))
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_teaser_masks.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


THREE_SIZES = [1, 2.36, 7, 16]
TEASER_MODELS = (("control", "Single-resolution\nmodel"), ("multires_fine", "Multi-resolution\nmodel"))
THREE_MODELS = (("control", "Single-resolution"), ("multires_fine", "Multi-resolution"),
                ("control_canonical", "Canonical resampling\n(uses pixel size)"))


ZOOM = (0.43, 0.58, 0.12)  # x0, y0, side as fractions of the panel: a myelin sheath edge, to show the pixel grid


def zoom_inset(ax, gc):
    """White box on the panel and the boxed region enlarged (nearest neighbour), floating over the top-right corner
    and overflowing the panel so that it reads as a zoom, not as part of the field."""
    from matplotlib.patches import Rectangle
    h, w = gc.shape
    x0, y0, s = int(ZOOM[0] * w), int(ZOOM[1] * h), max(int(ZOOM[2] * w), 1)
    ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), s, s, fill=False, ec="white", lw=1))
    ins = ax.inset_axes([0.55, 0.48, 0.56, 0.56])
    ins.imshow(gc[y0:y0 + s, x0:x0 + s], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(False)
    # border as an unclipped patch: spines get clipped where the inset overflows onto the next panel
    ins.add_patch(Rectangle((0, 0), 1, 1, transform=ins.transAxes, fill=False, ec="white", lw=1.4,
                            clip_on=False, zorder=5))
    ax.set_zorder(10 - ax.get_subplotspec().colspan.start)  # the overflow sits above the panel to the right


def teaser_three():
    """Conference Fig. 1: the teaser field, single- and multi-resolution models, 1 to 16 nm."""
    img = mcf.test_image()
    rows = 1 + len(TEASER_MODELS)
    fig, axes = plt.subplots(rows, len(THREE_SIZES), figsize=(6.0, 4.6), gridspec_kw=dict(wspace=0.04, hspace=0.05))
    for j, nm in enumerate(THREE_SIZES):
        gc = mcf.crop(img if nm == mcf.NATIVE_NM else mcf.resample(img, mcf.NATIVE_NM / nm), nm, BOX)
        axes[0, j].imshow(gc, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[0, j].set_title(f"{nm:g} nm/px" + (" (native)" if nm == mcf.NATIVE_NM else ""), fontsize=8.5, color=style.INK, pad=8)
        if j == 0:
            scale_bar(axes[0, j], 1, nm, gc.shape[1])
        zoom_inset(axes[0, j], gc)
        for i, (model, _) in enumerate(TEASER_MODELS, start=1):
            m = {k: mcf.crop(v, nm, BOX) for k, v in mcf.pred(model, nm).items()}
            axes[i, j].imshow(mask_rgb(m), interpolation="nearest")
            a, my = mcf.image_dice(model, nm)
            lab = f"Dice axon / myelin\n{a:.2f} / {my:.2f}" if (i, j) == (1, 0) else f"{a:.2f} / {my:.2f}"
            axes[i, j].text(0.04, 0.95, lab, transform=axes[i, j].transAxes, fontsize=7, color="white",
                            va="top", bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.55))
        for i in range(rows):
            mcf.panel_off(axes[i, j])
    for i, lab in enumerate(["Image"] + [lab for _, lab in TEASER_MODELS]):
        axes[i, 0].set_ylabel(lab, fontsize=8, color=style.INK)
    fig.legend(handles=[Patch(color=AXON, label="axon"), Patch(color=MYELIN, label="myelin")], loc="lower center",
               ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.02))
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_teaser_three.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


TEM2_IMGS = ["sub-366A_sample-0001_acq-roi_TEM",   # strongest single-resolution failure
             "sub-375_sample-0003_acq-roi_TEM"]    # a cleaner, more typical case
TEM2_NM = 4.93


def tem2_native():
    """TEM2 images at their native 4.93 nm, one row each: image, manual masks and the three methods."""
    d2 = mcf.CACHE / "data" / "TEM2"
    res = mcf.CACHE / "results_paper" / "tem2"
    fig, axes = plt.subplots(len(TEM2_IMGS), 5, figsize=(7.2, 1.75 * len(TEM2_IMGS)), gridspec_kw=dict(wspace=0.04, hspace=0.08))
    for r_i, (row, name_img) in enumerate(zip(axes, TEM2_IMGS)):
        sub = name_img.split("_")[0]
        img = mcf.gray(d2 / sub / "micr" / f"{name_img}.png")
        lab = d2 / "derivatives" / "labels" / sub / "micr"
        gt = {k: mcf.gray(lab / f"{name_img}_seg-{k}-manual.png") > 0 for k in ("axon", "myelin")}
        panels = [("Image", None), ("Manual masks", gt)]
        for model, name in THREE_MODELS:
            p = res / f"{model}_f0" / name_img / "predictions"
            m = {k: mcf.gray(p / f"{name_img}_px{TEM2_NM / 1000:.7g}um_seg-{k}.png") > 0 for k in ("axon", "myelin")}
            dice = next((float(r["dice_axon_native"]), float(r["dice_myelin_native"]))
                        for r in mcf.csv.DictReader(open(res / f"{model}_f0" / "results.csv"))
                        if r["image"] == name_img and abs(float(r["pixel_size_um"]) * 1000 - TEM2_NM) < 1e-3)
            panels.append((name, m, dice))
        for ax, panel in zip(row, panels):
            if panel[1] is None:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                scale_bar(ax, 0.5, TEM2_NM, img.shape[1])
            else:
                ax.imshow(mask_rgb(panel[1]), interpolation="nearest")
                if len(panel) == 3:
                    ax.text(0.04, 0.05, f"{panel[2][0]:.2f} / {panel[2][1]:.2f}", transform=ax.transAxes, fontsize=6.5,
                            color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.5))
            if r_i == 0:
                ax.set_title(panel[0], fontsize=7, color=style.INK, pad=2)
            mcf.panel_off(ax)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_tem2_native.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Error map on the dark panel background: correct pixels in the class colour, missed pixels as a
# pale tint of it (what should be there), extra pixels as a dim shade (what should not).
def error_map(p, g):
    out = np.empty(g["axon"].shape + (3,)); out[:] = BG
    for lab, c in (("myelin", MYELIN), ("axon", AXON)):
        pp, gg = p[lab], g[lab]
        out[pp & gg] = c
        out[gg & ~pp] = 1 - (1 - c) * 0.3
        out[pp & ~gg] = 0.5 * c + 0.5 * BG
    return out


def failure_modes():
    sizes = [4.93, 7, 10, 16]
    box = (0.3, 0.6, 2.0)
    g_full = mcf.gt()
    shape = g_full["axon"].shape
    gcrop = {k: mcf.crop(v, mcf.NATIVE_NM, box) for k, v in g_full.items()}
    fig, axes = plt.subplots(2, len(sizes) + 1, figsize=(7.2, 3.35), gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for i, model in enumerate(("control", "multires_fine")):
        axes[i, 0].imshow(error_map(gcrop, gcrop))
        axes[i, 0].set_ylabel(style.STYLE[model]["label"], fontsize=8.5, color=style.INK)
        if i == 0:
            axes[i, 0].set_title("Ground truth", fontsize=8.5, color=style.INK, pad=2)
        for j, nm in enumerate(sizes, start=1):
            up = {k: resize(v, shape, order=0, preserve_range=True, anti_aliasing=False) > 0
                  for k, v in mcf.pred(model, nm).items()}
            axes[i, j].imshow(error_map({k: mcf.crop(v, mcf.NATIVE_NM, box) for k, v in up.items()}, gcrop))
            a, m = mcf.image_dice(model, nm)
            if i == 0:
                axes[i, j].set_title(f"{nm:g} nm", fontsize=8.5, color=style.INK, pad=2)
            axes[i, j].text(0.04, 0.05, f"{a:.2f} / {m:.2f}", transform=axes[i, j].transAxes, fontsize=6.5, color="white")
    for ax in axes.flat:
        mcf.panel_off(ax)
    scale_bar(axes[1, 0], 0.5, mcf.NATIVE_NM, gcrop["axon"].shape[1])
    handles = []
    for lab, c in (("axon", AXON), ("myelin", MYELIN)):
        handles += [Patch(color=c, label=f"{lab}, correct"), Patch(color=1 - (1 - c) * 0.3, label=f"{lab}, missed"),
                    Patch(color=0.5 * c + 0.5 * BG, label=f"{lab}, extra")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_failure_modes.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    teaser()
    failure_modes()
    teaser_three()
    tem2_native()
