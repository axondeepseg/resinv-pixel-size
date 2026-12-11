"""Prototype figures for discussing the paper's figure plan (outputs in figures/proto/).

    uv run --no-project --with matplotlib,scikit-image,pillow python figures/make_concept_figures.py

Reads the five-fold and fold-0 summary CSVs in figures/data/ and, for the image panels and the
metadata-error plot, files fetched from the compute server into figures/_cache/ (git-ignored; same layout as
$RESINV_BASE on the compute server). Prototypes, not final figures: panels marked "pending" use no data.
"""
import csv
import glob
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import make_sweep_figures as msf  # noqa: E402  (shared style, colours, CSV reader)

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from skimage.transform import resize  # noqa: E402

CACHE = HERE / "_cache"
OUT = HERE / "proto"
RES = CACHE / "results_paper" / "tem1"
TEM1 = CACHE / "data" / "TEM1"
NATIVE_NM = 2.36
TEST_IMG = "sub-nyuMouse11_sample-0007_TEM"
TRAIN_IMG = "sub-nyuMouse09_sample-0001_TEM"
SHEATH_NM = 90  # mean sheath thickness, estimated on one image so far (paper todo)
AXON_C, MYELIN_C = np.array([0.16, 0.47, 0.84]), np.array([0.92, 0.41, 0.20])
STYLE, INK, MUTED, GRID = msf.STYLE, msf.INK, msf.MUTED, msf.GRID


# ---------- data helpers ----------
def resample(img, scale):
    # Same as evaluate_nnunet.resample: what the model was given at each pixel size.
    h, w = max(1, round(img.shape[0] * scale)), max(1, round(img.shape[1] * scale))
    return resize(img, (h, w), order=3, preserve_range=True, anti_aliasing=scale < 1).astype(np.uint8)


def gray(path):
    return np.array(Image.open(path).convert("L"))


def test_image():
    return gray(TEM1 / f"sub-nyuMouse11/micr/{TEST_IMG}.png")


def gt(name=TEST_IMG):
    base = TEM1 / "derivatives/labels" / name.split("_")[0] / "micr"
    return {lab: gray(base / f"{name}_seg-{lab}-manual.png") > 0 for lab in ("axon", "myelin")}


def pred(model, nm, name=TEST_IMG):
    d = RES / f"{model}_f0" / name / "predictions"
    return {lab: gray(d / f"{name}_px{nm / 1000:.7g}um_seg-{lab}.png") > 0 for lab in ("axon", "myelin")}


def image_dice(model, nm, name=TEST_IMG):
    for r in csv.DictReader(open(RES / f"{model}_f0" / "results.csv")):
        if r["image"] == name and abs(float(r["pixel_size_um"]) * 1000 - nm) < 1e-3:
            return float(r["dice_axon_native"] or "nan"), float(r["dice_myelin_native"] or "nan")
    return float("nan"), float("nan")


def crop(arr, nm, box_um):
    x0, y0, s = box_um
    p = nm / 1000
    return arr[round(y0 / p):round((y0 + s) / p), round(x0 / p):round((x0 + s) / p)]


def overlay(g, m, alpha=0.5):
    rgb = np.repeat(g[..., None] / 255.0, 3, 2)
    for lab, c in (("axon", AXON_C), ("myelin", MYELIN_C)):
        rgb[m[lab]] = (1 - alpha) * rgb[m[lab]] + alpha * c
    return rgb


def bands(nm, y, thr=0.93):
    """Contiguous runs of the grid where y >= thr, as (start, end) in nm."""
    out, start = [], None
    for x, v in zip(nm, y):
        if v >= thr and start is None:
            start = x
        if v < thr and start is not None:
            out.append((start, prev)); start = None
        prev = x
    if start is not None:
        out.append((start, prev))
    return out


def panel_off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ---------- Fig. 1: teaser ----------
def fig1_teaser():
    sizes = [2.36, 4.93, 7, 16, 28.3]
    box = (0.3, 0.6, 2.6)  # x0, y0, side in um
    img, five = test_image(), msf.read("sweep_fivefold.csv")
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 1, 1.15], hspace=0.12, wspace=0.05)
    rows = [("Image", None), ("Single-resolution", "control"), ("Multi-resolution", "multires")]
    for j, nm in enumerate(sizes):
        g = img if nm == NATIVE_NM else resample(img, NATIVE_NM / nm)
        gc = crop(g, nm, box)
        for i, (label, model) in enumerate(rows):
            ax = fig.add_subplot(gs[i, j])
            if model is None:
                ax.imshow(gc, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set_title(f"{nm:g} nm\nsheath ≈ {SHEATH_NM / nm:.0f} px", fontsize=7.5, color=INK, pad=3)
            else:
                m = {k: crop(v, nm, box) for k, v in pred(model, nm).items()}
                ax.imshow(overlay(gc, m), interpolation="nearest")
                a, _ = image_dice(model, nm)
                ax.text(0.03, 0.04, f"{a:.2f}", transform=ax.transAxes, fontsize=7, color="white",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, lw=0))
            panel_off(ax)
            if j == 0:
                ax.set_ylabel(label, fontsize=8, color=INK)
    ax = fig.add_subplot(gs[3, :])
    msf.setup(ax, "Axon", [])
    ax.set_ylim(0.2, 1.0)
    for key in ("control", "multires"):
        st = STYLE[key]
        ax.plot(five["nm"], five[f"{key}_axon"], color=st["color"], lw=1.6, label=st["label"])
        ys = [five[f"{key}_axon"][five["nm"].index(nm if nm != 7 else 7.0)] for nm in sizes]
        ax.plot(sizes, ys, "o", color=st["color"], ms=5, markeredgecolor="white")
    for nm in sizes:
        ax.axvline(nm, color=GRID, lw=0.8, zorder=0)
    # Native pixel sizes of real datasets we have, as ticks along the top.
    anchors = [(2.36, "TEM1"), (4.93, "TEM2")]
    for x, lab in anchors:
        ax.plot([x], [0.985], marker="v", color=INK, ms=4, clip_on=False)
        ax.text(x, 1.01, lab, fontsize=6, ha="center", va="bottom", color=MUTED, transform=ax.get_xaxis_transform())
    ax.legend(loc="lower left", fontsize=7)
    fig.suptitle("Fig. 1 prototype: same 2.6 µm field, fold 0 models; numbers = axon Dice of this image",
                 fontsize=8, color=MUTED, y=0.995)
    fig.savefig(OUT / "fig1_teaser.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------- Fig. 2: what the network sees ----------
def fig2_patches():
    img = gray(TEM1 / "sub-nyuMouse09/micr" / f"{TRAIN_IMG}.png")
    sizes = [2.36, 7, 10, 16]
    ph, pw = 768, 1152  # nnUNet patch size (plans_ref102)
    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1], wspace=0.15)
    ax = fig.add_subplot(gs[0])
    x = 0
    for nm in sizes:
        g = img if nm == NATIVE_NM else resample(img, NATIVE_NM / nm)
        h, w = g.shape
        ax.imshow(g, cmap="gray", extent=(x, x + w, h, 0), interpolation="nearest")
        # One training patch, to scale, anchored top-left; where it overhangs the image nnUNet pads.
        ax.add_patch(Rectangle((x, 0), pw, ph, fill=False, ec="#eda100", lw=1.4))
        if w < pw or h < ph:
            ax.add_patch(Rectangle((x, 0), pw, ph, fill=False, ec="#eda100", lw=0, hatch="////", alpha=0.6))
        ax.text(x + w / 2, max(h, ph) + 120, f"{nm:g} nm\n{w}×{h} px", ha="center", va="top", fontsize=7, color=INK)
        x += max(w, pw) + 250
    ax.set_xlim(-50, x)
    ax.set_ylim(2286 + 450, -80)
    ax.set_aspect("equal")
    panel_off(ax)
    ax.text(0, -40, "Orange box: one training patch (1152×768 px), the same in every copy. "
            "Hatched: padding.", fontsize=7, color=MUTED, va="bottom")
    ax2 = fig.add_subplot(gs[1])
    models = [("Single-res.", [1.0]), ("Multi-res.", [0.25] * 4), ("Multi-res.,\nnative ×3", [0.5] + [1 / 6] * 3)]
    shades = ["#2a78d6", "#86b6ef", "#b7d3f6", "#cde2fb"]
    for i, (lab, parts) in enumerate(models):
        b = 0
        for k, p in enumerate(parts):
            ax2.bar(i, p, bottom=b, color=shades[k], edgecolor="white", lw=1.2, width=0.7)
            b += p
        ax2.text(i, parts[0] / 2, f"{parts[0]:.0%}", ha="center", va="center", fontsize=7, color="white")
    ax2.set_xticks(range(len(models)), [m[0] for m in models], fontsize=6.5)
    ax2.set_yticks([0, 0.5, 1], ["0", "50%", "100%"], fontsize=7)
    ax2.set_title("Share of training\npatches per size", fontsize=7.5, color=INK)
    ax2.legend(handles=[Patch(color=c, label=f"{s:g} nm") for c, s in zip(shades, sizes)], fontsize=6,
               loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.savefig(OUT / "fig2_what_the_network_sees.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------- Fig. 3: curves with zoom inset and robust bands ----------
def fig3_curves():
    five = msf.read("sweep_fivefold.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    for ax, cls in zip(axes, ["axon", "myelin"]):
        msf.setup(ax, cls.capitalize())
        for key in ("control", "multires", "canonical"):
            msf.line(ax, five["nm"], five[f"{key}_{cls}"], key, five[f"{key}_{cls}_sd"])
        ins = ax.inset_axes([0.36, 0.08, 0.6, 0.42])
        for key in ("control", "multires", "canonical"):
            st = STYLE[key]
            ins.plot(five["nm"], five[f"{key}_{cls}"], color=st["color"], ls=st["ls"], lw=1.1)
            if cls == "axon":
                for a, b in bands(five["nm"], five[f"{key}_axon"]):
                    ins.axvspan(a, b, ymin=0, ymax=0.06, color=st["color"], alpha=0.5, lw=0)
        ins.set_xscale("log"); ins.set_xlim(0.95, 53)
        ins.set_ylim((0.88, 0.95) if cls == "axon" else (0.80, 0.875))
        ins.set_xticks([1, 5, 20]); ins.set_xticklabels(["1", "5", "20"], fontsize=6)
        ins.tick_params(labelsize=6); ins.minorticks_off()
        ins.grid(axis="y", color=GRID, lw=0.5)
        if cls == "axon":
            ins.axhline(0.93, color=MUTED, lw=0.6, ls=":")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7)
    fig.savefig(OUT / "fig3_curves_with_zoom.png", dpi=200)
    plt.close(fig)


# ---------- Fig. 4: failure modes ----------
def error_map(p, g):
    rgb = np.ones(g["axon"].shape + (3,))
    for lab, c in (("myelin", MYELIN_C), ("axon", AXON_C)):
        pp, gg = p[lab], g[lab]
        rgb[pp & gg] = c
        rgb[gg & ~pp] = c * 0.4
        rgb[pp & ~gg] = 1 - (1 - c) * 0.35
    return rgb


def fig4_failures():
    sizes = [4.93, 7, 10, 16]
    box = (0.3, 0.6, 2.0)
    g_full = gt()
    shape = g_full["axon"].shape
    gcrop = {k: crop(v, NATIVE_NM, box) for k, v in g_full.items()}
    fig, axes = plt.subplots(2, len(sizes) + 1, figsize=(7.2, 3.3), gridspec_kw=dict(wspace=0.05, hspace=0.12))
    for i, model in enumerate(("control", "multires")):
        axes[i, 0].imshow(error_map(gcrop, gcrop))
        axes[i, 0].set_ylabel(STYLE[model]["label"], fontsize=8)
        if i == 0:
            axes[i, 0].set_title("Ground truth", fontsize=7.5)
        for j, nm in enumerate(sizes, start=1):
            up = {k: resize(v, shape, order=0, preserve_range=True, anti_aliasing=False) > 0
                  for k, v in pred(model, nm).items()}
            axes[i, j].imshow(error_map({k: crop(v, NATIVE_NM, box) for k, v in up.items()}, gcrop))
            a, m = image_dice(model, nm)
            if i == 0:
                axes[i, j].set_title(f"{nm:g} nm", fontsize=7.5)
            axes[i, j].text(0.03, 0.04, f"{a:.2f} / {m:.2f}", transform=axes[i, j].transAxes, fontsize=6.5,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.8, lw=0))
    for ax in axes.flat:
        panel_off(ax)
    fig.legend(handles=[Patch(color=AXON_C, label="axon, correct"), Patch(color=AXON_C * 0.4, label="axon, missed"),
                        Patch(color=1 - (1 - AXON_C) * 0.35, label="axon, extra"), Patch(color=MYELIN_C, label="myelin, correct"),
                        Patch(color=MYELIN_C * 0.4, label="myelin, missed"), Patch(color=1 - (1 - MYELIN_C) * 0.35, label="myelin, extra")],
               loc="lower center", ncol=6, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Fig. 4 prototype: errors on the native GT grid (as scored); numbers = axon / myelin Dice of this image",
                 fontsize=7.5, color=MUTED)
    fig.savefig(OUT / "fig4_failure_modes.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------- Coverage map ----------
def fig_coverage():
    five, f0 = msf.read("sweep_fivefold.csv"), msf.read("sweep_fold0.csv")
    rows = [
        ("Single-resolution", "control", [2.36], five, "control"),
        ("Multi-resolution", "multires", msf.MULTIRES_SIZES, five, "multires"),
        ("End points (2.36, 16)", "multires2", [2.36, 16], f0, "multires2"),
        ("Narrower range (to 7)", "multires_to7", [2.36, 3.39, 4.87, 7], f0, "multires_to7"),
        ("Gap ×3 (2.36, 7)", None, [2.36, 7], None, None),
        ("Gap ×4.2 (2.36, 10)", None, [2.36, 10], None, None),
        ("Range to 10 nm", None, [2.36, 3.82, 6.18, 10], None, 17.0),
        ("Multi-res., native ×3", None, msf.MULTIRES_SIZES, None, None),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    for i, (lab, key, sizes, data, extra) in enumerate(rows):
        y = len(rows) - 1 - i
        color = STYLE[key]["color"] if key else MUTED
        for s in sizes:  # what nnUNet's 0.7-1.4 rescaling reaches around each training size
            ax.plot([s / 1.4, s / 0.7], [y + 0.22] * 2, color=color, lw=2.5, alpha=0.35, solid_capstyle="butt")
        ax.plot(sizes, [y + 0.22] * len(sizes), "o", color=color, ms=4.5, markeredgecolor="white", zorder=3)
        if data is not None:
            for a, b in bands(data["nm"], data[f"{extra}_axon"]):
                ax.plot([a, b], [y - 0.12] * 2, color=color, lw=6, solid_capstyle="butt")
        else:
            ax.text(1.05, y - 0.12, "pending (batch 3)", fontsize=6.5, color=MUTED, va="center", style="italic")
            if isinstance(extra, float):
                ax.plot([extra], [y - 0.12], marker="|", color=INK, ms=10)
                ax.text(extra * 1.06, y - 0.12, "predicted end", fontsize=6, color=INK, va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=7)
    ax.set_xscale("log"); ax.set_xlim(0.95, 53)
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("Pixel size (nm)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Dots: training sizes · thin: reach of nnU-Net's 0.7-1.4 rescaling · thick: measured robust band "
                 "(axon Dice ≥ 0.93)", fontsize=7, color=MUTED, loc="left")
    fig.savefig(OUT / "fig_coverage_map.png", dpi=200)
    plt.close(fig)


# ---------- Fig. 5: the two ablation laws ----------
def fig5_laws():
    f0 = msf.read("sweep_fold0.csv")
    nm = f0["nm"]

    def min_between(key, a, b):
        return min(v for x, v in zip(nm, f0[f"{key}_axon"]) if a < x < b)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    pts = [(16 / 2.36, min_between("multires2", 2.36, 16), "multires2", "2.36 + 16"),
           (7 / 2.36, min_between("multires", 2.36, 7), "multires", "multires, 2.36-7 gap")]
    for x, y, key, lab in pts:
        a1.plot(x, y, "o", color=STYLE[key]["color"], ms=7, markeredgecolor="white")
        a1.annotate(lab, (x, y), textcoords="offset points", xytext=(6, -10), fontsize=6.5, color=INK)
    for x, lab in ((7 / 2.36, "2.36 + 7"), (10 / 2.36, "2.36 + 10")):
        a1.plot(x, 0.75, "o", mfc="none", mec=MUTED, ms=7)
        a1.annotate(f"{lab}\n(pending)", (x, 0.75), textcoords="offset points", xytext=(6, 4), fontsize=6, color=MUTED)
    a1.axvline(4.0 / 1.74, color=MUTED, lw=0.8, ls="--")
    a1.text(4.0 / 1.74 * 1.03, 0.52, "one size's band\n(×2.3)", fontsize=6, color=MUTED)
    a1.set_xscale("log"); a1.set_xlim(2, 8); a1.set_ylim(0.45, 1.0)
    a1.set_xticks([2, 3, 4, 5, 7], ["×2", "×3", "×4", "×5", "×7"]); a1.minorticks_off()
    a1.set_xlabel("Gap between consecutive training sizes"); a1.set_ylabel("Lowest axon Dice in the gap")
    a1.set_title("(a) Spacing threshold", fontsize=8, loc="left")
    xs = np.array([1.5, 30])
    a2.plot(xs, 1.7 * xs, color=MUTED, lw=0.8, ls="--")
    a2.text(13, 1.7 * 13 * 1.1, "end = 1.7 × largest", fontsize=6, color=MUTED, rotation=33)
    a2.axhspan(21.3, 28.3, color=GRID, alpha=0.6, lw=0)
    a2.text(1.7, 24, "sampling limit", fontsize=6, color=MUTED, va="center")
    for x, y, key in ((2.36, 4.0, "control"), (7, 12.13, "multires_to7"), (16, 21.3, "multires")):
        a2.plot(x, y, "o", color=STYLE[key]["color"], ms=7, markeredgecolor="white")
        a2.annotate(STYLE[key]["label"].replace("Ablation: ", ""), (x, y), textcoords="offset points",
                    xytext=(6, -10), fontsize=6.5)
    a2.plot(10, 17, "o", mfc="none", mec=MUTED, ms=7)
    a2.annotate("to 10 nm\n(predicted, pending)", (10, 17), textcoords="offset points", xytext=(6, 2), fontsize=6, color=MUTED)
    a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlim(1.5, 30); a2.set_ylim(2.5, 40)
    for a in (a2.xaxis, a2.yaxis):
        a.set_major_locator(plt.FixedLocator([2, 5, 10, 20]))
        a.set_major_formatter(plt.FixedFormatter(["2", "5", "10", "20"]))
    a2.minorticks_off()
    a2.set_xlabel("Largest training size (nm)"); a2.set_ylabel("End of robust band (nm)")
    a2.set_title("(b) The band follows the training range", fontsize=8, loc="left")
    for a in (a1, a2):
        a.grid(color=GRID, lw=0.5)
    fig.savefig(OUT / "fig5_ablation_laws.png", dpi=200)
    plt.close(fig)


# ---------- Fig. 7: canonical resampling vs metadata error ----------
def fig7_metadata():
    acc = {}
    for f in glob.glob(str(RES / "control_canonical_err*_f0" / "results.csv")):
        k = float(re.search(r"_err([\d.]+)_f0", f.replace("\\", "/")).group(1))
        for r in csv.DictReader(open(f)):
            acc.setdefault((k, round(float(r["pixel_size_um"]) * 1000, 2)), []).append(
                (float(r["dice_axon_native"]), float(r["dice_myelin_native"])))
    for r in csv.DictReader(open(RES / "control_canonical_f0" / "results.csv")):
        nmv = round(float(r["pixel_size_um"]) * 1000, 2)
        if nmv in (2.36, 4.93, 10.0, 21.3) and r["dice_axon_native"] and r["dice_myelin_native"]:
            acc.setdefault((1.0, nmv), []).append((float(r["dice_axon_native"]), float(r["dice_myelin_native"])))
    f0 = msf.read("sweep_fold0.csv")
    ks = sorted({k for k, _ in acc})
    true_nm = (2.36, 4.93, 10.0, 21.3)
    alphas = (1.0, 0.75, 0.55, 0.4)
    canon = STYLE["canonical"]["color"]
    # Broken x axis: a narrow panel for the unit error (x0.1), the main one for 0.5 to 2.
    fig = plt.figure(figsize=(7.2, 2.9), constrained_layout=True)
    outer = fig.add_gridspec(1, 2, wspace=0.08)
    for ci, cls in enumerate(("axon", "myelin")):
        sub = outer[ci].subgridspec(1, 2, width_ratios=[1, 5], wspace=0.06)
        left, right = fig.add_subplot(sub[0]), None
        right = fig.add_subplot(sub[1], sharey=left)
        # Predicted from the single-resolution sweep: error k means the model sees 2.36/k nm.
        kk = np.geomspace(0.08, 2.3, 200)
        pred_y = np.interp(np.log(NATIVE_NM / kk), np.log(f0["nm"]), f0[f"control_{cls}"])
        for ax, keep in ((left, lambda k: k < 0.3), (right, lambda k: k >= 0.3)):
            ax.plot(kk, pred_y, color=MUTED, lw=2.2, alpha=0.35, solid_capstyle="round",
                    label="predicted from the single-resolution sweep")
            for nmv, a in zip(true_nm, alphas):
                kx = [k for k in ks if keep(k)]  # no segment across the break
                y = [np.mean([v[ci] for v in acc[(k, nmv)]]) for k in kx]
                ax.plot(kx, y, "-o", color=canon, alpha=a, ms=3.2, lw=1.1, label=f"canonical, true {nmv:g} nm")
                mr = f0[f"multires_{cls}"][f0["nm"].index(nmv)]
                ax.axhline(mr, color=STYLE["multires"]["color"], lw=0.8, ls="--", alpha=0.5)
            ax.set_xscale("log"); ax.minorticks_off()
            ax.grid(axis="y", color=GRID, lw=0.5)
        left.set_xlim(0.085, 0.118); left.set_xticks([0.1], ["×0.1"])
        right.set_xlim(0.45, 2.25); right.set_xticks([0.5, 0.67, 1, 1.5, 2], ["×0.5", "×0.67", "×1", "×1.5", "×2"])
        right.axvspan(0.8, 1.25, color=GRID, alpha=0.6, lw=0, zorder=0)
        left.set_ylim(0.15 if cls == "myelin" else 0.4, 1.0)
        left.set_ylabel(f"{cls.capitalize()} Dice")
        left.spines["right"].set_visible(False)
        right.spines["left"].set_visible(False)
        right.tick_params(axis="y", left=False, labelleft=False)
        # Break marks on the x axis.
        d = dict(marker=[(-1, -1.5), (1, 1.5)], markersize=7, linestyle="none", color=MUTED, mec=MUTED, mew=0.8, clip_on=False)
        left.plot([1], [0], transform=left.transAxes, **d)
        right.plot([0], [0], transform=right.transAxes, **d)
        right.set_xlabel("Pixel size given / true pixel size", x=0.4)
        right.text(1.0, 0.42 if cls == "axon" else 0.18, "±25%", ha="center", fontsize=6.5, color=MUTED)
        if ci == 0:
            right.plot([], [], color=STYLE["multires"]["color"], ls="--", label="multi-resolution (uses no pixel size)")
            h, l = right.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=6.5)
    fig.suptitle("Fig. 7 prototype: fold 0, 30 test images", fontsize=7.5, color=MUTED)
    fig.savefig(OUT / "fig7_metadata_error.png", dpi=200)
    plt.close(fig)


# ---------- v2 after feedback ----------
def fig1_teaser_v2():
    """Two rows only: control and multires overlays at five pixel sizes, same physical field."""
    sizes = [2.36, 4.93, 7, 16, 28.3]
    box = (0.3, 0.6, 2.6)
    img = test_image()
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.15), gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for j, nm in enumerate(sizes):
        gc = crop(img if nm == NATIVE_NM else resample(img, NATIVE_NM / nm), nm, box)
        for i, model in enumerate(("control", "multires")):
            ax = axes[i, j]
            m = {k: crop(v, nm, box) for k, v in pred(model, nm).items()}
            ax.imshow(overlay(gc, m, alpha=0.45), interpolation="nearest")
            a, _ = image_dice(model, nm)
            ax.text(0.04, 0.05, f"{a:.2f}", transform=ax.transAxes, fontsize=7, color="white",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, lw=0))
            panel_off(ax)
            if i == 0:
                ax.set_title(f"{nm:g} nm", fontsize=8.5, color=INK, pad=2)
            if j == 0:
                ax.set_ylabel(STYLE[model]["label"], fontsize=8.5, color=INK)
    fig.savefig(OUT / "fig1_teaser_v2.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


FIG1_PALETTES = {
    # background, axon, myelin: muted red and blue
    "dark": ("#262a33", "#6f9fdc", "#d9776a"),
    "light": ("#e6e3dc", "#3f6fb0", "#c0574a"),
}


def fig1_teaser_v3(variant="dark"):
    """Image on top, then control and multires as masks only (no image), on a coloured background."""
    sizes = [2.36, 4.93, 7, 16, 28.3]
    box = (0.3, 0.6, 2.6)
    img = test_image()
    bg, ac, mc = (np.array(matplotlib.colors.to_rgb(c)) for c in FIG1_PALETTES[variant])
    text_c = "white" if variant == "dark" else INK
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.6), gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for j, nm in enumerate(sizes):
        gc = crop(img if nm == NATIVE_NM else resample(img, NATIVE_NM / nm), nm, box)
        axes[0, j].imshow(gc, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[0, j].set_title(f"{nm:g} nm", fontsize=8.5, color=INK, pad=2)
        for i, model in enumerate(("control", "multires"), start=1):
            m = {k: crop(v, nm, box) for k, v in pred(model, nm).items()}
            rgb = np.empty(m["axon"].shape + (3,)); rgb[:] = bg
            rgb[m["myelin"]] = mc
            rgb[m["axon"]] = ac
            ax = axes[i, j]
            ax.imshow(rgb, interpolation="nearest")
            a, _ = image_dice(model, nm)
            ax.text(0.04, 0.05, f"{a:.2f}", transform=ax.transAxes, fontsize=7, color=text_c)
        for i in range(3):
            panel_off(axes[i, j])
    for i, lab in enumerate(("Image", "Single-resolution", "Multi-resolution")):
        axes[i, 0].set_ylabel(lab, fontsize=8.5, color=INK)
    fig.legend(handles=[Patch(color=ac, label="axon"), Patch(color=mc, label="myelin")], loc="lower center",
               ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.03))
    fig.savefig(OUT / f"fig1_teaser_v3_{variant}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


REGION_IMAGES = ["sub-nyuMouse11_sample-0007_TEM", "sub-nyuMouse07_sample-0003_TEM",
                 "sub-nyuMouse15_sample-0004_TEM", "sub-nyuMouse25_sample-0003_TEM"]


def region_sheets(nm=7):
    """Full test image at `nm`, single-resolution prediction overlaid, with a labelled 1 um grid: for
    picking the Fig. 1 crop by its coordinates (x0, y0 of the top-left corner, in um)."""
    _, ac, mc = (np.array(matplotlib.colors.to_rgb(c)) for c in FIG1_PALETTES["dark"])
    for name in REGION_IMAGES:
        img = gray(TEM1 / name.split("_")[0] / "micr" / f"{name}.png")
        g = resample(img, NATIVE_NM / nm)
        m = pred("control", nm, name)
        rgb = np.repeat(g[..., None] / 255.0, 3, 2)
        for lab, c in (("myelin", mc), ("axon", ac)):
            rgb[m[lab]] = 0.45 * rgb[m[lab]] + 0.55 * c
        h, w = g.shape
        p = nm / 1000
        fig, ax = plt.subplots(figsize=(12, 12 * h / w + 0.6))
        ax.imshow(rgb, extent=(0, w * p, h * p, 0), interpolation="nearest")
        ax.set_xticks(np.arange(0, w * p, 1)); ax.set_yticks(np.arange(0, h * p, 1))
        ax.set_xticks(np.arange(0, w * p, 0.5), minor=True); ax.set_yticks(np.arange(0, h * p, 0.5), minor=True)
        ax.grid(which="major", color="white", lw=0.8, alpha=0.8)
        ax.grid(which="minor", color="white", lw=0.4, alpha=0.35)
        ax.tick_params(labelsize=9)
        a, my = image_dice("control", nm, name)
        ax.set_title(f"{name}, single-resolution at {nm:g} nm (image Dice axon {a:.2f}, myelin {my:.2f}). "
                     f"Grid: 1 um (0.5 um minor). Fig. 1 uses a 2.6 um square.", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / "regions" / f"{name}_single_res_{nm:g}nm.png", dpi=110)
        plt.close(fig)


# Proposed charter (option A: red/blue belong to the masks, models get other hues).
CHARTER = dict(control="#a8920a", multires="#009882", canonical="#a2489a",
               axon="#5b8fd6", myelin="#cf6a5c", panel_bg="#262a33")


def palette_preview():
    """Swatches plus three prototypes redrawn with the charter colours (suffix _charter)."""
    global AXON_C, MYELIN_C
    old = {k: dict(STYLE[k]) for k in ("control", "multires", "canonical")}
    old_masks, old_fig1 = (AXON_C, MYELIN_C), FIG1_PALETTES["dark"]
    for k in old:
        STYLE[k]["color"] = CHARTER[k]
    AXON_C, MYELIN_C = (np.array(matplotlib.colors.to_rgb(CHARTER[c])) for c in ("axon", "myelin"))
    FIG1_PALETTES["dark"] = (CHARTER["panel_bg"], CHARTER["axon"], CHARTER["myelin"])
    try:
        fig, ax = plt.subplots(figsize=(7.2, 1.3))
        items = [("Single-resolution", "control"), ("Multi-resolution", "multires"), ("Canonical resampling", "canonical"),
                 ("Axon", "axon"), ("Myelin", "myelin"), ("Image panels", "panel_bg")]
        for i, (lab, key) in enumerate(items):
            ax.add_patch(Rectangle((i, 0.35), 0.86, 0.6, color=CHARTER[key]))
            ax.text(i + 0.43, 0.2, lab, ha="center", va="top", fontsize=7, color=INK)
            ax.text(i + 0.43, 0.65, CHARTER[key], ha="center", va="center", fontsize=6.5, color="white")
        ax.axvline(2.93, color=GRID, lw=1)
        ax.text(1.5, 1.08, "Models (plots on white)", ha="center", fontsize=7.5, color=MUTED)
        ax.text(4.5, 1.08, "Classes and image panels", ha="center", fontsize=7.5, color=MUTED)
        ax.set_xlim(-0.05, 6); ax.set_ylim(-0.25, 1.25); ax.axis("off")
        fig.savefig(OUT / "charter_swatches.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        for fn, src, dst in ((fig3_curves_v2, "fig3_curves_v2.png", "fig3_curves_charter.png"),
                             (lambda: fig1_teaser_v3("dark"), "fig1_teaser_v3_dark.png", "fig1_teaser_charter.png"),
                             (fig4_failures, "fig4_failure_modes.png", "fig4_failure_modes_charter.png")):
            keep = (OUT / src).read_bytes() if (OUT / src).exists() else None
            fn()
            (OUT / src).replace(OUT / dst)
            if keep is not None:
                (OUT / src).write_bytes(keep)
    finally:
        for k, v in old.items():
            STYLE[k].update(v)
        AXON_C, MYELIN_C = old_masks
        FIG1_PALETTES["dark"] = old_fig1


def fig2_patches_v2():
    """One training patch per copy, all drawn at the same size: exactly what the network receives."""
    img = gray(TEM1 / "sub-nyuMouse09/micr" / f"{TRAIN_IMG}.png")
    sizes = [2.36, 7, 10, 16]
    ph, pw = 768, 1152
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.75), gridspec_kw=dict(wspace=0.06))
    for ax, nm in zip(axes, sizes):
        g = img if nm == NATIVE_NM else resample(img, NATIVE_NM / nm)
        h, w = g.shape
        patch = np.full((ph, pw), np.nan)
        y0, x0 = max(0, (h - ph) // 2), max(0, (w - pw) // 2)  # centred crop where the image is larger
        sub = g[y0:y0 + ph, x0:x0 + pw]
        patch[:sub.shape[0], :sub.shape[1]] = sub
        ax.imshow(np.zeros((ph, pw)), cmap="gray", vmin=0, vmax=1)  # padding shows as black
        ax.imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        if sub.shape != (ph, pw):
            ax.add_patch(Rectangle((-0.5, -0.5), sub.shape[1], sub.shape[0], fill=False, ec="#eda100", lw=1.2))
        panel_off(ax)
        ax.set_title(f"{nm:g} nm", fontsize=8.5, color=INK, pad=2)
        frac = sub.size / (ph * pw)
        ax.text(0.5, -0.1, f"image fills {frac:.0%} of the patch" if frac < 1 else "image larger than the patch",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color=MUTED)
    fig.suptitle("One training patch (1152×768 px) from each copy of the same image, shown at the same size",
                 fontsize=7.5, color=MUTED, y=1.06)
    fig.savefig(OUT / "fig2_patch_view_v2.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3_curves_v2():
    """Full range on top, a tight zoom below on the same x axis, for both classes."""
    five = msf.read("sweep_fivefold.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True, constrained_layout=True,
                             gridspec_kw=dict(height_ratios=[1.3, 1]))
    zoom = {"axon": (0.90, 0.95), "myelin": (0.82, 0.875)}
    for j, cls in enumerate(("axon", "myelin")):
        top, bot = axes[0, j], axes[1, j]
        msf.setup(top, cls.capitalize()); top.set_xlabel("")
        msf.setup(bot, cls.capitalize()); bot.set_ylim(*zoom[cls]); bot.set_ylabel(f"{cls.capitalize()} Dice (zoom)")
        for key in ("control", "multires", "canonical"):
            for ax in (top, bot):
                msf.line(ax, five["nm"], five[f"{key}_{cls}"], key, five[f"{key}_{cls}_sd"])
        top.axhspan(*zoom[cls], color=GRID, alpha=0.5, lw=0, zorder=0)
        if cls == "axon":
            bot.axhline(0.93, color=MUTED, lw=0.7, ls=":")
            bot.text(1.02, 0.9305, "0.93", fontsize=6, color=MUTED, va="bottom")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7)
    fig.savefig(OUT / "fig3_curves_v2.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = dict(fig1=fig1_teaser, fig2=fig2_patches, fig3=fig3_curves, fig4=fig4_failures,
                coverage=fig_coverage, fig5=fig5_laws, fig7=fig7_metadata,
                fig1v2=fig1_teaser_v2, fig2v2=fig2_patches_v2, fig3v2=fig3_curves_v2,
                fig1v3=lambda: [fig1_teaser_v3(v) for v in FIG1_PALETTES], regions=region_sheets,
                charter=palette_preview)
    for name in (sys.argv[1:] or jobs):
        jobs[name]()
        print("done", name)
