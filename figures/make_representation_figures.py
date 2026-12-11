"""Representation analysis (E3): how similar each stage's features are to native, across pixel size.

    python3 figures/make_representation_figures.py

fig_representation_umap.pdf  appendix: UMAP of per-object features (enc5, dec3) for control, multires
                        and the 2.36 + 16 nm ablation, coloured by test pixel size and by class, with
                        the k-NN scores of umap_embed.py (computed in PCA space, not on the plane).
fig_representation.pdf  (a) CKA to native (2.36 nm) per stage and test pixel size, one heatmap per
                        model; (b) Pearson r between a stage's CKA to native and mean Dice, per
                        stage; (c) CKA of one decoder stage against mean Dice, every model and size.

Data (copied from the compute server, results_paper/representation/):
  data/representation/cka_obj.csv     cka.py output, object mode (GT axons and sheaths)
  data/representation/dice/<m>.csv    extract_features.py Dice of the same forward pass that gave
                                      the features (whole image, no sliding window or mirroring)
CKA and Dice are both fold 0. The correlation uses 4 to 50 nm: 2.36 nm is the reference (CKA 1 by
construction) and the upsampled side (1, 1.74 nm) fails for a different reason. Colours: style.py.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).parent
DATA = HERE / "data" / "representation"
sys.path.insert(0, str(HERE))
from style import ABLATION_DARK, AXON, GRID, INK, MUTED, MYELIN, STYLE  # noqa: E402

MODELS = [  # (cka.py name, style key, training sizes in nm)
    ("control_f0", "control", [2.36]),
    ("multires_fine_f0", "multires_fine", [1.18, 2.36, 7, 10, 16]),
    ("multires2_f0", "multires2", [2.36, 16]),
    ("multires_gap10_f0", "multires_gap10", [2.36, 10]),
]
STAGES = [f"enc{i}" for i in range(8)] + [f"dec{i}" for i in range(7)]
DEC_STAGES = [s for s in STAGES if s.startswith("dec")]  # heatmaps: the decoder, where models differ
MAX_PX = 21.3  # heatmaps stop at the practical range
SCATTER_STAGE = "dec3"
R_MIN_PX = 4.0
ZOOM = (0.4, 1.0, 0.85, 0.91)  # panel (c) inset: CKA from, to, Dice from, to

# One hue, light to dark (sequential); the darkest step is the ablation teal of style.py.
CMAP = LinearSegmentedColormap.from_list("cka", ["#f6f5f0", "#9fd3c6", ABLATION_DARK])

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 3.5,
})


def read_cka():
    """{(model, stage, px_nm): cka} for kind=within, all objects, against 2.36 nm. cka.py stores
    each pair once with the smaller size first, so finer sizes appear as px_a."""
    out = {}
    for name in ("cka_obj.csv", "cka_obj_fine.csv"):  # second file: models added 2026-11-23
      with open(DATA / name, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["kind"] != "within" or r["class"] != "all" or not r["cka"]:
                continue
            a, b = float(r["px_a_nm"]), float(r["px_b_nm"])
            if 2.36 in (a, b):
                out[(r["model_a"], r["stage_a"], b if a == 2.36 else a)] = float(r["cka"])
    return out


def read_dice(model):
    """{px_nm: mean over images of (axon + myelin) / 2}."""
    acc = defaultdict(list)
    with open(DATA / "dice" / f"{model}.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            px = round(float(r["pixel_size_um"]) * 1000, 2)
            acc[px].append((float(r["dice_axon_native"]) + float(r["dice_myelin_native"])) / 2)
    return {px: float(np.mean(v)) for px, v in acc.items()}


def heatmap(ax, cka, model, key, train, sizes, first):
    m = np.array([[cka.get((model, s, px), np.nan) for px in sizes] for s in DEC_STAGES])
    im = ax.imshow(m, cmap=CMAP, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for t in train:
        if t in sizes:
            ax.add_patch(plt.Rectangle((sizes.index(t) - 0.5, -0.5), 1, len(DEC_STAGES), fill=False,
                                       ec=INK, lw=0.6, ls=(0, (2, 1.5))))
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([f"{p:g}" for p in sizes], rotation=90)
    ax.set_yticks(range(len(DEC_STAGES)))
    ax.set_yticklabels(DEC_STAGES)
    ax.tick_params(labelleft=first)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(HEAT_TITLES.get(key, STYLE[key]["label"]) + ("\n(5 folds)" if key in FOLD_MODELS else "\n(fold 0)"), color=INK, fontsize=8)
    ax.set_xlabel("Test pixel size (nm)")
    return im


HEAT_TITLES = {"multires2": "Gap ×6.8 (2.36, 16 nm)", "multires_gap10": "Gap ×4.2 (2.36, 10 nm)"}
UMAP_MODELS = [("control_f0", "control"), ("multires_fine_f0", "multires_fine")]
UMAP_STAGE = "dec3"


def umap_panel(sub):
    """2 x 2: rows single- and multi-resolution, columns coloured by pixel size and by class."""
    rows = list(csv.DictReader(open(DATA / "umap_fine" / "umap_coords.csv", newline="")))
    px_cmap = LinearSegmentedColormap.from_list("px", ["#bfe3d9", "#3a9e8b", "#002e27"])
    axes = sub.subplots(2, 2)
    for i, (m, key) in enumerate(UMAP_MODELS):
        pts = [r for r in rows if r["model"] == m and r["stage"] == UMAP_STAGE and float(r["px_nm"]) <= MAX_PX + 1e-6]
        x = np.array([float(r["x"]) for r in pts]); y = np.array([float(r["y"]) for r in pts])
        px = np.array([float(r["px_nm"]) for r in pts]); cl = np.array([int(r["class"]) for r in pts])
        order = np.random.default_rng(0).permutation(len(pts))  # no colour drawn last on top
        im = axes[i, 0].scatter(x[order], y[order], c=np.log2(px[order]), cmap=px_cmap, s=1.0, lw=0, rasterized=True)
        axes[i, 1].scatter(x[order], y[order], c=np.where(cl[order] == 1, AXON, MYELIN), s=1.0, lw=0, rasterized=True)
        for a in axes[i]:
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        axes[i, 0].set_ylabel(STYLE[key]["label"].replace("-", "-\n", 1), color=INK, fontsize=7)
    axes[0, 0].set_title(f"{UMAP_STAGE} UMAP, by pixel size", fontsize=7, color=INK)
    axes[0, 1].set_title("by class", fontsize=7, color=INK)
    cb = sub.colorbar(im, ax=axes[:, 0], location="bottom", shrink=0.9, pad=0.02, aspect=18)
    ticks = [2.36, 4, 7, 10, 21.3]
    cb.set_ticks(np.log2(ticks)); cb.set_ticklabels([f"{t:g}" for t in ticks])
    cb.ax.tick_params(labelsize=6, length=0); cb.set_label("nm", fontsize=6.5, labelpad=1); cb.outline.set_visible(False)
    h = [plt.Line2D([], [], ls="none", marker="o", ms=3.5, mfc=c, mec="none", label=l) for c, l in ((AXON, "axon"), (MYELIN, "myelin"))]
    axes[1, 1].legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=6.5, handletextpad=0.1)
    axes[0, 0].text(-0.25, 1.12, "c", transform=axes[0, 0].transAxes, fontweight="bold", fontsize=9)


FOLDS = [0, 1, 2, 3, 4]
FOLD_MODELS = ["control", "multires_fine"]  # the two models with features on all five folds


def read_cka_folds():
    """{(model_fold, stage, px): cka} from the five-fold run (folds/cka_obj_f5.csv), same convention as read_cka."""
    out = {}
    for r in csv.DictReader(open(DATA / "folds" / "cka_obj_f5.csv", newline="")):
        if r["kind"] != "within" or r["class"] != "all" or not r["cka"] or r["stage_a"] != r["stage_b"]:
            continue
        a, b = float(r["px_a_nm"]), float(r["px_b_nm"])
        if 2.36 in (a, b):
            out[(r["model_a"], r["stage_a"], b if a == 2.36 else a)] = float(r["cka"])
    return out


def read_dice_fold(model):
    acc = defaultdict(list)
    for r in csv.DictReader(open(DATA / "folds" / "dice" / f"{model}.csv", newline="")):
        acc[round(float(r["pixel_size_um"]) * 1000, 2)].append((float(r["dice_axon_native"]) + float(r["dice_myelin_native"])) / 2)
    return {px: float(np.mean(v)) for px, v in acc.items()}


def main():
    cka = read_cka()
    folds = read_cka_folds()
    # heatmaps of the two five-fold models show the mean over folds
    for m in FOLD_MODELS:
        for (mm, s, px) in list(folds):
            if mm == f"{m}_f0":
                cka[(f"{m}_f0", s, px)] = float(np.mean([folds[(f"{m}_f{f}", s, px)] for f in FOLDS]))
    dice = {m: read_dice(m) for m, _, _ in MODELS}
    sizes = sorted({px for (_, _, px) in cka} | {2.36})
    hsizes = [s for s in sizes if s <= MAX_PX + 1e-6]

    fig = plt.figure(figsize=(7.2, 4.9), constrained_layout=True)
    top, bot = fig.subfigures(2, 1, height_ratios=[1.0, 1])
    axes = top.subplots(1, 4)
    for i, (m, key, train) in enumerate(MODELS):
        im = heatmap(axes[i], cka, m, key, train, hsizes, i == 0)
    cb = top.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("CKA to native (2.36 nm)")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    axes[0].text(-0.38, 1.04, "a", transform=axes[0].transAxes, fontweight="bold", fontsize=9)

    left, right = bot.subfigures(1, 2, width_ratios=[1.05, 1])
    ax_r = left.subplots()
    # (b) per stage and fold: Pearson r between CKA to native and mean Dice, over the two five-fold models
    # and sizes >= 4 nm; mean +- SD over the five folds
    R = []
    for f in FOLDS:
        dc = {m: read_dice_fold(f"{m}_f{f}") for m in FOLD_MODELS}
        row = []
        for s in STAGES:
            x, y = [], []
            for m in FOLD_MODELS:
                for px, d in dc[m].items():
                    if px >= R_MIN_PX and (f"{m}_f{f}", s, px) in folds:
                        x.append(folds[(f"{m}_f{f}", s, px)]); y.append(d)
            row.append(np.corrcoef(x, y)[0, 1])
        R.append(row)
    R = np.array(R); rs = R.mean(0); sd = R.std(0, ddof=1)
    xs = np.arange(len(STAGES))
    ax_r.axvspan(7.5, len(STAGES) - 0.5, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax_r.fill_between(xs, rs - sd, rs + sd, color=ABLATION_DARK, alpha=0.18, lw=0)
    ax_r.plot(xs, rs, color=ABLATION_DARK, marker="o", lw=1.4, ms=4)
    ax_r.set_xticks(xs)
    ax_r.set_xticklabels(STAGES, rotation=90)
    ax_r.set_ylim(0, 1)
    ax_r.set_ylabel("Pearson r, CKA to native vs Dice")
    ax_r.grid(axis="y", color=GRID, lw=0.6)
    ax_r.set_axisbelow(True)
    ax_r.text(3.5, 0.08, "encoder", ha="center", va="bottom", color=MUTED)
    ax_r.text(11, 0.08, "decoder", ha="center", va="bottom", color=MUTED)
    ax_r.text(-0.12, 1.04, "b", transform=ax_r.transAxes, fontweight="bold", fontsize=9)

    # (c) decoder UMAP (dec3, fold 0) of single- vs multi-resolution, by pixel size and by class
    umap_panel(right)

    fig.savefig(HERE / "fig_representation.pdf")
    fig.savefig(HERE / "fig_representation.png", dpi=200)
    print("r per stage:", dict(zip(STAGES, np.round(rs, 2))))
    plt.close(fig)


def umap_figure():
    """Appendix: one row per model, columns enc5 by size, enc5 by class, dec3 by size, dec3 by class."""
    # umap/: first run (control, multires, multires2); umap_fine/: 2026-11-23 run with multires_fine.
    # Each embedding is fitted per model and stage, so the two runs can be combined row by row.
    rows, sc = [], {}
    for d in ("umap", "umap_fine"):
        rows += list(csv.DictReader(open(DATA / d / "umap_coords.csv", newline="")))
        sc.update({(r["model"], r["stage"], r["subset"]): r for r in csv.DictReader(open(DATA / d / "umap_scores.csv", newline=""))})
    models = [("control_f0", "control"), ("multires_fine_f0", "multires_fine"), ("multires2_f0", "multires2")]
    stages = ["enc5", "dec3"]
    px_cmap = LinearSegmentedColormap.from_list("px", ["#bfe3d9", "#3a9e8b", "#002e27"])
    fig, axes = plt.subplots(len(models), 4, figsize=(7.2, 5.6), constrained_layout=True)
    for i, (m, key) in enumerate(models):
        for j, s in enumerate(stages):
            pts = [r for r in rows if r["model"] == m and r["stage"] == s]
            x = np.array([float(r["x"]) for r in pts]); y = np.array([float(r["y"]) for r in pts])
            px = np.array([float(r["px_nm"]) for r in pts]); cl = np.array([int(r["class"]) for r in pts])
            order = np.random.default_rng(0).permutation(len(pts))  # no colour drawn last on top
            a_px, a_cl = axes[i, 2 * j], axes[i, 2 * j + 1]
            im = a_px.scatter(x[order], y[order], c=np.log2(px[order]), cmap=px_cmap, s=1.2, lw=0, rasterized=True)
            a_cl.scatter(x[order], y[order], c=np.where(cl[order] == 1, AXON, MYELIN), s=1.2, lw=0, rasterized=True)
            band = sc[(m, s, "band")]
            a_px.set_title(f"{s}, by size\nk-NN size acc. {float(band['knn_px_acc']):.2f}", fontsize=7, color=INK)
            a_cl.set_title(f"{s}, by class\nk-NN class acc. {float(band['knn_class_acc']):.2f}", fontsize=7, color=INK)
            for a in (a_px, a_cl):
                a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_visible(False)
        axes[i, 0].set_ylabel(HEAT_TITLES.get(key, STYLE[key]["label"]), color=INK)
    cb = fig.colorbar(im, ax=axes[:, [0, 2]], location="bottom", shrink=0.6, pad=0.01, aspect=40)
    ticks = [2.36, 4, 7, 10, 16, 21.3, 50]
    cb.set_ticks(np.log2(ticks)); cb.set_ticklabels([f"{t:g}" for t in ticks])
    cb.set_label("Test pixel size (nm)"); cb.outline.set_visible(False)
    h = [plt.Line2D([], [], ls="none", marker="o", ms=4, mfc=c, mec="none", label=l) for c, l in ((AXON, "Axon"), (MYELIN, "Myelin"))]
    fig.legend(handles=h, loc="lower right", ncol=2, fontsize=7, bbox_to_anchor=(0.9, 0.0))
    fig.savefig(HERE / "fig_representation_umap.pdf", dpi=300)
    fig.savefig(HERE / "fig_representation_umap.png", dpi=200)


if __name__ == "__main__":
    main()
    umap_figure()
