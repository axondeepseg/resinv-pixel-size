"""Dice against test pixel size on TEM1, from the summary tables in figures/data/.

    uv run --no-project --with matplotlib python figures/make_sweep_figures.py

fig_sweep.pdf            main figure: mean Dice of axon and myelin, full range and zoom, for
                         control, multires and canonical resampling (five-fold mean +- SD)
fig_sweep_per_class.pdf  the same models, axon and myelin separately (appendix)
fig_sweep_ablations.pdf  every model on fold 0, including the two resolution ablations
fig_sweep_per_model.pdf  one panel per model (plus per_model/*.png, one file each)

Data: sweep_by_fold.csv (built on the compute server from every results.csv: per model, fold and pixel size,
the mean over test images of axon and myelin Dice and of the resampling ceiling) for the mean
figure; sweep_fivefold.csv and sweep_fold0.csv for the per-class ones. Colours: style.py.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
from style import GRID, INK, MUTED, STYLE  # noqa: E402

MULTIRES_SIZES = [1.18, 2.36, 7, 10, 16]  # headline multi-resolution model (multires_fine)
AXON_FLOOR = 0.472
MEAN_FLOOR = AXON_FLOOR / 2  # predicting everything as axon: axon 0.472, myelin 0
# Robust band on the mean Dice: native accuracy minus 0.02. The three main models all reach 0.906 at
# 2.36 nm, so one line at 0.886 serves for all of them.
MEAN_THRESHOLD = 0.886
# Resampling ceiling (axon), from Table 1; only computed at these sizes.
CEILING = {1.0: 1.000, 2.36: 1.000, 4.93: 0.995, 7.0: 0.994, 10.0: 0.991, 16.0: 0.987, 28.3: 0.976, 50.0: 0.959}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 3.5,
})


def read(name):
    with open(DATA / name, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def setup(ax, cls, train_sizes=MULTIRES_SIZES):
    ax.set_xscale("log")
    ticks = [1, 2, 5, 10, 20, 50]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(0.95, 53)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Test pixel size (nm)")
    ax.set_ylabel(f"{cls} Dice")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in train_sizes:
        ax.axvline(s, color=GRID, lw=0.8, zorder=0)
    ax.axvline(2.36, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)


def references(ax, cls):
    if cls == "Axon":
        xs = sorted(CEILING)
        ax.plot(xs, [CEILING[x] for x in xs], color=MUTED, lw=0.9, ls=(0, (1, 1.5)), marker=None,
                label="Resampling ceiling")
        ax.axhline(AXON_FLOOR, color=MUTED, lw=0.9, ls=(0, (4, 2)), label="All-axon floor")


def line(ax, x, y, key, sd=None, **kw):
    st = STYLE[key]
    if sd is not None:
        ax.fill_between(x, [a - b for a, b in zip(y, sd)], [a + b for a, b in zip(y, sd)],
                        color=st["color"], alpha=0.18, lw=0)
    style = dict(color=st["color"], ls=st["ls"], marker=st["marker"], label=st["label"],
                 markeredgecolor="white", markeredgewidth=0.4)
    style.update(kw)
    ax.plot(x, y, **style)


def mean_dice_table():
    """Per model and pixel size: five-fold mean and SD of the mean Dice (axon + myelin) / 2,
    and the mean resampling ceiling. Also written to sweep_mean.csv for the tables."""
    per = defaultdict(list)
    ceil = defaultdict(list)
    with open(DATA / "sweep_by_fold.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            nm = float(r["nm"])
            per[(r["model"], nm)].append((float(r["axon"]) + float(r["myelin"])) / 2)
            ceil[nm].append((float(r["ceil_axon"]) + float(r["ceil_myelin"])) / 2)
    nms = sorted(ceil)
    out = {"nm": nms, "ceiling": [mean(ceil[n]) for n in nms]}
    for m in ("control", "multires", "multires_fine", "canonical"):
        out[m] = [mean(per[(m, n)]) for n in nms]
        out[f"{m}_sd"] = [stdev(per[(m, n)]) for n in nms]
    with open(DATA / "sweep_mean.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(out))
        w.writerows(zip(*[[round(v, 4) for v in col] for col in out.values()]))
    return out


def main_figure():
    """Main text: the three models compared in the paper over the practical range (1 to 21.3 nm)."""
    t = mean_dice_table()
    keep = [i for i, n in enumerate(t["nm"]) if n <= 21.3 + 1e-6]
    sub = {k: [v[i] for i in keep] for k, v in t.items()}
    fig, (top, bot) = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True,
                                   gridspec_kw=dict(width_ratios=[1, 1.45]))
    fig.get_layout_engine().set(wspace=0.12)  # room for the zoom connectors
    zoom = (0.85, 0.914)
    for ax in (top, bot):
        setup(ax, "Mean")
        ax.set_xlim(0.95, 23)
        ax.xaxis.set_major_locator(FixedLocator([1, 2.36, 5, 10, 21.3]))
        ax.set_xticklabels(["1", "2.36", "5", "10", "21.3"])
    # Smooth monotone scale through fixed points: the accurate top (0.8 to 1) gets about half the height,
    # 0.4 to 0.8 is squeezed, the collapsed bottom keeps some room.
    from scipy.interpolate import PchipInterpolator
    fwd = PchipInterpolator([0.0, 0.1, 0.4, 0.8, 1.0], [-0.1, 0.0, 0.25, 0.55, 1.0], extrapolate=True)
    grid = np.linspace(-0.2, 1.2, 4001)
    inv = lambda v: np.interp(v, fwd(grid), grid)
    top.set_yscale("function", functions=(fwd, inv))
    top.set_ylim(0.1, 0.95)
    top.yaxis.set_major_locator(FixedLocator([0.2, 0.4, 0.6, 0.8, 0.9]))
    top.yaxis.set_minor_locator(NullLocator())
    bot.set_ylim(*zoom); bot.set_ylabel("Mean Dice (zoom)")
    # Zoom panel: y axis on the right, so the zoom connectors run through empty space.
    bot.yaxis.tick_right(); bot.yaxis.set_label_position("right")
    bot.spines["right"].set_visible(True); bot.spines["left"].set_visible(True); bot.spines["left"].set_color(MUTED); bot.spines["left"].set_linewidth(0.6)
    top.set_title("Full scale", fontsize=8, loc="left", color=INK)
    bot.set_title("Zoom on the shaded strip", fontsize=8, loc="left", color=INK)
    top.axhspan(*zoom, color=GRID, alpha=0.5, lw=0, zorder=0)
    top.axhspan(*zoom, fill=False, edgecolor=MUTED, lw=0.6, zorder=1)
    # Zoom connectors: from the right corners of the shaded strip to the left corners of the zoom panel.
    from matplotlib.patches import ConnectionPatch
    for y_strip, y_panel in ((zoom[1], 1.0), (zoom[0], 0.0)):
        fig.add_artist(ConnectionPatch(xyA=(23, y_strip), coordsA=top.transData, xyB=(0.0, y_panel),
                                       coordsB=bot.transAxes, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0))
    # Left: what users get (single- vs multi-resolution). Right: multi-resolution against the expert fix,
    # canonical resampling drawn as a faint reference line.
    small = dict(ms=2.4, lw=1.2, markeredgewidth=0.3)
    line(top, sub["nm"], sub["canonical"], "canonical", None, lw=1.1, ls="--", marker=None, alpha=0.7)
    for key in ("control", "multires_fine"):
        line(top, sub["nm"], sub[key], key, sub[f"{key}_sd"], **small)
    line(bot, sub["nm"], sub["canonical"], "canonical", None, lw=1.1, ls="--", marker=None, alpha=0.7)
    line(bot, sub["nm"], sub["control"], "control", sub["control_sd"], **small)
    line(bot, sub["nm"], sub["multires_fine"], "multires_fine", sub["multires_fine_sd"], **small)
    bot.axhline(MEAN_THRESHOLD, color=MUTED, lw=0.7, ls=":")
    bot.text(5.8, MEAN_THRESHOLD - 0.0012, "robust-band threshold\n(native − 0.02)", fontsize=6.5, color=MUTED, va="top", ha="left")
    h, l = top.get_legend_handles_labels()
    hb, lb = bot.get_legend_handles_labels()
    h += [hh for hh, ll in zip(hb, lb) if ll not in l]; l += [ll for ll in lb if ll not in l]
    order = [STYLE[k]["label"] for k in ("control", "multires_fine", "canonical")]
    h, l = zip(*sorted(zip(h, l), key=lambda x: order.index(x[1])))
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7)
    fig.savefig(HERE / "fig_sweep.pdf")
    fig.savefig(HERE / "fig_sweep.png", dpi=300)
    plt.close(fig)


def full_figure():
    """Appendix: the whole sweep to 50 nm, with the model without the 1.18 nm copy and the ceiling."""
    t = mean_dice_table()
    fig, (top, bot) = plt.subplots(2, 1, figsize=(7.0, 4.3), sharex=True, constrained_layout=True,
                                   gridspec_kw=dict(height_ratios=[1.25, 1]))
    zoom = (0.86, 0.915)
    setup(top, "Mean"); top.set_xlabel("")
    setup(bot, "Mean"); bot.set_ylim(*zoom); bot.set_ylabel("Mean Dice (zoom)")
    top.plot(t["nm"], t["ceiling"], color=MUTED, lw=0.9, ls=(0, (1, 1.5)), label="Resampling ceiling")
    top.axhline(MEAN_FLOOR, color=MUTED, lw=0.9, ls=(0, (4, 2)), label="All-axon floor")
    top.axhspan(*zoom, color=GRID, alpha=0.5, lw=0, zorder=0)
    for key in ("control", "multires", "multires_fine", "canonical"):
        for ax in (top, bot):
            line(ax, t["nm"], t[key], key, None if key == "multires" else t[f"{key}_sd"])
    bot.axhline(MEAN_THRESHOLD, color=MUTED, lw=0.7, ls=":")
    bot.text(1.0, MEAN_THRESHOLD + 0.0008, "robust-band threshold (native − 0.02)", fontsize=6.5, color=MUTED, va="bottom")
    h, l = top.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7)
    fig.savefig(HERE / "fig_sweep_full.pdf")
    fig.savefig(HERE / "fig_sweep_full.png", dpi=200)
    plt.close(fig)


def per_class_figure():
    five = read("sweep_fivefold.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)
    for ax, cls, c in zip(axes, ["Axon", "Myelin"], ["axon", "myelin"]):
        setup(ax, cls)
        references(ax, cls)
        line(ax, five["nm"], five[f"control_{c}"], "control", five[f"control_{c}_sd"])
        line(ax, five["nm"], five[f"multires_{c}"], "multires", five[f"multires_{c}_sd"])
        line(ax, five["nm"], five[f"canonical_{c}"], "canonical", five[f"canonical_{c}_sd"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, fontsize=7)
    fig.savefig(HERE / "fig_sweep_per_class.pdf")
    fig.savefig(HERE / "fig_sweep_per_class.png", dpi=200)
    plt.close(fig)


ABLATION_PANELS = [
    ("Spacing: two training sizes", [("multires_gap7", "Gap ×3.0 (2.36, 7 nm)"), ("multires_gap10", "Gap ×4.2 (2.36, 10 nm)"),
                                     ("multires2", "Gap ×6.8 (2.36, 16 nm)")]),
    ("Range: four training sizes", [("multires_to7", "Up to 7 nm"), ("multires_to10", "Up to 10 nm")]),
    ("Fine copy and native share", [("multires", "Without the 1.18 nm copy"),
                                    ("multires_native3", "No fine copy, native ×3")]),
]


def ablation_figure():
    """Fold 0, mean Dice: one panel per question, each with the single- and multi-resolution models."""
    per = defaultdict(dict)
    with open(DATA / "sweep_by_fold.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["fold"] == "0":
                per[r["model"]][float(r["nm"])] = (float(r["axon"]) + float(r["myelin"])) / 2
    nms = sorted(per["control"])
    f0 = {"nm": nms}
    m0 = {k: [per[k][n] for n in nms] for k in per}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, constrained_layout=True)
    for ax, (title, items) in zip(axes, ABLATION_PANELS):
        setup(ax, "Mean", [])
        ax.axhline(MEAN_THRESHOLD, color=MUTED, lw=0.6, ls=":")
        for key in ("control", "multires_fine"):
            st = STYLE[key]
            ax.plot(f0["nm"], m0[key], color=st["color"], ls=st["ls"], lw=1.1, alpha=0.8, label=st["label"])
        for key, lab in items:
            st = STYLE[key]
            ax.plot(f0["nm"], m0[key], color=st["color"], ls=st["ls"], marker=st["marker"], markersize=3,
                    markeredgecolor="white", markeredgewidth=0.4, label=lab)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.legend(loc="lower left", fontsize=6)
        if ax is not axes[0]:
            ax.set_ylabel("")
    fig.savefig(HERE / "fig_sweep_ablations.pdf")
    fig.savefig(HERE / "fig_sweep_ablations.png", dpi=200)
    plt.close(fig)


# Per-model view: one panel per model, axon (solid) and myelin (dashed) in the model's colour, with
# its own training sizes marked. Five-fold mean +- SD where five folds exist, fold 0 otherwise.
PER_MODEL = [
    ("control", [2.36], "five folds"),
    ("canonical", [2.36], "five folds"),
    ("multires", MULTIRES_SIZES, "five folds"),
    ("multires2", [2.36, 16], "fold 0"),
    ("multires_to7", [2.36, 3.39, 4.87, 7], "fold 0"),
]


def per_model_panel(ax, key, sizes, source, five, f0):
    setup(ax, "", sizes)
    ax.set_ylabel("Dice")
    for s in sizes:
        ax.plot([s], [0.015], marker="^", color=STYLE[key]["color"], ms=5, clip_on=False, zorder=5)
    ax.axhline(AXON_FLOOR, color=MUTED, lw=0.8, ls=(0, (4, 2)))
    st = STYLE[key]
    for cls, ls in (("axon", "-"), ("myelin", "--")):
        if source == "five folds":
            x, y, sd = five["nm"], five[f"{key}_{cls}"], five[f"{key}_{cls}_sd"]
            ax.fill_between(x, [a - b for a, b in zip(y, sd)], [a + b for a, b in zip(y, sd)],
                            color=st["color"], alpha=0.18, lw=0)
        else:
            x, y = f0["nm"], f0[f"{key}_{cls}"]
        ax.plot(x, y, color=st["color"], ls=ls, marker=st["marker"], markersize=3,
                markeredgecolor="white", markeredgewidth=0.4, label=cls.capitalize())
    sizes_txt = ", ".join(f"{s:g}" for s in sizes)
    ax.set_title(f"{st['label']} ({source})\ntrained at {sizes_txt} nm", fontsize=8, loc="left", color=INK)
    ax.legend(loc="lower left", fontsize=7)


def per_model_figures():
    five, f0 = read("sweep_fivefold.csv"), read("sweep_fold0.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), constrained_layout=True)
    for ax, (key, sizes, source) in zip(axes.flat, PER_MODEL):
        per_model_panel(ax, key, sizes, source, five, f0)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.02, 0.5, "Solid: axon, dashed: myelin.\nTriangles and grey lines:\ntraining pixel sizes.\n"
                       "Dashed grey: all-axon floor (0.472).\nShading: $\\pm$ 1 SD over folds.",
                       fontsize=7.5, color=MUTED, va="center", transform=axes.flat[-1].transAxes)
    fig.savefig(HERE / "fig_sweep_per_model.pdf")
    fig.savefig(HERE / "fig_sweep_per_model.png", dpi=200)
    out = HERE / "per_model"
    out.mkdir(exist_ok=True)
    for key, sizes, source in PER_MODEL:
        fig, ax = plt.subplots(figsize=(4.2, 3.0), constrained_layout=True)
        per_model_panel(ax, key, sizes, source, five, f0)
        fig.savefig(out / f"{key}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    # Threshold of the zoom panels: native mean Dice of the multi-resolution model minus 0.02, from the data.
    _t = mean_dice_table()
    _i = min(range(len(_t["nm"])), key=lambda i: abs(_t["nm"][i] - 2.36))
    MEAN_THRESHOLD = _t["multires_fine"][_i] - 0.02
    print(f"robust-band threshold {MEAN_THRESHOLD:.4f}")
    main_figure()
    full_figure()
    per_class_figure()
    ablation_figure()
    per_model_figures()
