"""Figures for the MIDL version (midl/resinv_midl.tex) that replace its tables with visuals.

    python3 figures/make_conference_figures.py

fig_bands.pdf          every model as one strip across the 25 test pixel sizes, coloured by mean
                       Dice, with its robust band outlined and its training sizes marked. Replaces
                       the main and ablation tables; the range and spacing rules read off directly.
fig_native_metadata.pdf (a) TEM2, acquired natively at 4.93 nm: mean Dice against test pixel size,
                       five folds. (b) Canonical resampling told a wrong pixel size: mean Dice
                       against the error factor k, over the true pixel sizes tested (fold 0).

Data: data/sweep_by_fold.csv, data/tem2/*.csv, data/metadata_error/*.csv. Colours: style.py.
Robust band as in the paper: mean of axon and myelin Dice >= the model's value at the native
2.36 nm minus 0.02 (five-fold mean for the three main models, fold 0 for the ablations).
`python3 figures/make_conference_figures.py --thresholds` prints the bands for other tolerances.
"""
import csv
import glob
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib.legend_handler import HandlerBase
import matplotlib.patheffects as pe

HERE = Path(__file__).parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
from style import ABLATION_DARK, GRID, INK, MUTED, STYLE  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 3.5,
})

NATIVE, BAND_DROP = 2.36, 0.02  # robust band: mean Dice >= native - BAND_DROP
# Models trained on a continuous range of pixel sizes (online rescaling) instead of discrete copies.
CONTINUOUS_RANGE = {"scaleaug_wide": (1.18, 16.0)}
RANGE_STYLE = dict(color="white", lw=2.2, solid_capstyle="round",
                   path_effects=[pe.Stroke(linewidth=3.6, foreground=INK), pe.Normal()])
ALL_AXON_FLOOR = 0.236  # mean Dice of labelling everything as axon (axon 0.472, myelin 0)

# (sweep model key, label, training sizes, five-fold?)
BAND_ROWS = [
    ("control", "Single-resolution", [2.36], True),
    ("multires_fine", "Multi-resolution", [1.18, 2.36, 7, 10, 16], True),
    ("canonical", "Canonical resampling (pixel size given)", [2.36], True),
    None,
    ("multires", "Without the 1.18 nm copy", [2.36, 7, 10, 16], True),
    ("scaleaug_wide", "Continuous rescaling", [], False),
    ("multires_gap7", "Gap $\\times$3.0: 2.36, 7 nm", [2.36, 7], False),
    ("multires_gap10", "Gap $\\times$4.2: 2.36, 10 nm", [2.36, 10], True),
    ("multires2", "Gap $\\times$6.8: 2.36, 16 nm", [2.36, 16], True),
    ("multires_to7", "Range: 4 sizes up to 7 nm", [2.36, 3.39, 4.87, 7], False),
    ("multires_to10", "Range: 4 sizes up to 10 nm", [2.36, 3.82, 6.18, 10], False),
]

CMAP = LinearSegmentedColormap.from_list("dice", ["#f6f5f0", "#bfe3d9", "#3a9e8b", "#00302a"])


def log_axis(ax, lo, hi, ticks):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(lo, hi)


def sweep_curves():
    """{model: {nm: mean Dice}}: five-fold mean for the main models, fold 0 for ablations."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(DATA / "sweep_by_fold.csv")):
        acc[r["model"]][float(r["nm"])].append((int(r["fold"]), (float(r["axon"]) + float(r["myelin"])) / 2))
    out = {}
    for row in BAND_ROWS:
        if row is None:
            continue
        key, _, _, five = row
        out[key] = {nm: float(np.mean([v for f, v in vals if five or f == 0])) for nm, vals in acc[key].items()}
    return out


class _BracketHandler(HandlerBase):
    """Legend key drawn as the band bracket of the plot: a bar with its two ends turned down."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        y0, y1 = height * 0.25 - ydescent, height * 0.75 - ydescent
        line = plt.Line2D([-xdescent, -xdescent, width - xdescent, width - xdescent], [y0, y1, y1, y0],
                          color=INK, lw=1.1, solid_capstyle="butt", solid_joinstyle="miter", transform=trans)
        return [line]


def bands_figure():
    curves = sweep_curves()
    sizes = np.array(sorted(next(iter(curves.values()))))
    edges = np.sqrt(sizes[1:] * sizes[:-1])
    edges = np.concatenate([[sizes[0] ** 2 / edges[0]], edges, [sizes[-1] ** 2 / edges[-1]]])
    rows = [r for r in BAND_ROWS]
    fig, ax = plt.subplots(figsize=(7.0, 3.4), constrained_layout=True)
    y, yticks, ylabels = 0, [], []
    for row in rows:
        if row is None:
            y += 0.6
            continue
        key, label, train, five = row
        c = curves[key]
        vals = np.array([c[s] for s in sizes])
        for j in range(len(sizes)):
            ax.add_patch(plt.Rectangle((edges[j], y - 0.4), edges[j + 1] - edges[j], 0.8,
                                       color=CMAP(np.clip((vals[j] - 0.2) / (0.92 - 0.2), 0, 1)), lw=0))
        ok = vals >= c[NATIVE] - BAND_DROP
        j = 0
        while j < len(sizes):  # outline each contiguous band segment
            if ok[j]:
                k = j
                while k + 1 < len(sizes) and ok[k + 1]:
                    k += 1
                yb = y - 0.52  # bracket just above the strip
                ax.plot([edges[j], edges[j], edges[k + 1], edges[k + 1]], [yb + 0.1, yb, yb, yb + 0.1],
                        color=INK, lw=1.1, solid_capstyle="butt", zorder=4)
                lo, hi = sizes[j], sizes[k]
                j = k + 1
            else:
                j += 1
        ax.plot(train, [y] * len(train), ls="none", marker="o", ms=4.2, mfc="white", mec=INK, mew=0.9, zorder=5)
        if key in CONTINUOUS_RANGE:  # sampled range of an online-rescaling model
            ax.plot(CONTINUOUS_RANGE[key], [y, y], zorder=5, **RANGE_STYLE)
        seg = [(sizes[a], sizes[b]) for a, b in _segments(ok)]
        txt = "; ".join(f"{a:.3g}–{b:.3g}" for a, b in seg)
        ax.text(edges[-1] * 1.04, y, txt + " nm", va="center", ha="left", fontsize=7, color=INK)
        yticks.append(y); ylabels.append(label + ("" if five else " (fold 0)"))
        y += 1.15
    ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=7.5, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.35, -0.75)
    log_axis(ax, edges[0], edges[-1], [1, 2, 5, 10, 20, 50])
    ax.set_xlabel("Test pixel size (nm)")
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0.2, 0.92))
    cb = fig.colorbar(sm, ax=ax, location="bottom", shrink=0.35, aspect=30, pad=0.02)
    cb.set_label("Mean Dice (axon, myelin)", fontsize=7); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5)
    h = [plt.Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec=INK, label="training pixel size"),
         plt.Line2D([], [], color=INK, lw=1.1, label="robust band (≥ native − 0.02)"),
         plt.Line2D([], [], label="sampled range", **RANGE_STYLE)]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=7, handlelength=1.6, columnspacing=1.2,
              borderaxespad=0.2, handler_map={h[1]: _BracketHandler()})
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_bands.{ext}", dpi=300)
    plt.close(fig)


def _segments(ok):
    segs, j = [], 0
    while j < len(ok):
        if ok[j]:
            k = j
            while k + 1 < len(ok) and ok[k + 1]:
                k += 1
            segs.append((j, k)); j = k + 1
        else:
            j += 1
    return segs


def tem2_curves():
    """{key: {nm: (mean, sd) over five folds}} of the per-fold mean over the 21 TEM2 images."""
    per = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(str(DATA / "tem2" / "*.csv")):
        name = os.path.basename(f)[:-4]
        model, _ = name.rsplit("_f", 1)
        acc = defaultdict(list)
        for r in csv.DictReader(open(f)):
            acc[round(float(r["pixel_size_um"]) * 1000, 2)].append(
                (float(r["dice_axon_native"]) + float(r["dice_myelin_native"])) / 2)
        for nm, v in acc.items():
            per[model][nm].append(np.mean(v))
    key = {"control": "control", "multires": "multires", "multires_fine": "multires_fine",
           "control_canonical": "canonical", "multires_canonical": "hybrid"}
    return {key[m]: {nm: (np.mean(v), np.std(v, ddof=1)) for nm, v in d.items()} for m, d in per.items() if m in key}


def metadata_curve(model):
    """{k: (mean, min, max)} over the true pixel sizes tested (fold 0), of the mean Dice over 30 images.
    model: "control" (canonical resampling to 2.36 nm) or "multires" (hybrid, resampling to 6.06 nm)."""
    out = {}
    for f in glob.glob(str(DATA / "metadata_error" / f"{model}_canonical_err*_f0.csv")):
        k = float(os.path.basename(f).split("err")[1].split("_f0")[0])
        acc = defaultdict(list)
        for r in csv.DictReader(open(f)):
            acc[round(float(r["pixel_size_um"]) * 1000, 2)].append(
                (float(r["dice_axon_native"]) + float(r["dice_myelin_native"])) / 2)
        means = [np.mean(v) for v in acc.values()]
        out[k] = (np.mean(means), np.min(means), np.max(means))
    true_nm = sorted(acc)
    # k = 1: the same method without error, at the same true sizes
    if model == "control":
        c0 = {float(r["nm"]): (float(r["axon"]) + float(r["myelin"])) / 2
              for r in csv.DictReader(open(DATA / "sweep_by_fold.csv")) if r["model"] == "canonical" and r["fold"] == "0"}
    else:
        acc = defaultdict(list)
        for r in csv.DictReader(open(DATA / "hybrid" / "multires_canonical_f0_tem1.csv")):
            acc[round(float(r["pixel_size_um"]) * 1000, 2)].append(
                (float(r["dice_axon_native"]) + float(r["dice_myelin_native"])) / 2)
        c0 = {nm: np.mean(v) for nm, v in acc.items()}
    m1 = [c0[nm] for nm in true_nm]
    out[1.0] = (np.mean(m1), np.min(m1), np.max(m1))
    return out, true_nm


def estimation():
    """{set: {true_nm: (median k, q25, q75)}} of the gradient-boosting estimate / true pixel size."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(DATA / "px_estimation" / "predictions.csv")):
        acc[r["set"]][float(r["true_nm"])].append(float(r["est_hgb_nm"]) / float(r["true_nm"]))
    return {s: {nm: (np.median(v), np.percentile(v, 25), np.percentile(v, 75)) for nm, v in d.items()}
            for s, d in acc.items()}


def native_metadata_figure():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.0, 2.55), constrained_layout=True)

    t2 = tem2_curves()
    for key in ("control", "multires_fine", "canonical"):
        if key not in t2:  # TEM2 of a model not run yet
            continue
        st = STYLE[key]
        xs = sorted(t2[key]); m = np.array([t2[key][x][0] for x in xs]); sd = np.array([t2[key][x][1] for x in xs])
        a.fill_between(xs, m - sd, m + sd, color=st["color"], alpha=0.15, lw=0)
        a.plot(xs, m, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3, lw=1.2, label=st["label"])
    a.axvline(4.93, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
    a.text(4.93 / 1.05, 0.62, "native", fontsize=6.5, color=MUTED, va="bottom", ha="right")
    log_axis(a, 2.2, 23, [2.36, 4.93, 10, 21.3])
    a.set_ylim(0.2, 1.0); a.set_xlabel("Test pixel size (nm)"); a.set_ylabel("Mean Dice")
    a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    a.set_title("TEM2, acquired at 4.93 nm", fontsize=8, color=INK, loc="left")
    a.legend(loc="lower left", fontsize=5.8, handlelength=2.2)

    b.axvspan(0.67, 1.5, color=STYLE["canonical"]["color"], alpha=0.10, lw=0, zorder=0)
    for model, key in (("control", "canonical"),):
        mc, true_nm = metadata_curve(model)
        ks = sorted(mc); st = STYLE[key]
        m = np.array([mc[k][0] for k in ks]); lo = np.array([mc[k][1] for k in ks]); hi = np.array([mc[k][2] for k in ks])
        b.fill_between(ks, lo, hi, color=st["color"], alpha=0.15, lw=0)
        b.plot(ks, m, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3, lw=1.2)
    b.axhline(ALL_AXON_FLOOR, color=MUTED, lw=0.9, ls=(0, (4, 2)))
    # right of the tolerated column, where the curve is still high (it overlaps the curve at the left end)
    b.text(1.75, ALL_AXON_FLOOR + 0.015, "all-axon floor", fontsize=6, color=MUTED, ha="left")
    log_axis(b, 0.09, 11, [0.1, 0.3, 1, 3, 10])
    b.set_xticklabels(["×0.1", "×0.3", "×1", "×3", "×10"])
    b.set_ylim(0.2, 1.0); b.set_xlabel("Pixel size given / true")
    b.grid(axis="y", color=GRID, lw=0.6); b.set_axisbelow(True)
    b.set_title("Wrong pixel-size metadata (TEM1)", fontsize=8, color=INK, loc="left")
    b.text(1.0, 0.30, "tolerated\nrange", fontsize=5.5, color=MUTED, ha="center", va="center")

    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.14, 1.07, letter, transform=ax.transAxes, fontweight="bold", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_native_metadata.{ext}", dpi=300)
    plt.close(fig)


def estimation_figure():
    """Appendix: pixel size estimated from the image (power-spectrum regressor), as a ratio to the true one."""
    fig, c = plt.subplots(figsize=(4.2, 2.6), constrained_layout=True)
    est = estimation()
    c.axhspan(0.67, 1.5, color=STYLE["canonical"]["color"], alpha=0.10, lw=0, zorder=0)
    c.axhline(1, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
    for name, label, mk, col in (("tem1_test", "TEM1 test mice", "o", INK), ("tem2_roi", "TEM2 (21 test images)", "s", MUTED)):
        d = est[name]; xs = sorted(d)
        med = np.array([d[x][0] for x in xs]); q1 = np.array([d[x][1] for x in xs]); q3 = np.array([d[x][2] for x in xs])
        c.errorbar(xs, med, yerr=[med - q1, q3 - med], color=col, marker=mk, ms=3, lw=0.9, capsize=1.5, label=label)
    log_axis(c, 0.9, 55, [1, 2.36, 4.93, 10, 21.3, 50])
    c.set_xticklabels(["1", "2.36", "4.93", "10", "21.3", "50"])
    c.set_yscale("log"); c.set_ylim(0.2, 8)
    c.yaxis.set_major_locator(FixedLocator([0.3, 0.67, 1, 1.5, 3, 6])); c.yaxis.set_minor_locator(NullLocator())
    c.set_yticklabels(["×0.3", "×0.67", "×1", "×1.5", "×3", "×6"])
    c.set_xlabel("True pixel size (nm)"); c.set_ylabel("Estimated / true")
    c.legend(loc="lower right", fontsize=6)
    c.text(52, 1.5 * 1.04, "tolerated by canonical resampling", fontsize=6, color=MUTED, ha="right", va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_px_estimation.{ext}", dpi=300)
    plt.close(fig)


def threshold_table(drops=(0.01, 0.02, 0.03)):
    """Robust band of every model for several tolerances (appendix sensitivity table)."""
    curves = sweep_curves()
    sizes = np.array(sorted(next(iter(curves.values()))))
    for row in BAND_ROWS:
        if row is None:
            continue
        key, label = row[0], row[1]
        vals = np.array([curves[key][s] for s in sizes])
        cells = []
        for d in drops:
            seg = _segments(vals >= curves[key][NATIVE] - d)
            cells.append(", ".join(f"{sizes[a]:.3g}–{sizes[b]:.3g}" for a, b in seg))
        print(f"{label:45s} " + " | ".join(f"{c:22s}" for c in cells))


if __name__ == "__main__":
    if "--thresholds" in sys.argv:
        threshold_table()
        sys.exit()
    bands_figure()
    native_metadata_figure()
    estimation_figure()
