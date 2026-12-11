"""Representation results across folds: per-fold values and mean +- SD for single- vs multi-resolution.

    python3 figures/representation_folds.py f01     # folds 0-1 (data/representation/folds/*_f01*)
    python3 figures/representation_folds.py f5      # folds 0-4

Reads the outputs of cka.py, probe.py and umap_embed.py run with control_f* and multires_fine_f* models
(fetched into data/representation/folds/), plus each model's dice.csv. Prints:
  CKA to native (all objects): E5 at 16 nm; D6 at 1, 4, 7, 10, 16 nm
  r per stage: Pearson r between CKA to native and mean Dice, over both models and sizes >= 4 nm, per fold
  probe: best global R^2 per model and the power-spectrum baseline
  UMAP (band 2.36-16 nm): k-NN class accuracy, class silhouette, k-NN pixel-size accuracy at E5 and D3
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
D = HERE / "data" / "representation" / "folds"
TAG = sys.argv[1] if len(sys.argv) > 1 else "f01"
FOLDS = [0, 1] if TAG == "f01" else [0, 1, 2, 3, 4]
MODELS = ["control", "multires_fine"]
STAGES = [f"enc{i}" for i in range(8)] + [f"dec{i}" for i in range(7)]


def cka_to_native():
    out = {}
    for r in csv.DictReader(open(D / f"cka_obj_{TAG}.csv")):
        if r["kind"] != "within" or r["class"] != "all" or not r["cka"] or r["stage_a"] != r["stage_b"]:
            continue
        a, b = float(r["px_a_nm"]), float(r["px_b_nm"])
        if 2.36 in (a, b):
            out[(r["model_a"], r["stage_a"], b if a == 2.36 else a)] = float(r["cka"])
    return out


def dice(model):
    acc = defaultdict(list)
    for r in csv.DictReader(open(D / "dice" / f"{model}.csv")):
        acc[round(float(r["pixel_size_um"]) * 1000, 2)].append((float(r["dice_axon_native"]) + float(r["dice_myelin_native"])) / 2)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def ms(v):
    v = np.array(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def main():
    cka = cka_to_native()
    print(f"== CKA to native (folds {FOLDS})")
    for m in MODELS:
        for st, px in [("enc5", 16.0), ("dec6", 1.0), ("dec6", 4.0), ("dec6", 7.0), ("dec6", 10.0), ("dec6", 16.0)]:
            vals = [cka[(f"{m}_f{f}", st, px)] for f in FOLDS]
            print(f"  {m:14s} {st} {px:5g} nm  {ms(vals)}   per fold {np.round(vals, 3).tolist()}")

    print("== r per stage (CKA vs Dice, both models, sizes >= 4 nm), per fold")
    rs = {}
    for f in FOLDS:
        dc = {m: dice(f"{m}_f{f}") for m in MODELS}
        row = []
        for s in STAGES:
            x, y = [], []
            for m in MODELS:
                for (mm, ss, px), v in cka.items():
                    if mm == f"{m}_f{f}" and ss == s and px >= 4 and px in dc[m]:
                        x.append(v); y.append(dc[m][px])
            row.append(np.corrcoef(x, y)[0, 1])
        rs[f] = row
    R = np.array([rs[f] for f in FOLDS])
    enc, dec = R[:, :8], R[:, 8:]
    print(f"  encoder r range per fold: {[f'{a.min():.2f}-{a.max():.2f}' for a in enc]}")
    print(f"  decoder max r per fold:   {[f'{a.max():.2f}' for a in dec]}")
    print("  mean r per stage:", dict(zip(STAGES, np.round(R.mean(0), 2))))

    print("== probe (global, best stage R^2)")
    for name in (f"probe_all_{TAG}.csv", f"probe_to21_{TAG}.csv"):
        best, base = defaultdict(list), None
        for r in csv.DictReader(open(D / name)):
            if r["level"] != "global":
                continue
            if r["model"] == "baseline":
                base = float(r["r2"]); continue
            best[r["model"]].append((float(r["r2"]), r["stage"]))
        print(f"  {name}: spectrum baseline {base:.3f}")
        for m in MODELS:
            vals = [max(best[f"{m}_f{f}"])[0] for f in FOLDS]
            stages = [max(best[f"{m}_f{f}"])[1] for f in FOLDS]
            print(f"    {m:14s} best R2 {ms(vals)}  at {stages}")

    print("== UMAP scores, band 2.36-16 nm")
    sc = {(r["model"], r["stage"], r["subset"]): r for r in csv.DictReader(open(D / f"umap_{TAG}" / "umap_scores.csv"))}
    for st in ("enc5", "dec3"):
        for m in MODELS:
            rows = [sc[(f"{m}_f{f}", st, "band")] for f in FOLDS]
            print(f"  {m:14s} {st}: class kNN {ms([float(r['knn_class_acc']) for r in rows])}, "
                  f"class silhouette {ms([float(r['sil_class']) for r in rows])}, "
                  f"size kNN {ms([float(r['knn_px_acc']) for r in rows])}")


if __name__ == "__main__":
    main()
