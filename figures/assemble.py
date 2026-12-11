"""Assemble five-fold mosaic results into the scratch copy of figures/data, then swap names so the
existing scripts treat the mosaic model as "multires_fine" (Multi-resolution).

    python3 assemble.py <incoming_dir>

incoming_dir/<dataset>/<model>_f<k>.csv, datasets: tem1, tem2, tem2release (results.csv from the cluster runs, renamed).
Fold 0 of the mosaic model comes from figures/data/mosaic_runs (run on another machine).
Old multires_fine -> multires_fine_nomosaic. Gap ablation folds (multires_gap10, multires2) are added to
sweep_by_fold.csv when present.
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

W = Path(__file__).parent
D = W / "data"
INC = Path(sys.argv[1])
MOS = "multires_fine_mosaic"


def place(ds, local_dir, fold0_src):
    """Copy mosaic folds into local_dir as MOS_f<k>.csv; return the folds present."""
    folds = []
    src0 = D / "mosaic_runs" / fold0_src
    if src0.exists():
        shutil.copy(src0, local_dir / f"{MOS}_f0.csv"); folds.append(0)
    for k in range(1, 5):
        p = INC / ds / f"{MOS}_f{k}.csv"
        if p.exists():
            shutil.copy(p, local_dir / f"{MOS}_f{k}.csv"); folds.append(k)
    return folds


folds = {}
folds["tem1"] = place("tem1", D / "tem1_per_image", "tem1_multires_fine_mosaic_f0.csv")
folds["tem2"] = place("tem2", D / "tem2", "tem2_multires_fine_mosaic_f0.csv")
folds["tem2release"] = place("tem2release", D / "tem2release", "tem2release_multires_fine_mosaic_f0.csv")
# Fig. 4 script reads mosaic_runs/{tem2,tem2release}_multires_fine_mosaic_f<k>.csv
for ds in ("tem2", "tem2release"):
    for k in folds[ds]:
        shutil.copy(D / ds / f"{MOS}_f{k}.csv", D / "mosaic_runs" / f"{ds}_{MOS}_f{k}.csv")
print("mosaic folds:", folds)

# Name swap in the per-image folders: old -> multires_fine_nomosaic, mosaic -> multires_fine.
for ds in ("tem1_per_image", "tem2", "tem2release"):
    for k in range(5):
        old = D / ds / f"multires_fine_f{k}.csv"
        if old.exists():
            old.rename(D / ds / f"multires_fine_nomosaic_f{k}.csv")
    for k in range(5):
        new = D / ds / f"{MOS}_f{k}.csv"
        if new.exists():
            new.rename(D / ds / f"multires_fine_f{k}.csv")


def sweep_rows(path, model, fold):
    d = pd.read_csv(path)
    d["nm"] = (d.pixel_size_um * 1000).round(2)
    g = d.groupby("nm")
    out = pd.DataFrame({
        "nm": g.size().index,
        "axon": g.dice_axon_native.mean().round(4).values,
        "myelin": g.dice_myelin_native.mean().round(4).values,
        "n_axon": g.dice_axon_native.count().values,
        "n_myelin": g.dice_myelin_native.count().values,
        "ceil_axon": g.dice_axon_interp_baseline.mean().round(4).values,
        "ceil_myelin": g.dice_myelin_interp_baseline.mean().round(4).values,
    })
    out["model"] = model; out["fold"] = fold
    return out


s = pd.read_csv(D / "sweep_by_fold.csv")
s.loc[s.model == "multires_fine", "model"] = "multires_fine_nomosaic"
new = [sweep_rows(D / "tem1_per_image" / f"multires_fine_f{k}.csv", "multires_fine", k) for k in folds["tem1"]]
for key in ("multires_gap10", "multires2"):
    for k in range(1, 5):
        p = INC / "tem1" / f"{key}_f{k}.csv"
        if p.exists():
            new.append(sweep_rows(p, key, k))
            print("ablation fold", key, k)
s = pd.concat([s] + new, ignore_index=True)
s["nm"] = s.nm.map(lambda x: float(f"{x:.2f}"))
s.to_csv(D / "sweep_by_fold.csv", index=False)
print("sweep_by_fold rows:", len(s), dict(s.groupby("model").fold.nunique()))
