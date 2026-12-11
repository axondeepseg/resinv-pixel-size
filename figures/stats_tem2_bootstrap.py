"""Paired bootstrap over TEM2 mice: multi-resolution model minus canonical resampling at native 4.93 nm.

    python3 figures/stats_tem2_bootstrap.py

Per image, mean Dice (axon, myelin) averaged over the five fold models; differences resampled by
whole mouse (10 000 draws). Data: data/tem2/{multires_fine,control_canonical}_f*.csv.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data" / "tem2"


def load(model, px=4.93):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(DATA / f"{model}_f[0-4].csv")))])
    df = df[(df.pixel_size_um * 1000).round(2) == px]
    df["mean"] = (df.dice_axon_native + df.dice_myelin_native) / 2
    df["subject"] = df.image.str.split("_").str[0]
    return df.groupby(["subject", "image"])["mean"].mean()


d = (load("multires_fine") - load("control_canonical")).rename("d").reset_index()
per_subject = d.groupby("subject")["d"].mean()
groups = [g.to_numpy() for _, g in d.groupby("subject")["d"]]
rng = np.random.default_rng(0)
boot = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(10_000)]
print(per_subject.round(3).to_string())
print(f"difference {d.d.mean():+.4f}, 95% CI [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]")
