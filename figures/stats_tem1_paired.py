"""Paired comparison on TEM1: multi-resolution model minus canonical resampling, per test pixel size.

    python3 figures/stats_tem1_paired.py

Per image, mean Dice (axon, myelin) averaged over the five fold models; difference per image, then
per mouse (4 test mice) and a 95% interval from a bootstrap that resamples images within each mouse
(10 000 draws; four mice are too few to resample mice themselves). Data: data/tem1_per_image/.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data" / "tem1_per_image"


def load(model):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(DATA / f"{model}_f[0-4].csv")))])
    df["nm"] = (df.pixel_size_um * 1000).round(2)
    df["mean"] = (df.dice_axon_native + df.dice_myelin_native) / 2
    df["subject"] = df.image.str.split("_").str[0]
    return df.groupby(["nm", "subject", "image"])["mean"].mean()


d = (load("multires_fine") - load("control_canonical")).rename("d").reset_index()
rng = np.random.default_rng(0)
rows = []
for nm, g in d.groupby("nm"):
    groups = [s["d"].to_numpy() for _, s in g.groupby("subject")]
    boot = [np.concatenate([x[rng.integers(0, len(x), len(x))] for x in groups]).mean() for _ in range(10_000)]
    per_mouse = g.groupby("subject")["d"].mean()
    rows.append(dict(nm=nm, diff=g.d.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
                     mouse_min=per_mouse.min(), mouse_max=per_mouse.max()))
print(pd.DataFrame(rows).round(4).to_string(index=False))
