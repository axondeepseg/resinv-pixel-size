"""Every number the five-fold update needs, as paste-ready LaTeX rows (run after assemble.py and the figure scripts).

    python3 report.py > report.md
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).parent / "data"
S = pd.read_csv(D / "sweep_by_fold.csv")
S["m"] = (S.axon + S.myelin) / 2
NAME = {"control": "Single-resolution", "multires_fine": "Multi-resolution", "canonical": "Canonical resampling",
        "multires_fine_nomosaic": "Without mosaics", "multires_gap10": "Gap $\\times$4.2", "multires2": "Gap $\\times$6.8"}


def f3(x):
    return f"{x:.3f}"


def nmfmt(x):
    return {12.13: "12.1", 13.93: "13.9"}.get(round(x, 2), f"{x:.2f}" if x < 10 else f"{x:.1f}")


def curve(model, folds=None):
    d = S[S.model == model]
    if folds is not None:
        d = d[d.fold.isin(folds)]
    return d.groupby("nm").m.mean(), d.groupby("nm").m.std(ddof=1), sorted(d.fold.unique())


def band(c, tol=0.02, nat=2.36):
    """Contiguous band around native; dagger if an edge is decided by less than 0.002 (inside or outside)."""
    thr = c[nat] - tol; xs = list(c.index); i = xs.index(nat); lo = hi = i
    while lo > 0 and c.iloc[lo - 1] >= thr: lo -= 1
    while hi < len(xs) - 1 and c.iloc[hi + 1] >= thr: hi += 1
    margins = [c.iloc[lo] - thr, c.iloc[hi] - thr]
    if lo > 0: margins.append(thr - c.iloc[lo - 1])
    if hi < len(xs) - 1: margins.append(thr - c.iloc[hi + 1])
    close = min(margins) < 0.002
    return xs[lo], xs[hi], close, min(margins)


def band_str(c, tol=0.02):
    lo, hi, close, _ = band(c, tol)
    return f"{nmfmt(lo)}--{nmfmt(hi)}" + ("$^{\\dagger}$" if close else "")


out = []
p = out.append
p("# Five-fold update: numbers and paste-ready rows\n")
for k in ("control", "multires_fine", "canonical", "multires_fine_nomosaic", "multires_gap10", "multires2"):
    p(f"- folds for {k}: {curve(k)[2]}")

# ---------------- Table 1 (TEM1)
T1 = [1.0, 2.36, 4.93, 7.0, 10.0, 16.0, 28.3, 50.0]


def tem2_31(model):
    """Per-image mean Dice on all 31 TEM2 images (21 regions + 10 release images), per fold."""
    fr = []
    for f in sorted(glob.glob(str(D / "tem2" / f"{model}_f[0-4].csv"))) + sorted(glob.glob(str(D / "tem2release" / f"{model}_f[0-4].csv"))):
        d = pd.read_csv(f); d["fold"] = int(f[-5]); fr.append(d)
    d = pd.concat(fr)
    d["nm"] = (d.pixel_size_um * 1000).round(2); d["m"] = (d.dice_axon_native + d.dice_myelin_native) / 2
    d["subject"] = d.image.str.split("_").str[0]
    return d


T2 = {k: tem2_31(k) for k in ("control", "multires_fine", "control_canonical")}
p("\n## Table 1 rows (TEM1 five-fold mean; TEM2 column = 31 images, native 4.93 nm, five-fold mean)\n")
p("```latex")
for k, t2 in (("control", "control"), ("multires_fine", "multires_fine"), ("canonical", "control_canonical")):
    c, sd, _ = curve(k)
    n2 = T2[t2][T2[t2].nm == 4.93]
    n_img = n2.image.nunique()
    v2 = n2.groupby("fold").m.mean().mean()
    p(f"{NAME[k]} & " + " & ".join(f3(c[x]) for x in T1) + f" & {band_str(c)} & {f3(v2)} \\\\   % TEM2 n={n_img}")
p("```")
c, sd, _ = curve("multires_fine")
p(f"\nCaption: SD over folds of the multi-resolution model, max from 1.15 to 21.3 nm = {sd[(sd.index >= 1.15) & (sd.index <= 21.3)].max():.4f}; at 1 nm = {sd[1.0]:.4f}")
lo, hi, close, mg = band(c)
p(f"Band {lo}-{hi}, closest edge margin {mg:.4f} (dagger if < 0.002). Native {c[2.36]:.4f}, 1 nm {c[1.0]:.4f}, 21.3 nm {c[21.3]:.4f}, 28.3 nm {c[28.3]:.4f}")


# ---------------- Paired TEM1 stats (same method as stats_tem1_paired.py)
def load_tem1(model):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(D / "tem1_per_image" / f"{model}_f[0-4].csv")))])
    df["nm"] = (df.pixel_size_um * 1000).round(2)
    df["mean"] = (df.dice_axon_native + df.dice_myelin_native) / 2
    df["subject"] = df.image.str.split("_").str[0]
    return df.groupby(["nm", "subject", "image"])["mean"].mean()


d = (load_tem1("multires_fine") - load_tem1("control_canonical")).rename("d").reset_index()
rng = np.random.default_rng(0); rows = []
for nm, g in d.groupby("nm"):
    groups = [s["d"].to_numpy() for _, s in g.groupby("subject")]
    boot = [np.concatenate([x[rng.integers(0, len(x), len(x))] for x in groups]).mean() for _ in range(10_000)]
    pm = g.groupby("subject")["d"].mean()
    rows.append(dict(nm=nm, diff=g.d.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), mmin=pm.min(), mmax=pm.max()))
pt = pd.DataFrame(rows).set_index("nm")
p("\n## Paired TEM1 (multi-resolution minus canonical, bootstrap within mice)\n")
p("```\n" + pt.round(4).to_string() + "\n```")
mid = pt[(pt.index >= 1.32) & (pt.index <= 21.3)]
p(f"- 1.32-21.3 nm: max |diff| = {mid['diff'].abs().max():.4f}; all intervals include zero: {bool(((mid.lo <= 0) & (mid.hi >= 0)).all())}; "
  f"interval bound max |.| = {max(mid.lo.abs().max(), mid.hi.abs().max()):.4f}; per-mouse range [{mid.mmin.min():.4f}, {mid.mmax.max():.4f}]")
excl = mid[(mid.lo > 0) | (mid.hi < 0)]
if len(excl): p(f"- WARNING: intervals excluding zero in 1.32-21.3 nm at {list(excl.index)}")
for x in (1.0, 1.15):
    r = pt.loc[x]; p(f"- {x} nm: diff {r['diff']:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]")
r = pt.loc[28.3]; p(f"- 28.3 nm (outside band claim): diff {r['diff']:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]")

# ---------------- Table 5 (TEM2, 31 images)
T5 = [2.36, 3.48, 4.93, 7.0, 10.0, 16.0, 21.3]
p("\n## Table 5 rows (TEM2, all 31 images, five-fold mean)\n")
p("```latex")
for k in ("control", "multires_fine", "control_canonical"):
    t = T2[k]; per_fold = t.groupby(["nm", "fold"]).m.mean().unstack()
    mean = per_fold.mean(axis=1); sdv = per_fold.std(axis=1, ddof=1)
    p(f"{NAME.get(k, 'Canonical resampling')} & " + " & ".join(f3(mean.get(x, np.nan)) for x in T5) + " \\\\"
      + f"   % SD max {sdv.max():.3f} (<=4.93: {sdv[sdv.index <= 4.93].max():.3f}); folds {list(per_fold.columns)}; n_img {t.image.nunique()}")
p("```")

# TEM2 paired bootstrap over mice, 31 images, native
def per_image(k, px=4.93):
    t = T2[k]; t = t[t.nm == px]
    return t.groupby(["subject", "image"]).m.mean()


dd = (per_image("multires_fine") - per_image("control_canonical")).rename("d").reset_index()
ps = dd.groupby("subject").d.mean(); groups = [g.to_numpy() for _, g in dd.groupby("subject").d]
rng = np.random.default_rng(0)
boot = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(10_000)]
p(f"\nTEM2 native, 31 images: multi {per_image('multires_fine').mean():.4f}, canonical {per_image('control_canonical').mean():.4f}, "
  f"single {per_image('control').mean():.4f}; diff {dd.d.mean():+.4f}, 95% CI [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}] (bootstrap over 10 mice)")
p("Per mouse: " + ", ".join(f"{s} {v:+.3f}" for s, v in ps.items()) + f"; |diff| < 0.01 in {(ps.abs() < 0.01).sum()} of {len(ps)}")
for px in (7.0, 10.0, 16.0, 21.3):
    a = per_image("multires_fine", px).mean(); b = per_image("control_canonical", px).mean()
    p(f"- TEM2 31 images at {px} nm: multi {a:.4f} vs canonical {b:.4f} (diff {a - b:+.4f})")

# ---------------- Table 3 and ablations
p("\n## Table 3 rows (robust band at tolerance 0.01 / 0.02 / 0.03)\n")
p("```latex")
for k in ("control", "multires_fine", "canonical", "multires_fine_nomosaic", "multires_gap10", "multires2"):
    c, _, fl = curve(k)
    p(f"{NAME[k]} & " + " & ".join(band_str(c, t).replace("$^{\\dagger}$", "") for t in (0.01, 0.02, 0.03)) + f" \\\\   % folds {fl}")
p("```")
p("\n## Table 2 rows, five-fold where available (cols 4.93 7 8 10 12.1 16 21.3 28.3)\n")
p("```latex")
T2c = [4.93, 7.0, 8.0, 10.0, 12.13, 16.0, 21.3, 28.3]
for k in ("multires_fine", "multires_fine_nomosaic", "multires_gap10", "multires2"):
    c, sd, fl = curve(k)
    p(f"{NAME[k]} & " + " & ".join(f3(c[x]) for x in T2c) + f" & {band_str(c)} \\\\   % folds {fl}, SD max {sd.max() if len(fl) > 1 else float('nan'):.3f}")
    if k in ("multires_gap10", "multires2") and len(fl) > 1:
        lo, hi, close, mg = band(c)
        c0, _, _ = curve(k, [0]); l0, h0, _, _ = band(c0)
        p(f"%   {k}: five-fold band {lo}-{hi} (margin {mg:.4f}) vs fold-0 band {l0}-{h0}")
p("```")
print("\n".join(out))
