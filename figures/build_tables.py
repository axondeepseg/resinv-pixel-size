"""Derive the summary CSVs the figures read from data/sweep_by_fold.csv (built on the compute server from every
results.csv), so no number is copied by hand.

    uv run --no-project python figures/build_tables.py

sweep_fivefold.csv  control, multires, canonical: five-fold mean and SD of axon and myelin Dice
sweep_fold0.csv     every model on fold 0: axon and myelin Dice
(sweep_mean.csv, the mean of the two classes, is written by make_sweep_figures.py)
"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).parent / "data"
FIVE = ("control", "multires", "canonical")
FOLD0 = ("control", "canonical", "multires", "multires2", "multires_to7", "multires_gap7", "multires_gap10",
         "multires_to10", "multires_native3")

rows = list(csv.DictReader(open(DATA / "sweep_by_fold.csv", newline="")))
for r in rows:
    if int(r["n_axon"]) != 30 or int(r["n_myelin"]) != 30:
        raise SystemExit(f"{r['model']} fold {r['fold']} at {r['nm']} nm has {r['n_axon']}/{r['n_myelin']} images scored")
val = defaultdict(dict)
for r in rows:
    val[(r["model"], float(r["nm"]))][int(r["fold"])] = (float(r["axon"]), float(r["myelin"]))
nms = sorted({float(r["nm"]) for r in rows})


def fmt(nm):
    return f"{nm:.2f}"


with open(DATA / "sweep_fivefold.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    head = ["nm"]
    for m in FIVE:
        head += [f"{m}_axon", f"{m}_axon_sd", f"{m}_myelin", f"{m}_myelin_sd"]
    w.writerow(head)
    for nm in nms:
        line = [fmt(nm)]
        for m in FIVE:
            folds = val[(m, nm)]
            assert len(folds) == 5, (m, nm, sorted(folds))
            for c in (0, 1):
                v = [folds[k][c] for k in sorted(folds)]
                line += [f"{mean(v):.3f}", f"{stdev(v):.3f}"]
        w.writerow(line)

with open(DATA / "sweep_fold0.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["nm"] + [f"{m}_axon" for m in FOLD0] + [f"{m}_myelin" for m in FOLD0])
    for nm in nms:
        w.writerow([fmt(nm)] + [f"{val[(m, nm)][0][0]:.3f}" for m in FOLD0] + [f"{val[(m, nm)][0][1]:.3f}" for m in FOLD0])
print("wrote sweep_fivefold.csv and sweep_fold0.csv from", len(rows), "rows")
