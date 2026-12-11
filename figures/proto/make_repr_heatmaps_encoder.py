"""Fig. 5a with the encoder: CKA to native per stage and test pixel size, encoder (E0-E7) above decoder (D0-D6).

    python3 figures/proto/make_repr_heatmaps_encoder.py -> figures/proto/fig_repr_heatmaps_enc_dec.png
Same data, models, colour scale and averaging as Fig. 5a (five-fold mean for single- and multi-resolution,
fold 0 for the gap models); only the rows change.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG))
import make_representation_figures as mrf  # noqa: E402

cka = mrf.read_cka()
folds = mrf.read_cka_folds()
for m in mrf.FOLD_MODELS:
    for (mm, s, px) in list(folds):
        if mm == f"{m}_f0":
            cka[(f"{m}_f0", s, px)] = float(np.mean([folds[(f"{m}_f{f}", s, px)] for f in mrf.FOLDS]))
sizes = sorted({px for (_, _, px) in cka} | {2.36})
hsizes = [s for s in sizes if s <= mrf.MAX_PX + 1e-6]

fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.35), constrained_layout=True,
                         gridspec_kw=dict(height_ratios=[8, 7]))
for row, stages, name in ((0, [f"enc{i}" for i in range(8)], "Encoder"), (1, mrf.DEC_STAGES, "Decoder")):
    mrf.DEC_STAGES = stages  # heatmap() reads this module-level list for its rows
    for i, (m, key, train) in enumerate(mrf.MODELS):
        im = mrf.heatmap(axes[row, i], cka, m, key, train, hsizes, i == 0)
        axes[row, i].set_aspect("equal")  # square cells
        axes[row, i].set_yticklabels([s.replace("enc", "E").replace("dec", "D") for s in stages], fontsize=7)
        axes[row, i].tick_params(axis="x", labelsize=6.5)
        axes[row, i].title.set_fontsize(7.5)
        if row == 0:
            axes[row, i].set_xlabel("")
            axes[row, i].tick_params(labelbottom=False)  # same pixel-size axis as the decoder row below
        else:
            axes[row, i].set_title("")
    axes[row, 0].set_ylabel(name, fontsize=7.5)
cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.01, aspect=25)
cb.set_label("CKA to native (2.36 nm)"); cb.outline.set_visible(False); cb.ax.tick_params(length=0)
fig.savefig(FIG / "proto" / "fig_repr_heatmaps_enc_dec.png", dpi=250)
fig.savefig(FIG / "proto" / "fig_repr_heatmaps_enc_dec.pdf")
print("saved")
