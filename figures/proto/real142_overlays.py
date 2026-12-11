"""Overlays for the real 1.42 nm image (no ground truth): full-field overview and full-resolution crops.

    python real142_overlays.py <image.png> <masks dir: one folder per model with seg.png> <out dir>

Writes:
  overview_multires.jpg    whole field, downsampled x5, multi-resolution masks over the image
  overview_disagreement.jpg whole field, downsampled x5: where single- and multi-resolution disagree on myelin
  crops_models.png          4 full-resolution crops (1.7 um): image, single-resolution, multi-resolution,
                            canonical resampling, and the single vs multi-resolution difference
Colours: axon #56b4e9, myelin #d55e00 (paper charter); differences in Okabe-Ito yellow (#f0e442, myelin
only in multi-resolution) and bluish green (#009e73, myelin only in single-resolution).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
AXON = np.array([0x56, 0xB4, 0xE9]) / 255
MYELIN = np.array([0xD5, 0x5E, 0x00]) / 255
ONLY_MULTI = np.array([0xF0, 0xE4, 0x42]) / 255
ONLY_SINGLE = np.array([0x00, 0x9E, 0x73]) / 255
PX_UM = 0.00142


def overlay(grey, seg, alpha=0.55):
    rgb = np.repeat((grey / 255.0)[..., None], 3, axis=2)
    for lab, col in ((1, AXON), (2, MYELIN)):
        m = seg == lab
        rgb[m] = rgb[m] * (1 - alpha) + col * alpha
    return rgb


def difference(grey, single, multi, alpha=0.8):
    rgb = np.repeat((grey / 255.0)[..., None], 3, axis=2) * 0.6
    for m, col in (((multi == 2) & (single != 2), ONLY_MULTI), ((single == 2) & (multi != 2), ONLY_SINGLE)):
        rgb[m] = rgb[m] * (1 - alpha) + col * alpha
    return rgb


def scalebar(ax, n_px, um, label, colour="white"):
    h, w = ax.get_images()[0].get_array().shape[:2]
    x0, y0 = w * 0.04, h * 0.94
    outline = [pe.Stroke(linewidth=2.5, foreground="black"), pe.Normal()]
    ax.plot([x0, x0 + n_px], [y0, y0], color=colour, lw=3, solid_capstyle="butt",
            path_effects=[pe.Stroke(linewidth=5, foreground="black"), pe.Normal()])
    ax.text(x0 + n_px / 2, y0 - h * 0.025, label, color=colour, ha="center", va="bottom", fontsize=8,
            fontweight="bold", path_effects=outline)


def main():
    img_path, masks, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    grey = np.array(Image.open(img_path).convert("L"))
    seg = {k: np.array(Image.open(masks / k / "seg.png")) for k in ("control_f0", "multires_fine_f0", "canonical_f0")}

    # full-field overviews, downsampled x5 (nearest for labels, block mean for the image)
    f = 5
    h, w = (grey.shape[0] // f) * f, (grey.shape[1] // f) * f
    g_small = grey[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))
    s_multi, s_single = seg["multires_fine_f0"][:h:f, :w:f], seg["control_f0"][:h:f, :w:f]
    Image.fromarray((overlay(g_small, s_multi) * 255).astype(np.uint8)).save(out / "overview_multires.jpg", quality=90)
    Image.fromarray((difference(g_small, s_single, s_multi) * 255).astype(np.uint8)).save(
        out / "overview_disagreement.jpg", quality=90)

    # crops: two where single and multi disagree most on myelin, two at fixed places for a typical view
    c = 1200  # 1.7 um
    dis = (seg["control_f0"] == 2) != (seg["multires_fine_f0"] == 2)
    hh, ww = (dis.shape[0] // c) * c, (dis.shape[1] // c) * c
    g = dis[:hh, :ww].reshape(hh // c, c, ww // c, c).mean((1, 3))
    order = np.dstack(np.unravel_index(np.argsort(-g, axis=None), g.shape))[0]
    picks = [tuple(order[0]), tuple(order[2]), (g.shape[0] // 3, g.shape[1] // 3), (2 * g.shape[0] // 3, 2 * g.shape[1] // 3)]
    cols = ["Image (1.42 nm)", "Single-resolution", "Multi-resolution", "Canonical resampling", "Single vs multi (myelin)"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.3 * len(cols), 2.35 * len(picks)), constrained_layout=True)
    for r, (i, j) in enumerate(picks):
        sl = (slice(i * c, (i + 1) * c), slice(j * c, (j + 1) * c))
        gr = grey[sl]
        panels = [np.repeat((gr / 255.0)[..., None], 3, axis=2), overlay(gr, seg["control_f0"][sl]),
                  overlay(gr, seg["multires_fine_f0"][sl]), overlay(gr, seg["canonical_f0"][sl]),
                  difference(gr, seg["control_f0"][sl], seg["multires_fine_f0"][sl])]
        for k, p in enumerate(panels):
            ax = axes[r, k]
            ax.imshow(p, interpolation="lanczos")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[k], fontsize=8.5)
        axes[r, 0].set_ylabel("most disagreement" if r < 2 else "typical region", fontsize=7.5)
        scalebar(axes[r, 0], 0.5 / PX_UM, 0.5, "0.5 µm")
    handles = [plt.Line2D([], [], ls="none", marker="s", ms=8, mfc=col, mec="none", label=lab) for col, lab in
               ((AXON, "axon"), (MYELIN, "myelin"), (ONLY_MULTI, "myelin found only by multi-resolution"),
                (ONLY_SINGLE, "myelin found only by single-resolution"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.savefig(out / "crops_models.png", dpi=170)
    print("saved", *sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
