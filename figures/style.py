"""Colour charter of the paper: the one place figure colours are defined.

Red and blue belong to the segmentation classes (axon, myelin), so the models use other hues.
Validated with the dataviz palette checker (lightness, chroma, colour-blind and normal-vision
separation, contrast): models among themselves and models + classes all together pass; the one
warning left (control vs myelin, deuteranopia) concerns colours that never share a figure.
"""

# Models, drawn on white.
CONTROL = "#a8920a"     # single-resolution: mustard
MULTIRES = "#009882"    # multi-resolution: teal
CANONICAL = "#a2489a"   # canonical resampling: plum
# Ablations are multi-resolution variants: shades of the teal, told apart by line style and marker.
ABLATION_DARK = "#00604f"
ABLATION_LIGHT = "#57c2ae"

# Segmentation classes, drawn on the dark image panels.
AXON = "#56b4e9"     # sky blue (Okabe-Ito), changed 2026-11-24
MYELIN = "#d55e00"   # vermilion (Okabe-Ito), changed 2026-11-24
PANEL_BG = "#262a33"

# Ink and chrome.
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e4e3de"

STYLE = {
    # Headline multi-resolution model since 2026-11-23: 1.18 (upsampled), 2.36, 7, 10, 16 nm.
    "multires_fine": dict(color=MULTIRES, ls="-", marker="o", label="Multi-resolution"),
    # The same without the 1.18 nm copy (2.36, 7, 10, 16 nm), now an ablation.
    "multires": dict(color=ABLATION_LIGHT, ls="--", marker="o", label="Without the 1.18 nm copy"),
    "control": dict(color=CONTROL, ls="-", marker="s", label="Single-resolution"),
    "canonical": dict(color=CANONICAL, ls="--", marker="^", label="Canonical resampling"),
    "multires2": dict(color=ABLATION_LIGHT, ls="-.", marker="D", label="Ablation: 2.36, 16 nm"),
    "multires_to7": dict(color=ABLATION_DARK, ls=":", marker="v", label="Ablation: 2.36 to 7 nm"),
    "multires_gap7": dict(color=ABLATION_DARK, ls="--", marker="v", label="Gap x3.0 (2.36, 7 nm)"),
    "multires_gap10": dict(color=MULTIRES, ls=":", marker="D", label="Gap x4.2 (2.36, 10 nm)"),
    "multires_to10": dict(color=ABLATION_LIGHT, ls="--", marker="P", label="Up to 10 nm"),
    "multires_native3": dict(color=ABLATION_DARK, ls="-.", marker="X", label="Native x3"),
    # Canonical resampling applied to the multi-resolution model (resampled to 6.06 nm, centre of its band).
    "hybrid": dict(color=ABLATION_DARK, ls="--", marker="D", label="Hybrid: multi-res. + resampling"),
}
