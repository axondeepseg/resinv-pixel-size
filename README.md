# Pixel-size robustness for axon and myelin segmentation in TEM

Code for "Robustness to Pixel-Size Shift in Electron Microscopy: Multi-Resolution Training for Axon and Myelin Segmentation" (Laatar, Collin, Cohen-Adad, MIDL 2027, under review). The paper trains 2D nnU-Net v2.8.1 models for axon and myelin segmentation in transmission electron microscopy (TEM). It compares a single-resolution model (native 2.36 nm), a multi-resolution model trained on rescaled copies of the same images, and canonical resampling. It also covers ablations on the training pixel sizes, inference cost, wrong pixel-size metadata, pixel-size estimation, morphometry and an analysis of the network's internal representations.

The repository holds scripts only: no data, trained models or results.

## Data

Both datasets come from the ASTIH collection and are used in their BIDS layout.

| Name | Source | Use |
|---|---|---|
| TEM1 | DANDI 001436 (`data_axondeepseg_tem`), 158 images, 2.36 nm | Training (16 subjects) and test (4 subjects, 30 images). Split in `splits/TEM1_subject_split.json` (seed 42). |
| TEM2 release | DANDI 001350 (`data_axondeepseg_stanford`), 4.93 nm | Native test: the 10 annotated images (8 of 4675 x 4675 pixels and 2 regions of sub-373C), built by `evaluation/prepare_tem2_release_gt.py`. |
| TEM2 test regions | BIDS folder `data_axondeepseg_srf_testing`, 21 annotated regions of 600 x 600 pixels from TEM2 mice | Native test (`DATASET=tem2`). Together with the release images: the 31 TEM2 test images. |

The scripts expect this layout under `$RESINV_BASE` (default `~/resinv_exp`):

```
$RESINV_BASE/
  data/TEM1/                      DANDI 001436, plus subject_split.json (copy from splits/)
  data/TEM2/001350/               DANDI 001350
  data/testset_armand_uaxon/      the 21 TEM2 test regions
  data/tem2_release_gt/           built by evaluation/prepare_tem2_release_gt.py
  data/tem1_mosaic/, data/tem2_release_tiles/, data/tem2_release_tiles_tem1fov/
                                  built by evaluation/prepare_size_tests.py
  nnunet_paper/                   nnUNet_raw, nnUNet_results, logs (override with RESINV_PAPER_BASE)
  results_paper/<dataset>/<model>_f<fold>/results.csv
  venv_resinv_v2/                 Python environment (override with RESINV_VENV)
```

Preprocessed nnU-Net data goes to `/tmp/$USER/nnunet_preprocessed_paper` unless `RESINV_PAPER_PREPROCESSED` is set.

## Installation

```bash
python3.12 -m venv $RESINV_BASE/venv_resinv_v2
source $RESINV_BASE/venv_resinv_v2/bin/activate
pip install -r requirements.txt
bash nnunet/install_custom_trainers.sh $RESINV_BASE/venv_resinv_v2   # copies nnUNetTrainerResInv.py into nnunetv2
```

`train_paper.sh` refuses to run with any nnunetv2 version other than 2.8.1. Morphometry (`analysis/morphometry.py`) needs AxonDeepSeg; it was run from a separate environment (`RESINV_ADS_VENV`, default `$RESINV_BASE/venv_resinv`) with AxonDeepSeg installed from source. The figure scripts only need numpy, pandas, matplotlib, scikit-image and pillow.

## Layout

| Folder | Content |
|---|---|
| `nnunet/` | Model registry and training driver (`train_paper.sh`), dataset builders, shared subject-level folds, custom trainers, training queues. |
| `evaluation/` | Pixel-size sweep (`evaluate_nnunet.py`), MONAI Dice scoring (`recompute_metrics.py`), the evaluation driver (`run_eval_paper.sh`), TEM2 and image-size test sets, inference on an unannotated image. |
| `representation/` | Feature extraction, CKA, linear probes, UMAP. |
| `analysis/` | Inference cost, canonical resampling with wrong metadata, pixel-size estimation, morphometry. |
| `figures/` | Figure and table scripts, statistics. They read summary CSVs from `figures/data/` (not included). |
| `cluster/` | Examples of the queue scripts and SLURM jobs used to run the experiments. Adapt them before use. |

## Main commands

```bash
bash nnunet/train_paper.sh --list                     # model registry
bash nnunet/train_paper.sh <model_key> <fold> [gpu]   # prepare data, plan, preprocess, train
bash evaluation/run_eval_paper.sh <model_key> <fold> [gpu]   # TEM1 sweep over 25 pixel sizes, then Dice
DATASET=tem2 bash evaluation/run_eval_paper.sh <model_key> <fold> [gpu]          # 21 TEM2 regions
DATASET=tem2release bash evaluation/run_eval_paper.sh <model_key> <fold> [gpu]   # 10 TEM2 release images
CANONICAL_PX=0.00236 bash evaluation/run_eval_paper.sh control <fold> [gpu]      # canonical resampling
bash cluster/q_fold.sh <model_key> <fold> <gpu>       # train one fold, then every evaluation above
```

All models share one set of nnU-Net plans, made once on `Dataset102_TEM1_multires4` and transferred to every other dataset. Folds are made of whole subjects and are identical across datasets (`nnunet/generate_splits_shared.py`). Evaluation uses `checkpoint_final.pth`. Results land in `$RESINV_BASE/results_paper/<dataset>/<model_key>_f<fold>/results.csv`; canonical resampling runs are named `control_canonical_f<fold>`.

## Model keys

Model keys used in the paper (`nnunet/train_paper.sh`):

| Key | Paper name | Training data | Folds |
|---|---|---|---|
| `control` | Single-resolution | TEM1 at 2.36 nm | 0-4 |
| `multires_fine_mosaic` | Multi-resolution | 1.18, 2.36 (x2), 7, 10, 16 nm, plus 4 mosaics of 3 x 3 images per subject at 10 and 16 nm (Dataset113) | 0-4 |
| `multires_fine` | Without mosaics | 1.18, 2.36 (x2), 7, 10, 16 nm (Dataset110) | 0-4 |
| `multires` | Without the 1.18 nm copy | 2.36, 7, 10, 16 nm | 0-4 |
| `multires_gap7`, `multires_gap10`, `multires2` | Gap x3.0, x4.2, x6.8 | 2.36 nm plus 7, 10 or 16 nm | 0 (gap10 and multires2: 0-4) |
| `multires_to7`, `multires_to10` | Range up to 7 or 10 nm | 4 log-spaced sizes from 2.36 nm | 0 |
| `multires_native3` | Native x3 (appendix sweep only) | as `multires`, native images written 3 times | 0 |
| `scaleaug_wide` | Continuous rescaling | 2.36 nm, online zoom log-uniform over 1.18-16 nm (`nnUNetTrainerScaleAugLogWide`) | 0 |
| `multires_fine_p2x` | Larger patch | as `multires_fine`, patch 1536 x 2304, batch 2 | 0 |
| `multires_fine_reflect` | Reflect padding of the input patch | as `multires_fine`, `nnUNetTrainerReflectPad` | 0-4 |
| `multires_fine_convreflect` | Reflect padding in the convolutions | as `multires_fine`, `nnUNetTrainerConvReflect` | 0 |
| `multires_fine_reflectall` | Reflect padding in both | as `multires_fine`, `nnUNetTrainerReflectPadConv` | 0 |
| `multires_fine_mosaic_reflect` | Mosaics and input reflect padding | as `multires_fine_mosaic`, `nnUNetTrainerReflectPad` | 0 |

Folds as in the figure scripts and SLURM examples at the time of submission. Models with reflect input padding are evaluated with reflect padding (`run_eval_paper.sh` sets `RESINV_PAD_MODE=reflect`). The mosaic datasets are built from the `multires_fine` raw dataset, so train or prepare `multires_fine` first (`PREP_ONLY=1` prepares without training).

In the figure scripts, after `figures/assemble.py`, `multires_fine` means the mosaic model (Multi-resolution) and `multires_fine_nomosaic` the model without mosaics. `canonical` means `control_canonical`.

## Reproducing the paper

Figure and table scripts read CSVs in `figures/data/`: `results.csv` files copied from `results_paper/`, and `sweep_by_fold.csv` (one row per model, fold and pixel size: mean axon and myelin Dice over the test images). `figures/assemble.py` merges the five-fold mosaic results into that folder and applies the renaming above; `figures/report.py` prints the numbers of Tables 1, 2 and 4.

| Item | Experiment scripts | Figure or table scripts | Model keys |
|---|---|---|---|
| Fig. 1 (teaser) | `evaluation/run_eval_paper.sh` | `figures/make_result_figures.py` (`fig_teaser_three`) | `control`, multi-resolution (read as `multires_fine_f0` from `figures/_cache`) |
| Fig. 2 (TEM1 sweep) | `evaluation/run_eval_paper.sh`, `CANONICAL_PX=0.00236` for canonical | `figures/build_tables.py`, `figures/make_sweep_figures.py` (`fig_sweep`) | `control`, `multires_fine_mosaic`, canonical |
| Fig. 3 (robust bands) | as Fig. 2; ablations with `cluster/q_fold_tem1.sh` and `cluster/sbatch/folds_tem1.sbatch` | `figures/make_conference_figures.py` (`fig_bands`), `figures/make_sweep_figures.py` (`fig_sweep_ablations`, appendix) | main models and every training resolution ablation: `multires`, `multires_gap7`, `multires_gap10`, `multires2`, `multires_to7`, `multires_to10`, `scaleaug_wide`, `multires_fine` |
| Fig. 4 (TEM2) | `evaluation/run_tem2_native.sh`, `evaluation/run_tem2_release.sh`, `cluster/q_fold.sh` | `figures/proto/make_tem2_pooled_fig4.py <folds>` (31 images), `figures/proto/make_tem2_fov_fig4.py` (whole images vs tiles) | `control`, `multires_fine_mosaic`, `multires_fine`, canonical |
| Fig. 5 (CKA per stage) | `representation/extract_features.py`, `representation/cka.py` | `figures/proto/make_repr_heatmaps_encoder.py` | `control`, `multires_fine`, `multires2`, `multires_gap10` (`multires_fine_mosaic`: `cluster/sbatch/repr_mosaic.sbatch`) |
| Table 1 (main results) | as Figs. 2 and 4 | `figures/report.py`, `figures/build_tables.py`, `figures/stats_tem1_paired.py`, `figures/stats_tem2_bootstrap.py` | `control`, `multires_fine_mosaic`, canonical |
| Table 2 (band vs tolerance) | as Fig. 3 | `figures/make_conference_figures.py --thresholds`, `figures/report.py` | as Fig. 3 |
| Table 3, larger patch | `nnunet/train_paper.sh multires_fine_p2x 0` | `figures/make_patch_figure.py` (`fig_patch_holes`) | `multires_fine`, `multires_fine_p2x` |
| Table 4, TEM2 native test | `evaluation/run_tem2_native.sh`, `evaluation/run_tem2_release.sh`, `evaluation/prepare_tem2_release_gt.py` | `figures/report.py`, `figures/stats_tem2_bootstrap.py`, `figures/make_result_figures.py` (`fig_tem2_native`) | `control`, `multires_fine_mosaic`, canonical |
| Table 5, image size, mosaics, reflect padding | `evaluation/prepare_size_tests.py`, `evaluation/run_size_tests.sh`, `cluster/q_mosaic.sh`, `cluster/sbatch/jobA.sbatch` | `figures/proto/make_size_figure.py` | `control`, `multires_fine`, `multires_fine_mosaic`, `multires_fine_reflect`, `multires_fine_convreflect`, `multires_fine_reflectall`, `multires_fine_mosaic_reflect`, canonical |
| Appendix, 1.42 nm acquisition | `evaluation/run_real_image.sh`, `evaluation/predict_real_image.py` | `figures/proto/real142_overlays.py` | `control`, `multires_fine`, `multires`, `scaleaug_wide`, canonical (script defaults) |
| Appendix, wrong metadata | `run_eval_paper.sh` with `CANONICAL_PX` and `CANONICAL_PX_ERROR=k`, `analysis/run_hybrid.sh`, `analysis/run_hybrid_target.sh` | `figures/make_conference_figures.py` (`fig_native_metadata`) | `control`, `multires` |
| Table 6, morphometry | `analysis/morphometry.py` | none (table from the CSV) | fold 0 of the compared models |
| Appendix, pixel-size estimation | `analysis/estimate_pixel_size.py` | `figures/make_conference_figures.py` (`fig_px_estimation`) | none |
| Appendix, representation analysis | `representation/extract_features.py`, `cka.py`, `probe.py`, `umap_embed.py` | `figures/make_representation_figures.py` (UMAP), `figures/representation_folds.py` (five-fold values) | `control`, `multires_fine`, `multires2` |
| Appendix, full sweep | as Fig. 2 | `figures/make_sweep_figures.py` (`fig_sweep_full`, `fig_sweep_per_class`, `fig_sweep_ablations`) | as Fig. 3, plus `multires_native3` in `fig_sweep_ablations` |
| Appendix, failure modes | as Fig. 2 | `figures/make_result_figures.py` (`fig_failure_modes`) | `control`, multi-resolution (as Fig. 1) |
| Inference cost | `analysis/bench_cost.py` (in memory); `TIMING_IMAGES=N` in `run_eval_paper.sh` (file based) | none | `control`, `multires` (same network, so the timing does not depend on the weights) |

Other scripts: `evaluation/per_subject.py` (per-mouse results), `evaluation/plot_predictions.py` (visual checks), `evaluation/rescore_missing.py` (one-off rescoring kept for the record), `figures/make_concept_figures.py` (helpers used by `make_result_figures.py`), `figures/make_image_figures.py` (dataset images).

## Known limitations

- `figures/data/sweep_by_fold.csv` was built from the `results.csv` files by a script that is not included. `figures/assemble.py` (function `sweep_rows`) shows the same aggregation for one file.
- The panels of the larger-patch figure and the missed-axon counts of Table 3 come from scripts that are not included (`make_patch_figure.py` reads finished panels).
- No script here produces `fig_canonical_vs_multires.png` or `fig_metadata_error.pdf`; the metadata-error curve is also panel (b) of `fig_native_metadata`.
- The 1.42 nm acquisition is not public.
- `bench_cost.py` has the model folders hard-coded (`Dataset101` and `Dataset102` under `$RESINV_BASE/nnunet_paper`).
- `rescore_missing.py` has its model list hard-coded.
- Several image figure scripts (`make_concept_figures.py`, `make_result_figures.py`) read predictions from `figures/_cache/`, a copy of `$RESINV_BASE` with the same layout.
- `make_image_figures.py` reads the datasets from `RESINV_TEM1_DIR` and `RESINV_TEM2_ROI_DIR` (default `data/TEM1`, `data/testset_TEM2`).
- `cluster/` scripts are the ones that were run, with paths made relative to this repository. They assume tmux, a 1-2 GPU server or a 4-GPU SLURM node, and were launched inside a site-specific GPU reservation wrapper that is not part of this code. `prep.sbatch` copies from a hand-made staging folder (`$RESINV_BASE/small`).
- `train_paper.sh` also contains keys that are not in the paper (`da5`, `scaleaug`, `multires8`, `multires_fine_mosaicpad`, ResEnc and TEM2-trained models).

## License

MIT, see `LICENSE`.
