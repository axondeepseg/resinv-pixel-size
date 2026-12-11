#!/bin/bash
# Example SLURM job as run on an Alliance Canada cluster. Adapt account, partition, modules and paths.
#SBATCH --account=<your-account>
#SBATCH --partition=gpubase_bynode_b2
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --output=%x_%j.out
# Representation features of the mosaic model, folds 1-4 (one per GPU), then object CKA (2026-12-11).
# Fold 0 ran on another machine (results_paper/representation/multires_fine_mosaic_f0).
R="${RESINV_BASE:?set RESINV_BASE to the working directory (data/, nnunet_paper/, results_paper/, venv/)}"
REPO="${RESINV_REPO:?set RESINV_REPO to this repository}"
module load python/3.12 cuda/12.6
source $R/venv/bin/activate
P=$REPO/representation
OUT=$R/results_paper/representation; mkdir -p $OUT
MD=$R/nnunet_paper/nnUNet_results/Dataset113_TEM1_multires_fine_mosaic/nnUNetTrainer__nnUNetPlans_ref102__2d
cd $P
for f in 1 2 3 4; do
  if [ -f $MD/fold_$f/checkpoint_final.pth ]; then
    CUDA_VISIBLE_DEVICES=$((f-1)) python extract_features.py --model-dir $MD --model-name multires_fine_mosaic_f$f --fold $f \
      --data-dir $R/data/TEM1 --output-dir $OUT > $OUT/extract_mosaic_f$f.log 2>&1 &
  else echo "fold $f: no checkpoint_final"; fi
done
wait; echo "EXTRACT DONE $(date)"
M=""; for f in 1 2 3 4; do [ -d $OUT/multires_fine_mosaic_f$f ] && M="$M multires_fine_mosaic_f$f"; done
python cka.py --feat-dir $OUT --models $M --pairs multires_fine_mosaic_f1:multires_fine_mosaic_f2 \
  --out $OUT/cka_obj_mosaic_f1234.csv > $OUT/cka_obj_mosaic_f1234.log 2>&1 && echo "CKA OK $(date)" || echo "CKA FAIL"
