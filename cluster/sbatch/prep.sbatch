#!/bin/bash
# Example SLURM job as run on an Alliance Canada cluster. Adapt account, partition, modules and paths.
#SBATCH --job-name=resinv_prep
#SBATCH --account=<your-account>
#SBATCH --partition=cpubase_bycore_b1
#SBATCH --time=2:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=%x_%j.out
# CPU setup before the GPU jobs: test sets, plans, raw + preprocessed datasets for multires_fine (110) and mosaics (113).
set -euo pipefail
R="${RESINV_BASE:?set RESINV_BASE to the working directory (data/, nnunet_paper/, results_paper/, venv/)}"
REPO="${RESINV_REPO:?set RESINV_REPO to this repository}"
export RESINV_BASE=$R                   # scripts expect $RESINV_BASE/{data,nnunet_paper,results_paper,venv_resinv_v2}
ln -sfn $R/venv $R/venv_resinv_v2
module load python/3.12 cuda/12.6
source $R/venv/bin/activate
# $R/small: a staging copy of the split file, the TEM2 test regions and the trained fold-0 models, made by hand.
cp -n $R/small/data/TEM1/subject_split.json $R/data/TEM1/
[ -d $R/data/testset_armand_uaxon ] || cp -r $R/small/data/testset_armand_uaxon $R/data/
mkdir -p $R/nnunet_paper/nnUNet_results && cp -rn $R/small/nnunet_paper/nnUNet_results/* $R/nnunet_paper/nnUNet_results/
python $REPO/evaluation/prepare_tem2_release_gt.py --release $R/data/TEM2/001350 --out $R/data/tem2_release_gt
python $REPO/evaluation/prepare_size_tests.py --tem1 $R/data/TEM1 --release-gt $R/data/tem2_release_gt --out-mosaic $R/data/tem1_mosaic --out-tiles $R/data/tem2_release_tiles
python $REPO/evaluation/prepare_size_tests.py --release-gt $R/data/tem2_release_gt --out-tiles $R/data/tem2_release_tiles_tem1fov --tem1-fov
export RESINV_PAPER_PREPROCESSED=$R/nnunet_paper/nnUNet_preprocessed nnUNet_def_n_proc=8
PREP_ONLY=1 bash $REPO/nnunet/train_paper.sh multires_fine 0 0
PREP_ONLY=1 bash $REPO/nnunet/train_paper.sh multires_fine_mosaic 0 0
ls $R/nnunet_paper/nnUNet_preprocessed/*/
echo PREP DONE
