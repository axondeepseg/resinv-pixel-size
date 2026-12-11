#!/bin/bash
# Example SLURM job as run on an Alliance Canada cluster. Adapt account, partition, modules and paths.
#SBATCH --account=<your-account>
#SBATCH --partition=gpubase_bynode_b2
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --output=%x_%j.out
# Folds 1-4 of one model, one fold per GPU: train then evaluate (q_fold.sh). Model key in $KEY (sbatch --export).
R="${RESINV_BASE:?set RESINV_BASE to the working directory (data/, nnunet_paper/, results_paper/, venv/)}"
REPO="${RESINV_REPO:?set RESINV_REPO to this repository}"
module load python/3.12 cuda/12.6
source $R/venv/bin/activate
export nnUNet_n_proc_DA=11
for g in 0 1 2 3; do
  bash $REPO/cluster/q_fold.sh $KEY $((g+1)) $g > $R/nnunet_paper/logs/folds_${KEY}_gpu$g.log 2>&1 &
  sleep 30
done
wait
echo "FOLDS $KEY DONE"
