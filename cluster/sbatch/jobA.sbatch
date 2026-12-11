#!/bin/bash
# Example SLURM job as run on an Alliance Canada cluster. Adapt account, partition, modules and paths.
#SBATCH --job-name=resinv_padding
#SBATCH --account=<your-account>
#SBATCH --partition=gpubase_bynode_b2
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --output=%x_%j.out
# Padding design, fold 0, one model per GPU: train (resumable) then the full evaluation queue (q_mosaic.sh).
R="${RESINV_BASE:?set RESINV_BASE to the working directory (data/, nnunet_paper/, results_paper/, venv/)}"
REPO="${RESINV_REPO:?set RESINV_REPO to this repository}"
module load python/3.12 cuda/12.6
source $R/venv/bin/activate
export RESINV_PAPER_PREPROCESSED=$R/nnunet_paper/nnUNet_preprocessed nnUNet_n_proc_DA=11
nvidia-smi --query-gpu=index,name,memory.total --format=csv
keys=(multires_fine_reflect multires_fine_reflectall multires_fine_convreflect multires_fine_mosaic_reflect)
for g in 0 1 2 3; do
  bash $REPO/cluster/q_mosaic.sh ${keys[$g]} $g > $R/nnunet_paper/logs/jobA_gpu$g.log 2>&1 &
  sleep 30   # stagger start-up (torch.compile, dataset loading)
done
wait
echo "JOB A DONE"
