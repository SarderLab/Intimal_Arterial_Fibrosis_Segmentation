#!/bin/sh
#SBATCH --account=pinaki.sarder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=72:00:00
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

#SBATCH --output=logs/eval_%x_%j.out

#SBATCH --job-name="mestc_seg"
echo  "SLURM_JOBID="$SLURM_JOBID
echo "SLURM_JOB_NODELIST="$SLURM_JOB_NODELIST
echo "SLURM_NNODES="$SLURM_NNODEs
echo "SLURMTMPDIR="$SLURMTMPDIR
echo "working directory = "$SLURM_SUBMIT_DIR
 
ulimit -s unlimited
module load conda
pwd
ml
date

# Add your userID here:
USER=anish.tatke

# Add the name of project
PROJECT=mestc_seg

module load conda
conda activate MestC
 
CUDA_LAUNCH_BLOCKING=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 evaluate.py --dataset_path /blue/pinaki.sarder/conniegao.usf/MESTSegmentation/MEST-C-Segmentation/whole_crescent --uid afdbbb8c --checkpoint_path /blue/pinaki.sarder/conniegao.usf/MESTSegmentation/MEST-C-Segmentation/checkpoints --checkpoint_type accuracy --checkpoint_epoch 'best' -s