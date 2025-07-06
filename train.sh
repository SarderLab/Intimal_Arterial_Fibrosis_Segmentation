#!/bin/sh
#SBATCH --account=pinaki.sarder

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=72:00:00
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anish.tatke@ufl.edu

#SBATCH --output=logs/allcrescent.out
#SBATCH --job-name="crescent_seg"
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
PROJECT=crescent_seg

module load conda
conda activate MestC
 
CUDA_LAUNCH_BLOCKING=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
 
python train.py --dataset_path /blue/pinaki.sarder/conniegao.usf/MESTSegmentation/MEST-C-Segmentation/crescent_data --epochs 1000 --batch_size 4 --lr 2e-4 --training_type k_fold --folds 5