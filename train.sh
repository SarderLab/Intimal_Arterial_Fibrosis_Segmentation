#!/bin/sh
#SBATCH --account=pinaki.sarder

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=72:00:00
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

#SBATCH --output=logs/train_%x_%j.out

#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anish.tatke@ufl.edu.com

#SBATCH --job-name="cresent_segmentation"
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
PROJECT=cresent_segmentation

conda activate MestC
 
CUDA_LAUNCH_BLOCKING=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
 
python train.py --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/cresent_ds --epochs 300 --batch_size 8 --lr 2e-4 --training_type k_fold --folds 5

# python train.py --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/FSGS_ds --epochs 300 --batch_size 8 --lr 1e-4 --training_type k_fold --folds 5