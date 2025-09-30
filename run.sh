#!/bin/sh
#SBATCH --account=pinaki.sarder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=12:00:00
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --output=logs/cropping_%j.out
#SBATCH --job-name="intima_cropping"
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
PROJECT=intima_cropping

module load conda
conda activate MestC
 
CUDA_LAUNCH_BLOCKING=0

python3 generate_crops.py --folder_id 6894f21b4d61adfa7f570dbe --working_dir /orange/pinaki.sarder/anish.tatke/IntimaThickness --point IT_point --polygons IT --margin 30