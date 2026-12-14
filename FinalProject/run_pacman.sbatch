#!/bin/bash -l
#SBATCH --job-name=mspacman            # job name
#SBATCH --partition=hima               # partition name (change if needed)
#SBATCH --gres=gpu:1                   # request 1 GPU
#SBATCH --time=08:00:00                # hh:mm:ss walltime
#SBATCH --ntasks=1                     # 1 task (1 process)
#SBATCH --cpus-per-task=2              # a couple of CPU cores
#SBATCH --mem=64G                      # memory
#SBATCH --output=logs/mspacman_%j.out
#SBATCH --error=logs/mspacman_%j.out

echo "==== SLURM job started on $(hostname) at $(date) ===="

set -e

module load python/3.12.7

echo "Changing to project directory..."
cd /sciclone/home/mjserena/data448_RL || echo "*** CD FAILED ***"
echo "PWD after cd: $PWD"

source .venv/bin/activate

echo "Now running MsPacman.py..."
python -u MsPacman.py


