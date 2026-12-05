#!/bin/bash

#SBATCH --partition short
#SBATCH --mem-per-cpu 2G
#SBATCH --time 12:00:00
#SBATCH --job-name SWSF
#SBATCH --array=1-400
#
#######################################

N=5000

x=$(sed -n -e "$SLURM_ARRAY_TASK_ID p" "./parameter_files/SWSF m.txt")
y=$(sed -n -e "$SLURM_ARRAY_TASK_ID p" "./parameter_files/SWSF mu.txt")

echo "Task $SLURM_ARRAY_TASK_ID: p=$x q=$y"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate mphys

python ./code/network_gen.py -N $N -p "$x" -q "$y" -m SWSF --samples -n 10