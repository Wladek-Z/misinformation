#!/bin/bash

#SBATCH --partition short
#SBATCH --mem-per-cpu 2G
#SBATCH --time 12:00:00
#SBATCH --job-name SWSF_k60
#SBATCH --array=1-361
#
#######################################

N=5000
s=2
x=$(sed -n -e "$SLURM_ARRAY_TASK_ID p" "parameter_files/SWSF m.txt")
y=$(sed -n -e "$SLURM_ARRAY_TASK_ID p" "parameter_files/SWSF mu.txt")

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate mphys

python ./code/epidemic_sim_copy.py -N $N -p $x -q $y -m SWSF --run -s $s -i 1 -j 100 -nS 100 -nD 1