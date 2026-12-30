#!/bin/bash

#SBATCH --partition short
#SBATCH --mem-per-cpu 2G
#SBATCH --time 12:00:00
#SBATCH --job-name BA_1000
#SBATCH --array=100-1000
#
#######################################

N=5000
s=2
x=$(sed -n -e "$SLURM_ARRAY_TASK_ID p" "parameter_files/1000.txt")

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate mphys

python ./code/epidemic_sim.py -N $N -p 15 -m BA --run -s $s -i 1 -j $x --specj -nS 100 -nD 1