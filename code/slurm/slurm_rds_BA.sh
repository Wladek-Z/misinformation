#!/bin/bash

#SBATCH --partition short
#SBATCH --mem-per-cpu 2G
#SBATCH --time 12:00:00
#SBATCH --job-name BA_k30
#
#######################################

N=5000
p=15
s=2

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate mphys

python ./code/epidemic_sim.py -N $N -p $p -m BA -s $s -i 1 -j 100 --run -nS 100 -nD 1