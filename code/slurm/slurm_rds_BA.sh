#!/bin/bash

#SBATCH --partition short
#SBATCH --mem-per-cpu 2G
#SBATCH --time 12:00:00
#SBATCH --job-name BA_randS
#
#######################################

N=5000
p=15
s=1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate mphys

python ./code/epidemic_sim.py -N $N -p $p -m BA --run --randomspreader -s $s -i 0 -j 100 -n 4999 1 0 0 0