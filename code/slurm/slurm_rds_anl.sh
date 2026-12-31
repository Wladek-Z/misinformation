#!/bin/bash

#SBATCH --partition short
#SBATCH --mem-per-cpu 4G
#SBATCH --time 12:00:00
#SBATCH --job-name RDS_anl
#
#######################################

N=5000
s=2
nS=100
nD=1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate mphys

python code/epidemic_anl_copy.py --results -s $s -nS $nS -nD $nD -p "parameter_files/SWSF m.txt" -q "parameter_files/SWSF mu.txt" -m SWSF
python code/epidemic_anl_copy.py --results -s $s -nS $nS -nD $nD -p "parameter_files/DCSB m.txt" -q "parameter_files/DCSB nu.txt" -m DCSB
python code/epidemic_anl_copy.py --results -s $s -nS $nS -nD $nD -p "parameter_files/ER p.txt" -m ER
python code/epidemic_anl_copy.py --results -s $s -nS $nS -nD $nD -p "parameter_files/BA m.txt" -m BA
python code/epidemic_anl_copy.py --results -s $s -nS $nS -nD $nD -p "parameter_files/REG d.txt" -m REG