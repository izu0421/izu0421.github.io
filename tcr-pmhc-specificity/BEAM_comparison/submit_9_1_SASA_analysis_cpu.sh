#!/bin/bash
#SBATCH --nodes=1
#SBATCH -p icelake
#SBATCH -A TEICHLAB-SL2-CPU
#SBATCH --ntasks-per-node=22
#SBATCH -t 10:00:00
#SBATCH -J SASA_Analysis
#SBATCH -e logs/SASA_Analysis_%x.e%A.err
#SBATCH -o logs/SASA_Analysis_%x.o%A.out

set -euo pipefail

cd /home/yzy21/yy/structure/BEAM_comparison
mkdir -p logs
source ~.bashrc

micromamba activate stcrpy

python 9_1_SASA_analysis.py