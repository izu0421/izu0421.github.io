#!/bin/bash
#SBATCH --nodes=1
#SBATCH -p icelake
#SBATCH -A TEICHLAB-SL2-CPU
#SBATCH --ntasks-per-node=22
#SBATCH -t 04:00:00
#SBATCH -J BEAM_bonds
#SBATCH -e logs/BEAM_bonds_%x.e%A.err
#SBATCH -o logs/BEAM_bonds_%x.o%A.out

set -euo pipefail

cd /rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison
mkdir -p logs dt

export BOND_WORKERS=20

/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/envs/stcrpy/bin/python 9_2_BEAM_bond_counts.py
