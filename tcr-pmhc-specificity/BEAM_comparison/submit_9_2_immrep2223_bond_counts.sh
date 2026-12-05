#!/bin/bash
#SBATCH --nodes=1
#SBATCH -p icelake
#SBATCH -A TEICHLAB-SL2-CPU
#SBATCH --ntasks-per-node=22
#SBATCH -t 02:00:00
#SBATCH -J I2223_bonds
#SBATCH -e logs/I2223_bonds_%x.e%A.err
#SBATCH -o logs/I2223_bonds_%x.o%A.out

set -euo pipefail

cd /rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison
mkdir -p logs dt

export BOND_WORKERS=20
export BOND_MANIFEST=dt/immrep2223_bond_manifest.csv
export BOND_OUT=dt/immrep2223_bond_counts.csv

/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/envs/stcrpy/bin/python 9_2_BEAM_bond_counts.py
