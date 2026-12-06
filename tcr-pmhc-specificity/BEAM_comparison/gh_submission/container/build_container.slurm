#!/bin/bash
#SBATCH --job-name=build_container
#SBATCH --partition=icelake
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH -A TEICHMANN-SL3-CPU
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/yzy21/yy/structure/container/build_container_%j.log
#SBATCH --error=/home/yzy21/yy/structure/container/build_container_error_%j.log

set -euo pipefail

ROOT_DIR="/home/yzy21/yy/structure"
DEF_FILE="$ROOT_DIR/container/cell2specificity_structure.def"
SIF_FILE="$ROOT_DIR/container/cell2specificity_structure.sif"

echo "Building on node: $HOSTNAME"

export APPTAINER_TMPDIR=/local/$USER/apptainer_tmp
export APPTAINER_CACHEDIR=/local/$USER/apptainer_cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

apptainer build "$SIF_FILE" "$DEF_FILE"

echo "Build complete: $SIF_FILE"
