#!/usr/bin/env bash
# Run the full TCR-pMHC pipeline (TCRdock structure prediction -> RF binding score)
# using the CURRENT model, res_af2_v4_allimmrep.
#
# The container image still has the superseded res_af2_v2_lowFNR baked in at
# /opt/models/ (30.5 GB uncompressed - it is why the .sif is ~14.5 GB). Rather than
# rebuild a 14 GB image to swap a 59 MB file, this script bind-mounts the current
# model from ../dt_out/ and points --model-prefix at it. The structure-prediction half
# of the image is unchanged and needs no rebuild.
#
# Usage:
#   ./run_pipeline.sh input.tsv output_dir
#
# Input TSV format: see test.tsv
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

INPUT_TSV="${1:-${SCRIPT_DIR}/test.tsv}"
OUT_DIR="${2:-${SCRIPT_DIR}/output}"

# ---- locate the image -------------------------------------------------------
if   [ -f "${SCRIPT_DIR}/cell2specificity_structure.sif" ]; then
    CONTAINER="${SCRIPT_DIR}/cell2specificity_structure.sif"
elif [ -f "${SCRIPT_DIR}/c2s_structure_latest.sif" ]; then
    CONTAINER="${SCRIPT_DIR}/c2s_structure_latest.sif"
else
    echo "ERROR: container image not found in ${SCRIPT_DIR}"
    echo "Pull it with:"
    echo "  apptainer pull oras://ghcr.io/izu0421/c2s_structure:latest"
    exit 1
fi

# ---- the model to actually use ----------------------------------------------
MODEL_DIR="${REPO_DIR}/dt_out"
MODEL_NAME="res_af2_v4_allimmrep"
for ext in .joblib .meta.json; do
    if [ ! -f "${MODEL_DIR}/${MODEL_NAME}${ext}" ]; then
        echo "ERROR: missing ${MODEL_DIR}/${MODEL_NAME}${ext}"
        exit 1
    fi
done

INPUT_TSV="$(readlink -f "${INPUT_TSV}")"
mkdir -p "${OUT_DIR}"; OUT_DIR="$(readlink -f "${OUT_DIR}")"

cat <<EOF
container : ${CONTAINER}
model     : ${MODEL_DIR}/${MODEL_NAME}  (bind-mounted, overrides the image's built-in model)
input     : ${INPUT_TSV}
output    : ${OUT_DIR}

NOTE on --threshold: run_pipeline.py defaults to 0.5. Thresholds are NOT transferable
between models - the ones calibrated for this model are derived in
6_deploy_sars_cov2.ipynb from a held-out split (recall 0.90/0.80/0.50 -> 0.189/0.294/0.529).
Pass --threshold explicitly if you need a calibrated cut rather than 0.5.

EOF

singularity run \
  --bind "$(dirname "${INPUT_TSV}"):$(dirname "${INPUT_TSV}"):ro" \
  --bind "${OUT_DIR}:${OUT_DIR}" \
  --bind "${MODEL_DIR}:/mnt/model:ro" \
  --nv \
  "${CONTAINER}" \
  --input-tsv      "${INPUT_TSV}" \
  --out-root       "${OUT_DIR}" \
  --tcrdock-dir    /opt/tcrdock \
  --data-dir       /opt/tcrdock/params \
  --model-params   /opt/tcrdock/params/tcrpmhc_run4_af_mhc_params_891.pkl \
  --model-prefix   "/mnt/model/${MODEL_NAME}" \
  --output-csv     "${OUT_DIR}/predictions.csv"

echo
echo "Done. Predictions: ${OUT_DIR}/predictions.csv"
