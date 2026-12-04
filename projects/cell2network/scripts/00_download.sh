#!/usr/bin/env bash
# 00_download.sh — fetch the id_map source and record dataset access notes.
#
# Only the HGNC complete set is downloaded here (small, ~15 MB, needed for
# id_map.tsv in 00_setup.py). The big single-cell atlases are NOT auto-downloaded
# — they are large and some are access-controlled. See the notes at the bottom
# and pull them into data/ as their own step when the relevant track needs them.
#
# Run from the repo root:  bash scripts/00_download.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$REPO_ROOT/data"
mkdir -p "$DATA"

# ---- HGNC complete set (symbol <-> Ensembl <-> UniProt) ----------------------
HGNC_URL="https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
HGNC_OUT="$DATA/hgnc_complete_set.txt"
if [[ -s "$HGNC_OUT" ]]; then
  echo "[00_download] HGNC set already present: $HGNC_OUT ($(wc -l < "$HGNC_OUT") lines)"
else
  echo "[00_download] downloading HGNC complete set ..."
  curl -fSL --retry 3 -o "$HGNC_OUT" "$HGNC_URL"
  echo "[00_download] wrote $HGNC_OUT ($(wc -l < "$HGNC_OUT") lines)"
fi

cat <<'NOTES'

[00_download] id_map source ready. Big atlases are pulled separately, e.g.:

  A  CD4 Perturb-seq (Zhu/Dann/Pritchard/Marson 2025)
       pre-computed DE .h5ad/.h5mu — VCP CLI / AWS S3 / GitHub.
       virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq
       START HERE for Track Data / Track Tool. Do NOT reprocess raw.
  B  Inflammation landscape (Nat Med 2025, s41591-025-04126-3)
       see paper data-availability (GEO/Zenodo/controlled).
  C  Circulating CD4 landscape (PubMed 38359792) — meta-analysis, public components.
  D  Tahoe-100M — DISABLED for now (team decision). Not downloaded. (was Stage 5, cancer lines)
  E  ChEMBL — REST API / bulk SQLite (Stage 4, pulled on demand by 04_chembl.py).
  F  OmniPath/SIGNOR/Reactome — via the omnipath py pkg (Stage 3, pulled on demand).

Place downloads under data/ (git-ignored). Keep this script the single source
of truth for provenance — add a block here whenever you add a dataset.
NOTES
