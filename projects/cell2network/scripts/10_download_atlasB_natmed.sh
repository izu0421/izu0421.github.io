#!/usr/bin/env bash
# 10_download_atlasB_natmed.sh — download atlas B (Inflammation PBMC landscape).
#
# Atlas B = "Interpretable Inflammation Landscape of Circulating Immune cells"
# (Nat Med 2025, DOI 10.1038/s41591-025-04126-3). Processed, QC'd, whole-
# transcriptome AnnData objects are on open Zenodo (10.5281/zenodo.14851901).
# This is the large multi-disease patient atlas the pipeline uses as the primary
# disease-direction source (Stage 1). Whole-transcriptome -> passes the >16k-gene
# single-cell filter.
#
# Downloads (per user decision — main + validation now; external + models later):
#   INFLAMMATION_ATLAS_main_afterQC.h5ad         ~17.2 GB   the main atlas
#   INFLAMMATION_ATLAS_validation_afterQC.h5ad   ~2.5  GB   validation cohort
#   INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv ~0.1 MB   sample metadata
#
# Writes to data/atlases/atlasB_natmed/ with an md5 manifest. Network+disk only.
# Idempotent: curl -C - resumes; skips files already complete.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$REPO/data/atlases/atlasB_natmed"
# NB: Zenodo file downloads use the VERSIONED record id (14851902), not the
# concept id (14851901), and the /api/records/.../files/<key>/content path.
BASE="https://zenodo.org/api/records/14851902/files"
mkdir -p "$OUT"
cd "$OUT"

FILES=(
  INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv
  INFLAMMATION_ATLAS_validation_afterQC.h5ad
  INFLAMMATION_ATLAS_main_afterQC.h5ad
)

echo "[10] downloading atlas B (Nat Med Inflammation PBMC) -> $OUT"
for f in "${FILES[@]}"; do
  echo "[10]   $f"
  curl -fSL --retry 5 --retry-delay 10 -C - -o "$f" "$BASE/$f/content"
done

echo "[10] writing md5 manifest"
{
  printf "file\tbytes\tmd5\n"
  for f in "${FILES[@]}"; do
    printf "%s\t%s\t%s\n" "$f" "$(stat -c%s "$f")" "$(md5sum "$f" | cut -d' ' -f1)"
  done
} > DOWNLOAD_MANIFEST.tsv

echo "[10] done."
ls -la "$OUT"
cat DOWNLOAD_MANIFEST.tsv
