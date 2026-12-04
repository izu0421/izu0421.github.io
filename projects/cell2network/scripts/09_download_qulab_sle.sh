#!/usr/bin/env bash
# 09_download_qulab_sle.sh — download the one NEW, on-target single-cell dataset
# from the atlas-D (Qu-lab pan-autoimmune) component list after deduplication.
#
# Dedup result (see data/OVERLAP_CHECK.md, atlas-D section): of atlas D's 21
# components, 5 are duplicates of data we already hold (GSE125527 UC = our
# download; GSE138266/GSE144744 MS, GSE157278 pSS, HRA000155 RA = atlas C), 4 are
# access-gated (SCP259, SDY997, HRA003613, HRA011522), and of the 12 freely
# downloadable NEW sets, 11 are psoriasis/SSc skin+tissue (off-target for a
# circulating-CD4 design). The single on-target blood dataset is:
#
#   GSE137029 — Perez et al. (PMID 33127880): multiplexed droplet scRNA-seq of
#   ~1M PBMC immune cells, SLE patients + healthy controls. Adds SLE to our
#   circulating-immune disease coverage. Processed sparse matrices provided as
#   two MatrixMarket triplets: `sle` (~250k cells) and `flare` (~50k cells).
#
# Writes to data/extra_atlases/GSE137029/ with an md5 manifest. Network+disk
# only (no GPU) — safe to run alongside other jobs. Idempotent: skips files that
# already exist with the expected size.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$REPO/data/extra_atlases/GSE137029"
BASE="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE137nnn/GSE137029/suppl"
mkdir -p "$OUT"
cd "$OUT"

FILES=(
  GSE137029_sle.barcodes.txt.gz
  GSE137029_sle.genes.txt.gz
  GSE137029_sle.mtx.gz
  GSE137029_flare.barcodes.txt.gz
  GSE137029_flare.genes.txt.gz
  GSE137029_flare.mtx.gz
)

echo "[09] downloading GSE137029 (SLE PBMC scRNA-seq) -> $OUT"
for f in "${FILES[@]}"; do
  echo "[09]   $f"
  curl -fSL --retry 3 --retry-delay 5 -C - -o "$f" "$BASE/$f"
done

echo "[09] writing md5 manifest"
{
  printf "file\tbytes\tmd5\n"
  for f in "${FILES[@]}"; do
    printf "%s\t%s\t%s\n" "$f" "$(stat -c%s "$f")" "$(md5sum "$f" | cut -d' ' -f1)"
  done
} > DOWNLOAD_MANIFEST.tsv

echo "[09] done. Files:"
ls -la "$OUT"
echo "[09] manifest:"
cat DOWNLOAD_MANIFEST.tsv
