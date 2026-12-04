#!/usr/bin/env bash
# 13_download_perturb_atlas.sh — Dataset A: CD4 CRISPRi Perturb-seq atlas
# (Zhu, Dann, ... Pritchard & Marson 2025, bioRxiv 10.64898/2025.12.23.696273).
#
# Spec rule: "pre-computed DE .h5ad/.h5mu — start here, don't reprocess raw."
# The 12 D*_*.assigned_guide.h5ad files are the RAW 22M-cell atlas (118-173 GB
# EACH, ~1.75 TB total) — we deliberately DO NOT download those.
#
# We fetch the analysis-ready DE tier from the public S3 bucket (anonymous):
#   GWCD4i.DE_stats.h5ad        16.8 GB  <- Stage-2 reversal-scoring INPUT
#                                          33,983 obs = (perturbed gene x
#                                          {Rest,Stim8hr,Stim48hr}) x 10,282
#                                          downstream genes
#   suppl_tables/DE_stats.suppl_table.csv          4.8 MB  flat DE table
#   suppl_tables/sgrna_library_metadata...csv      9.9 MB  guide library
#   suppl_tables/sample_metadata.suppl_table.csv   small   sample sheet
#   data_sharing_readme.md                         tiny    file descriptions
#
# Optional heavier DE files (NOT downloaded by default; uncomment to add):
#   GWCD4i.pseudobulk_merged.h5ad     44.6 GB  pseudobulk (guide x donor x cond)
#   GWCD4i.DE_stats.by_donors.h5mu    16.9 GB  DE split by donor
#   GWCD4i.DE_stats.by_guide.h5mu     29.4 GB  DE split by guide
set -euo pipefail

BASE="https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data"
DEST="/data/yzy21/yy/cs/cell2network/data/perturb_atlas"
mkdir -p "$DEST/suppl_tables"
cd "$DEST"

fetch() {  # url  outpath
  local url="$1" out="$2"
  if [ -s "$out" ]; then echo "[13] exists, skip: $out ($(stat -c%s "$out") B)"; return; fi
  echo "[13] downloading: $out"
  curl -fSL -C - "$url" -o "$out"
}

fetch "$BASE/data_sharing_readme.md"                          "data_sharing_readme.md"
fetch "$BASE/suppl_tables/DE_stats.suppl_table.csv"           "suppl_tables/DE_stats.suppl_table.csv"
fetch "$BASE/suppl_tables/sgrna_library_metadata.suppl_table.csv" "suppl_tables/sgrna_library_metadata.suppl_table.csv"
fetch "$BASE/suppl_tables/sample_metadata.suppl_table.csv"    "suppl_tables/sample_metadata.suppl_table.csv"
fetch "$BASE/GWCD4i.DE_stats.h5ad"                            "GWCD4i.DE_stats.h5ad"

# --- optional (uncomment if needed downstream) ---
# fetch "$BASE/GWCD4i.pseudobulk_merged.h5ad"     "GWCD4i.pseudobulk_merged.h5ad"
# fetch "$BASE/GWCD4i.DE_stats.by_donors.h5mu"    "GWCD4i.DE_stats.by_donors.h5mu"
# fetch "$BASE/GWCD4i.DE_stats.by_guide.h5mu"     "GWCD4i.DE_stats.by_guide.h5mu"

echo "[13] writing md5 manifest"
: > DOWNLOAD_MANIFEST.tsv
printf "file\tbytes\tmd5\n" >> DOWNLOAD_MANIFEST.tsv
for f in data_sharing_readme.md GWCD4i.DE_stats.h5ad \
         suppl_tables/DE_stats.suppl_table.csv \
         suppl_tables/sgrna_library_metadata.suppl_table.csv \
         suppl_tables/sample_metadata.suppl_table.csv; do
  if [ -s "$f" ]; then
    printf "%s\t%s\t%s\n" "$f" "$(stat -c%s "$f")" "$(md5sum "$f" | cut -d' ' -f1)" >> DOWNLOAD_MANIFEST.tsv
  fi
done
echo "[13] DONE"
cat DOWNLOAD_MANIFEST.tsv
