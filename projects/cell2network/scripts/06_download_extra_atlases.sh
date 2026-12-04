#!/usr/bin/env bash
# 06_download_extra_atlases.sh
# Download SUPPLEMENTARY autoimmune PBMC/blood scRNA-seq atlases that are NOT
# already inside spec atlases B or C. Overlap was checked against:
#   - Atlas B (Inflammation landscape): reused-dataset list in its GitHub repo
#     (INFLAMMATION_ATLAS_datasets_curated.csv, author-year labels mapped to GEO)
#   - Atlas C (circulating CD4 meta-analysis): one meta_analysis/<accession>/
#     folder per reused dataset (definitive accession list)
# See data/OVERLAP_CHECK.md for the full cross-reference.
#
# DROPPED as overlapping (already in atlas C — do NOT re-download):
#   GSE144744 (MS)      -> atlas C meta_analysis/GSE144744
#   GSE195452 (SSc)     -> atlas C meta_analysis/GSE195452
#
# Downloads only the 6 CLEAN datasets. Run on teichlab-1 (direct internet):
#   bash scripts/06_download_extra_atlases.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO_ROOT/data/extra_atlases"
mkdir -p "$OUT"

# accession -> space-separated list of supplementary files to fetch
declare -A FILES=(
  # UC, colon+blood immune, 15 patients — PROCESSED sparse UMI matrix available
  [GSE125527]="GSE125527_UMI_cell_table_sparse.csv.gz GSE125527_cell_metadata.csv.gz GSE125527_gene_id_rownames.csv.gz GSE125527_cell_id_colnames.csv.gz GSE125527_Tcell_cluster.csv.gz GSE125527_Bcell_cluster.csv.gz"
  # UC, circulating, responder/non-responder — RAW.tar (per-sample matrices inside)
  [GSE261334]="GSE261334_RAW.tar"
  # RA, sorted CD4/CD8/B blood, flare vs remission
  [GSE245403]="GSE245403_RAW.tar"
  # RA, inflammatory arthritis — NOTE: series supp is edgeR DEG spreadsheets only;
  # per-cell matrices are in per-sample GSM supp / SRA (not fetched here).
  [GSE255108]="GSE255108_edgeR_DEGs_2024-08-08.xlsx"
  # T1D, recent-onset, blood, longitudinal — combined counts
  [GSE243270]="GSE243270_P454-1_AAAKWLNHV_220426_combined_counts.csv.gz"
  # psoriasis / inflammatory SKIN (not PBMC — tissue comparator only)
  [GSE150672]="GSE150672_Skin_Expression_counts.csv.gz GSE150672_rsem.genes.count.matrix.txt.gz"
)

geo_base () { local g="$1"; echo "https://ftp.ncbi.nlm.nih.gov/geo/series/${g:0:${#g}-3}nnn/${g}/suppl"; }

MANIFEST="$OUT/DOWNLOAD_MANIFEST.tsv"
echo -e "accession\tfile\tbytes\tmd5" > "$MANIFEST"

for gse in "${!FILES[@]}"; do
  base="$(geo_base "$gse")"
  dest="$OUT/$gse"; mkdir -p "$dest"
  for fn in ${FILES[$gse]}; do
    url="$base/$fn"
    echo "[06] $gse  <-  $fn"
    curl -fSL --retry 3 -o "$dest/$fn" "$url"
    sz=$(stat -c%s "$dest/$fn" 2>/dev/null || stat -f%z "$dest/$fn")
    md5=$(md5sum "$dest/$fn" 2>/dev/null | cut -d' ' -f1 || md5 -q "$dest/$fn")
    echo -e "${gse}\t${fn}\t${sz}\t${md5}" >> "$MANIFEST"
  done
  # untar RAW archives in place
  for tar in "$dest"/*_RAW.tar; do
    [ -e "$tar" ] || continue
    echo "[06] untar $(basename "$tar")"
    tar -xf "$tar" -C "$dest" && echo "  extracted -> $dest"
  done
done

echo "[06] done. Manifest: $MANIFEST"
cat "$MANIFEST"
