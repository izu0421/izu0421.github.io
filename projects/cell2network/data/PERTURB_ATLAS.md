# Dataset A — CD4 CRISPRi Perturb-seq atlas (perturbation atlas)

**Source:** Zhu, Dann, ... Pritchard & Marson 2025, "Genome-scale perturb-seq in
primary human CD4+ T cells", bioRxiv 10.64898/2025.12.23.696273.
**Public S3 (anonymous):** s3://genome-scale-tcell-perturb-seq/marson2025_data/
**Virtual Cells Platform:** virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq

## What we downloaded (analysis-ready DE tier; spec: "start here, don't reprocess raw")
Location on server: `data/perturb_atlas/`

| File | Size | Content |
|---|---|---|
| GWCD4i.DE_stats.h5ad | 16.8 GB | **Stage-2 reversal-scoring INPUT** |
| suppl_tables/DE_stats.suppl_table.csv | 4.8 MB | flat DE table |
| suppl_tables/sgrna_library_metadata.suppl_table.csv | 9.9 MB | guide library |
| suppl_tables/sample_metadata.suppl_table.csv | 3 KB | sample sheet |
| data_sharing_readme.md | 27 KB | file descriptions |

## GWCD4i.DE_stats.h5ad structure (verified)
- **n_obs = 33,983** = one row per (perturbed gene x culture_condition)
  - culture_condition in {Rest, Stim8hr, Stim48hr}  (the 3 activation contexts)
  - obs.target_contrast_gene_name = perturbed (knocked-down) gene
  - obs.target_contrast = Ensembl gene ID
  - QC: ontarget_significant, ontarget_effect_size, n_downstream, n_guides,
    distal_offtarget_flag, neighboring_gene_KD, low_target_gex, guide_correlation_*
- **n_vars = 10,282** = downstream (measured) genes; var.gene_name / var.gene_ids
- **layers** (per perturbation x downstream gene):
  - log_fc    <- directional KD effect (logFC)
  - zscore    <- standardized effect (recommended for reversal correlation)
  - p_value, adj_p_value  <- significance (10% FDR used in paper)
  - lfcSE     <- logFC standard error
  - baseMean  <- baseline expression

## NOT downloaded (deliberate)
- 12x D{1-4}_{Rest,Stim8hr,Stim48hr}.assigned_guide.h5ad = RAW 22M-cell atlas,
  118-173 GB EACH (~1.75 TB total). Spec: do not reprocess raw.
- Optional heavier DE files (available, commented in script 13):
  GWCD4i.pseudobulk_merged.h5ad (44.6 GB), DE_stats.by_donors.h5mu (16.9 GB),
  DE_stats.by_guide.h5mu (29.4 GB).

## Stage-2 wiring
For each disease direction (Stage 1, per-gene logFC healthy->disease):
  reversal_score(KD, disease, context) = -correlation( KD.log_fc[context] ,
                                                        disease_direction )
over the intersection of downstream genes x disease-signature genes. A negative
correlation (KD moves cells opposite to disease) = candidate reversal. Rank per
(disease, context); emit reversal_ranking.parquet (frozen contract).

## md5 manifest: data/perturb_atlas/DOWNLOAD_MANIFEST.tsv
GWCD4i.DE_stats.h5ad = 4a7f5237781829bb3a9dd9d9aa54bb58 (16,786,240,107 B)
