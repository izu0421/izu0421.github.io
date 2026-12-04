# Vitamin D pathway × Alzheimer's disease (PFC427)

**Status: retired 2026-12-04** (work ran Jul–Aug 2026). Results page: https://www.yizhouyu.com/projects/vitaminD_AD_PFC427/

Question: is vitamin D signalling in the aged human prefrontal cortex different in Alzheimer's disease, by cell type
and by sex? Data: ROSMAP PFC427 snRNA-seq (Mathys et al.), 2.33M nuclei from 427 donors (238 AD, 189 control).

## Why it stopped

| test | result |
| --- | --- |
| Canonical VDR-response score, 7 major cell types, `lmer(score ~ AD + sex + age + (1\|donor))` | higher in AD oligodendrocytes, β +0.019 (SE 0.0056), FDR 0.006; no other major type passes |
| Same score, 59 fine cell types | 2 pass FDR: capillary endothelium (FDR 0.008), Oli OPALIN (FDR 0.020) |
| Metabolism panel (15 genes) and ChEA VDR-target scores | 0 of 7 major and 0 of 59 fine types pass FDR |
| Donor level, `logit(AD ~ vitamin D score + sex + age)` | OR 1.06 (0.83–1.35), p = 0.66; age OR 1.56 per SD, p = 2e-5 |
| Sex-stratified, donor-level Cohen's d | opposite nominal directions by sex, none survive FDR |

The one robust cell-level signal did not carry to the donor level, so there was no disease-level story to follow.
The very small p-values in `results/pfc427_vitD_score_sex_celltype.csv` (`p_cell`, `FDR_cell`) treat nuclei as
independent and are not evidence; read the `*_donor` columns.

## What is here

Everything that could be published: all scripts (`*.py`, `*.R`), the gene sets (`vdr_response_genesets.json`), all
run logs (`logs/`), the aggregate per-cell-type result tables and the figure (`results/`).

## What was deleted (2026-12-04) and never published

ROSMAP data are controlled access under the AD Knowledge Portal data use agreement, so nothing individual-level is in
this repo. The local project folder (`/data/yzy21/yy/cs/vitaminD_AD_PFC427`, 882 MB) was deleted at retirement:

| file | size | content |
| --- | --- | --- |
| `data/meta.tsv` | 273 MB | per-nucleus metadata from the PFC427 release (batch, QC, cell type, donor) |
| `data/individual_metadata_deidentified.tsv` | 13 KB | per-donor sex, age at death, PMI, race, AD diagnosis |
| `data/batch_mapping_deidentified.tsv` | 18 KB | sequencing batch per donor |
| `data/Cell_types.csv` | 1 KB | cell-type list from the release |
| `results/pfc427_vitD_expr_score.parquet` | 58 MB | per-nucleus 15-gene expression + metabolism score (`extract_pfc427.py`) |
| `results/pfc427_vdr_response_scores_raw.parquet` | 56 MB | per-nucleus ChEA / canonical VDR scores (`extract_vdr_response.py`) |
| `results/pfc427_percell_annotated.parquet` | 34 MB | per-nucleus scores joined to donor metadata |
| `results/pfc427_lmm_input.{csv,parquet}`, `pfc427_lmm_finer_input.csv`, `pfc427_vdr_lmm_input.csv` | 128 + 13 + 164 + 197 MB | model inputs (per-nucleus, with donor IDs) |

The raw `PFC427_raw_data.h5ad` (read from `/data/yzy21/vitaminD_AD_PFC427`) had already been removed before retirement.

## To rerun

1. Request access to the ROSMAP PFC427 snRNA-seq data (Mathys et al.) on the AD Knowledge Portal and download
   `PFC427_raw_data.h5ad` plus the cell and individual metadata. Put the h5ad in a data directory and the metadata
   in `data/`.
2. Edit `DATA` / `PROJ` at the top of the scripts (they point at the old lab-server paths).
3. Run, in order:
   `extract_pfc427.py` → `extract_vdr_response.py` → `lmm_prep.py`, `lmm_finer_prep.py`, `vdr_lmm_prep.py`
   → `lmm_fit.R` / `lmm_fit2.R`, `lmm_finer_fit.R`, `vdr_lmm_fit.R` (R with lme4 + lmerTest)
   → `ad_logit*.py`, `sex_stats.py`, `sex_fig.py`.
