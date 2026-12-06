# TCR–pMHC specificity: structure-based scoring of SARS-CoV-2-reactive TCRs

Structural modelling (AlphaFold2 / TCRdock) plus a trained classifier, applied to
T-cell receptors drawn from a pan-infection single-cell atlas, asking whether a TCR
scores higher against its cognate epitope than against other peptides presented on
the same HLA.

## The question, and why this design

An earlier design compared 117 atlas TCRs that sit close (TCRdist < 35) to a known
binder against 500 *other* TCRs. That contrast was confounded twice over:

1. **Germline stereotypy.** Forcing TCRdist < 35 makes the cases share V genes and
   CDR3 length with their reference binder. pLDDT alone separated cases from
   background at AUC 0.853 pooled and 0.976 on the YLQ arm — i.e. the structural
   model could tell the two sets apart without knowing anything about the peptide.
2. **Cohort mismatch.** On the YLQ arm the cases came largely from an EBV/VZV
   cohort (41.7% COVID) while the background was essentially pure COVID (99.7%).

**Holding the TCR fixed and varying the peptide removes both.** Every TCR appears in
both conditions, so germline usage, CDR3 length, cohort, clonal abundance and motif
membership are controlled by construction.

## What is folded

117 TCRs × every peptide netMHCpan-4.1 called a strong binder (%Rank_EL < 0.5) on
that TCR's own HLA:

| arm | HLA | TCRs | peptides | complexes |
|---|---|---:|---:|---:|
| TTDPSFLGRY | A\*01:01 | 80 | 326 | 26,080 |
| YLQPRTFLL  | A\*02:01 | 37 | 234 |  8,658 |
| | | | | **34,738** |

All 34,738 are modelled and collated. The cognate epitope sits inside each pool, so
it is folded alongside the background rather than joined in from a separate run.

**No absolute-affinity cutoff is applied.** An earlier version added `Aff_nM < 50` on
top of the %Rank filter; that was dropped because absolute affinity is not
allele-normalised the way %Rank is, so the cutoff bit very unevenly — it removed 86%
of the A\*01:01 pool (326 → 44) but only 39% of A\*02:01 (234 → 142), starving the
background of exactly the arm whose COVID enrichment is clean. `Aff_nM` is retained
as a column, so the <50 nM subset remains recoverable without refolding.

### Itemised fold list — `folding_manifest/`

| file | rows | what it is |
|---|---:|---|
| `folding_manifest.tsv` | 34,738 | every complex folded: `complex_name`, `tcr_name`, `arm`, `peptide`, `mhc`, `is_cognate`, V/J genes, CDR3s, netMHCpan `Rank_EL`/`Rank_BA`/`Aff_nM`, and `fold_status` |
| `peptide_pools.tsv` | 560 | the two peptide backgrounds, per HLA, with affinity and the number of TCRs each is folded against |
| `tcrs.tsv` | 117 | the TCRs, with V/J + CDR3α/β, TCRdist to the nearest known binder, and atlas cell/donor counts |

## Layout

```
tcr-pmhc-specificity/
├── folding_manifest/        itemised list of all 34,738 folded complexes
├── BEAM_comparison/         notebooks, analysis scripts, figures, derived tables
│   ├── 2_3_atlas_peptide_background.ipynb      the analysis for this run
│   ├── previous_scripts/    superseded notebooks, kept for provenance
│   └── dt/, dt_out/         inputs and derived results
└── tcrdock/                 fold setup
    ├── prepare_atlas_peptide_background.py     builds the input TSV
    ├── create_tcrdock_batch_slurms.py          splits it into SLURM batches
    ├── atlas_peptide_background_*/             the submitted batch scripts
    ├── dt/                  TCRdock input TSVs
    └── dt_out/atlas_peptide_background/collated_results.tsv   34,738 × 58
```

## Reproducing

```bash
# 1. build the input TSV (34,738 complexes)
python tcrdock/prepare_atlas_peptide_background.py

# 2. split into GPU batches
python tcrdock/create_tcrdock_batch_slurms.py \
  --input_tsv dt/atlas_peptide_background_tcrdock_input.tsv \
  --out_root dt_out/atlas_peptide_background \
  --slurm_dir atlas_peptide_background_allpmhc \
  --batch_size 1200 --parallel 8 --time 24:00:00

# 3. collate, then add the pMHC–TCR interface PAE
python add_pmhc_tcr_pae_to_tsvfile.py \
  --infile  dt_out/atlas_peptide_background/collated_results.tsv \
  --outfile dt_out/atlas_peptide_background/collated_results_w_pae.tsv \
  --model_name model_2_ptm_ft4 --clobber

# 4. run 2_3_atlas_peptide_background.ipynb
```

The batch generator skips any complex that already has a `pred_*` output, so
resubmitting resumes rather than refolds. Folding used ~330 A100 GPU-hours.

## Completeness

Every file the notebooks read is in this repository — verified by parsing all
71 notebooks for path literals, resolving them, and checking each against the
tree. **54 referenced inputs, 0 missing.** The trained classifier weights are in
`models/`.

One external dependency cannot be shipped: `tcellatlas.h5ad` (24.2 GB), the
pan-infection single-cell atlas, which is third-party data held outside this
project. It is read only by `BEAM_comparison/previous_scripts/2_4_atlas_sarscov2_prediction.ipynb`,
a superseded notebook; the TCR-level tables derived from it that the current
analysis uses *are* included.

## What is not in this repository

- **Raw structures** — 20,771 `.pdb` (8.5 GB) and 22,006 `.npy` PAE/pLDDT arrays
  (4.8 GB). The per-complex summary statistics derived from them are here, in
  `tcrdock/dt_out/atlas_peptide_background/collated_results_w_pae.tsv`
  (34,738 × 61, including `pmhc_tcr_pae`).
- **Generated per-job SLURM scripts** from earlier folding runs — 24,993 files,
  machine-written one per complex by `create_tcrdock_batch_slurms.py`, which is
  here. The batch scripts for *this* run are included, under
  `tcrdock/atlas_peptide_background_*/`.
- **The Singularity container** (`.sif`, 13.8 GB). Its build recipe and the
  AlphaFold patches it applies are included, under
  `BEAM_comparison/gh_submission/container/`.
- The `_pre_ttd_removal_backup/` tree (superseded duplicates).

## A note on GitHub Pages

This repository also serves www.yizhouyu.com. A published Pages site may be no
larger than 1 GB, and this folder is ~1 GB on its own, so the repository root
carries a `_config.yml` that excludes `tcr-pmhc-specificity` from the site build.
The folder is fully present in the repository — browsable on github.com, and
included in any clone — it is simply not copied into the published website. The
site itself stays at ~128 MB.

## Also here

- `models/` — trained classifier weights, xz-compressed (see `models/README.md`).
- `session_scripts/` — ad-hoc scripts used to derive numbers quoted in the
  analysis (COVID enrichment, netMHCpan parsing, training-overlap checks,
  collation). Working scratch code kept for provenance, not a maintained library.
