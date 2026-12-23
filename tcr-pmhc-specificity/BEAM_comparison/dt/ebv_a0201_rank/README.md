# EBV x HLA-A*02:01 ranking run — BEAM_R06–R10

TCRdock targets for re-ranking the five experimentally tested BEAM Jurkat reporter
lines against the EBV A*02:01 peptide space.

## Files

| file | contents |
|---|---|
| `tcrdock_targets_R06_R10_EBV_A0201.tsv` | 4,555 complexes (5 TCRs x 911 peptides), TCRdock 11-column format |
| `ebv_a0201_panel.tsv` | the 911-peptide panel with source protein and provenance |
| `build_panel.py` | how the panel and targets were built |
| `smoke_GLCTLVAML_scored.tsv` | 5-complex pilot: R06–R10 x GLCTLVAML, folded and RF-scored |

## Panel provenance

- **905** peptides: the pre-filtered NetMHCpan EBV A*02:01 set used by the earlier
  `2_2` deploy run (`tcr_pMHC_CMV_EBV_flu_restricted_motifs_sampled_2_nonBEAM_TCRs_per_motif.csv`).
  This is ~11.5 peptides per protein, i.e. a binding-filtered subset, not a full sweep.
- **+6** canonical epitopes it was missing, from IEDB EBV records tagged HLA-A*02:01:
  `GLCTLVAML` (BMLF1), `CLGGLLTMV`, `LIVAAIVFI`, `WQLLAFFLA` (LMP2A),
  `LLDFVRFMGV`, `RPPIFIRRL` (EBNA3A).

**GLCTLVAML was absent from the 905.** It is the epitope confirmed experimentally on
one of these lines, so the original panel could not have recovered it. That is why the
canonical set was added.

`RPPIFIRRL` is canonically B*07:02-restricted; it enters via a multi-allele IEDB assay
field and is retained only as an extra decoy.

## How to run

```bash
T=<TCRdock repo>
python $T/setup_for_alphafold.py --num_runs 1 \
  --targets_tsvfile tcrdock_targets_R06_R10_EBV_A0201.tsv --output_dir <setup_dir>
python $T/run_prediction.py --verbose \
  --targets <setup_dir>/targets.tsv --outfile_prefix <out>/pred \
  --model_names model_2_ptm_ft4 \
  --data_dir $T/alphafold_params \
  --model_params_files $T/alphafold_params/params/tcrpmhc_run4_af_mhc_params_891.pkl
python $T/add_pmhc_tcr_pae_to_tsvfile.py \
  --infile <out>/pred_final.tsv --outfile <out>/pred_pae.tsv
```

`--model_names model_2_ptm_ft4` is required: the `_ft4` suffix is stripped when choosing
the AlphaFold config but is kept as the output column prefix, which is what the
`res_af2_v4_allimmrep` classifier expects for its 23 features.

`setup_for_alphafold.py` rewrites `targetid` to `T00000_...`; join results back to the
lines on `cdr3a` + `cdr3b`, not on `pdbid`.

Observed cost: 78–211 s per fold (~130 s mean) on an H100, so ~165 GPU-hours for the
full 4,555.

## Interpreting the result — training exposure

Three of the five receptors are in the classifier's fitted pool, so their scores are
not independent evidence:

| line | status |
|---|---|
| BEAM_R06 | GLCTLVAML training **positive**, seen by 4 of 5 forests |
| BEAM_R07 | in the pool but in the 15% up-front holdout — no forest saw it |
| BEAM_R08 | GLCTLVAML training **positive**, seen by 4 of 5 forests |
| BEAM_R09 | in the pool labelled **negative**: its 3 GLCTLVAML binder rows were stripped as TCRvdb duplicates while 14 negative rows against other peptides survived |
| BEAM_R10 | absent from the pool |

**BEAM_R07 and BEAM_R10 are the only genuinely naive tests.**

In the pilot the RF ordering tracked training exposure rather than structure
(R06 0.833 > R09 0.767 > R08 0.673 > R10 0.589 > R07 0.501) while `pmhc_tcr_pae` moved
only 6.40–7.25 and pLDDT was flat at ~91 — these five receptors differ by 1–2 residues
and fold near-identically.
