#!/usr/bin/env python3
"""
Subset 01_05_2025_TCRvdb.csv into the YLQ (YLQPRTFLL) and GLC (GLCTLVAML)
TCR sets, and flag which ones validate in the functional screen.

Per lab guidance for reproducing the pre-print numbers:
  1. Subset on epitope_aa == <peptide> -> all TCRs annotated reactive to that
     peptide in VDJdb.
  2. Within that subset, "validates" means:
       YLQPRTFLL: log2FoldChange < 0 and padj < 1e-05
       GLCTLVAML: log2FoldChange > 0 and padj < 1e-05

usage: python preprocess_ylq_glc_validation.py
input:  dt/01_05_2025_TCRvdb.csv
output: dt/YLQ_GLC_validation_sets.tsv
"""
from pathlib import Path

import pandas as pd

from combine_immrep_tcrvdb import (
    DT, EPITOPE_VALIDATION_DIRECTION, clean_mhc, compute_validates,
    load_valid_human_genes, resolve_gene_allele,
)


def main():
    df = pd.read_csv(DT / "01_05_2025_TCRvdb.csv")
    df = df.rename(columns={
        'epitope_aa': 'peptide', 'hla_long': 'mhc',
        'TRAV_IMGT': 'va', 'TRAJ_IMGT': 'ja', 'cdr3_alpha_aa': 'cdr3a',
        'TRBV_IMGT': 'vb', 'TRBJ_IMGT': 'jb', 'cdr3_beta_aa': 'cdr3b',
    })
    df['mhc'] = df['mhc'].map(clean_mhc)

    frames = []
    for peptide in EPITOPE_VALIDATION_DIRECTION:
        sub = df[df['peptide'] == peptide].copy()
        sub['epitope_group'] = peptide
        frames.append(sub)

    out = pd.concat(frames, ignore_index=True)
    out['validates'] = compute_validates(out)
    for peptide in EPITOPE_VALIDATION_DIRECTION:
        sub = out[out['peptide'] == peptide]
        n_valid = sub['validates'].sum()
        print(f"{peptide}: {n_valid} / {len(sub)} validate "
              f"({100 * n_valid / len(sub):.1f}%)")

    for col in ['peptide', 'mhc', 'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b']:
        out[col] = out[col].astype(str).str.strip()
    out['va'] = out['va'].str.replace(r'_(DV\d+)', r'/\1', regex=True)
    out['vb'] = out['vb'].str.replace(r'_(DV\d+)', r'/\1', regex=True)
    out['organism'] = 'human'
    out['mhc_class'] = 1

    # same allele-fallback handling as combine_immrep_tcrvdb.py, so these
    # complexes are ready to feed straight into create_tcrdock_slurms.py
    valid_genes_by_col = load_valid_human_genes()
    unresolved_genes = set()
    for col in ['va', 'ja', 'vb', 'jb']:
        valid_genes = valid_genes_by_col[col]
        resolved, used_fallback = [], []
        for gene in out[col]:
            g, fb = resolve_gene_allele(gene, valid_genes)
            if g is None:
                unresolved_genes.add(gene)
            resolved.append(g)
            used_fallback.append(bool(fb))
        out[col] = resolved
        out[f'{col}_allele_fallback'] = used_fallback

    unresolved = out[['va', 'ja', 'vb', 'jb']].isna().any(axis=1)
    if unresolved.any():
        print(f"dropping {unresolved.sum()} rows with no modeled gene family: "
              f"{sorted(unresolved_genes)}")
    out = out[~unresolved].copy()

    out = out.sort_values(['epitope_group', 'validates'], ascending=[True, False]).reset_index(drop=True)
    out.insert(0, 'complex_name', [f"{row.epitope_group}_{i}" for i, row in enumerate(out.itertuples())])

    ordered = ['complex_name', 'organism', 'mhc_class', 'mhc', 'peptide',
               'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b',
               'epitope_group', 'validates', 'baseMean', 'log2FoldChange', 'padj',
               'vdjdb_score', 'va_allele_fallback', 'ja_allele_fallback',
               'vb_allele_fallback', 'jb_allele_fallback']
    out = out[ordered]

    out_path = DT / "YLQ_GLC_validation_sets.tsv"
    out.to_csv(out_path, sep="\t", index=False)
    print(f"\nwrote {len(out)} rows to {out_path}")
    print(out.groupby(['epitope_group', 'validates']).size())


if __name__ == "__main__":
    main()
