#!/usr/bin/env python3
"""
Turn the ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv VDJdb export into one
TCRdock-ready TSV covering all five screened epitopes, ready to feed straight
into create_tcrdock_batch_slurms.py.

This supersedes preprocess_ylq_glc_validation.py for the 01-10-2026 export:
that script covered only YLQ/GLC and derived "validates" from
log2FoldChange/padj. The new export instead carries explicit one-hot label
columns pos / neg / ambiguous (exactly one is 1 in every row), so no
direction convention is needed - `pos` IS the validated binder call.

The epitope panel (peptide -> organism, HLA) is read from table.tsv rather
than hardcoded; it is the authoritative key for the five screened epitopes.

usage: python preprocess_ttd_validation.py
inputs:
  ../BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv
  ../BEAM_comparison/table.tsv
output:
  dt/ttd_gil_ylq_nlv_glc_tcrdock_input.tsv
"""
from pathlib import Path

import pandas as pd

from combine_immrep_tcrvdb import (
    DT, REQUIRED, clean_mhc, load_valid_human_genes, resolve_gene_allele,
)

BEAM = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison")
TTD_CSV = BEAM / "ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
PANEL_TSV = BEAM / "table.tsv"
OUT_TSV = DT / "ttd_gil_ylq_nlv_glc_tcrdock_input.tsv"

LABEL_COLS = ['pos', 'neg', 'ambiguous']


def load_panel() -> pd.DataFrame:
    """The five screened epitopes, with organism and HLA, from table.tsv."""
    panel = pd.read_csv(PANEL_TSV, sep="\t")
    panel['hla'] = panel['HLA'].map(clean_mhc)
    return panel.rename(columns={'Epitope': 'peptide',
                                 'Abbreviation': 'epitope_abbrev',
                                 'Organism': 'epitope_organism'})


def main():
    df = pd.read_csv(TTD_CSV)
    print(f"read {len(df)} rows from {TTD_CSV.name}")

    # exactly one of pos/neg/ambiguous is set in every row - assert it rather
    # than trusting it, because every downstream label depends on it
    sums = df[LABEL_COLS].sum(axis=1)
    assert (sums == 1).all(), f"label columns are not one-hot: {sums.value_counts().to_dict()}"
    print(f"labels: {df.pos.sum()} pos, {df.neg.sum()} neg, {df.ambiguous.sum()} ambiguous")

    df = df.rename(columns={
        'epitope_aa': 'peptide', 'hla_long': 'mhc',
        'TRAV_IMGT': 'va', 'TRAJ_IMGT': 'ja', 'cdr3_alpha_aa': 'cdr3a',
        'TRBV_IMGT': 'vb', 'TRBJ_IMGT': 'jb', 'cdr3_beta_aa': 'cdr3b',
    })
    df['mhc'] = df['mhc'].map(clean_mhc)

    # attach the panel, and check the export's own HLA agrees with table.tsv
    panel = load_panel()
    missing = set(df['peptide']) - set(panel['peptide'])
    assert not missing, f"epitopes absent from table.tsv: {sorted(missing)}"
    df = df.merge(panel[['peptide', 'epitope_abbrev', 'epitope_organism', 'hla']],
                  on='peptide', how='left', validate='m:1')
    disagree = df[df['mhc'] != df['hla']]
    assert disagree.empty, f"{len(disagree)} rows disagree with table.tsv on HLA"
    df = df.drop(columns='hla')
    print(f"panel: {df.epitope_abbrev.nunique()} epitopes, "
          f"{sorted(df.epitope_organism.unique())}")

    for col in ['peptide', 'mhc', 'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b']:
        df[col] = df[col].astype(str).str.strip()
    # this export uses TRAV14_DV4*01; TCRdock's germline db uses TRAV14/DV4*01
    df['va'] = df['va'].str.replace(r'_(DV\d+)', r'/\1', regex=True)
    df['vb'] = df['vb'].str.replace(r'_(DV\d+)', r'/\1', regex=True)
    df['organism'] = 'human'
    df['mhc_class'] = 1

    # same allele-fallback handling as combine_immrep_tcrvdb.py
    valid_genes_by_col = load_valid_human_genes()
    unresolved_genes = set()
    for col in ['va', 'ja', 'vb', 'jb']:
        valid_genes = valid_genes_by_col[col]
        resolved, used_fallback = [], []
        for gene in df[col]:
            g, fb = resolve_gene_allele(gene, valid_genes)
            if g is None:
                unresolved_genes.add(gene)
            resolved.append(g)
            used_fallback.append(bool(fb))
        df[col] = resolved
        df[f'{col}_allele_fallback'] = used_fallback
        n_fb = sum(used_fallback)
        print(f"  {col}: {n_fb} rows fell back to *01")

    unresolved = df[['va', 'ja', 'vb', 'jb']].isna().any(axis=1)
    if unresolved.any():
        print(f"dropping {unresolved.sum()} rows with no modeled gene family: "
              f"{sorted(unresolved_genes)}")
    df = df[~unresolved].copy()

    # tcr_id is unique across the export, so it makes a stable complex_name;
    # keep it as its own column too so results can be joined back to the labels
    df = df.sort_values(['epitope_abbrev', 'pos'], ascending=[True, False]).reset_index(drop=True)
    df.insert(0, 'complex_name', df['tcr_id'])
    assert df['complex_name'].is_unique, "complex_name must be unique per job"

    ordered = (['complex_name'] + REQUIRED
               + ['tcr_id', 'epitope_abbrev', 'epitope_organism']
               + LABEL_COLS
               + ['vdjdb_score',
                  'va_allele_fallback', 'ja_allele_fallback',
                  'vb_allele_fallback', 'jb_allele_fallback'])
    df = df[ordered]

    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_TSV, sep="\t", index=False)
    print(f"\nwrote {len(df)} complexes to {OUT_TSV}")
    print(df.groupby(['epitope_abbrev', 'epitope_organism'])[LABEL_COLS].sum().to_string())


if __name__ == "__main__":
    main()
