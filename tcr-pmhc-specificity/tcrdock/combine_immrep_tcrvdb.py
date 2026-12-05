#!/usr/bin/env python3
"""
Combine IMMREP23, IMMREP25 and the 01_05_2025_TCRvdb VDJdb export into one
TCRdock-ready TSV (columns: organism mhc_class mhc peptide va ja cdr3a vb jb cdr3b),
plus label/source/provenance metadata.

usage: python combine_immrep_tcrvdb.py
inputs (expected in dt/):
  IMMREP23/data/VDJdb_paired_chain.csv
  IMMREP23/data/solutions.csv
  immrep2025_for_release.tsv
  01_05_2025_TCRvdb.csv
  ref/adaptive_to_imgt_human.csv   (Adaptive -> IMGT V/J gene lookup, from
                                    github.com/seshadrilab/tcrconvertr, MIT licensed)
output:
  dt/combined_immrep23_immrep25_tcrvdb.tsv
"""
import csv
import re
from pathlib import Path

import pandas as pd

DT = Path("dt")
TCRDOCK_DIR = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock")

REQUIRED = ['organism', 'mhc_class', 'mhc', 'peptide', 'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b']

# TCRvdb functional-screen validation (only exists for these two peptides):
# a TCR "validates" if it passes padj and the peptide-specific log2FoldChange
# sign convention (see preprocess_ylq_glc_validation.py for the origin of this).
PADJ_CUTOFF = 1e-05
EPITOPE_VALIDATION_DIRECTION = {
    'YLQPRTFLL': 'neg',
    'GLCTLVAML': 'pos',
}


def compute_validates(df: pd.DataFrame) -> pd.Series:
    result = pd.Series(False, index=df.index)
    for peptide, direction in EPITOPE_VALIDATION_DIRECTION.items():
        mask = df['peptide'] == peptide
        lfc_ok = df['log2FoldChange'] < 0 if direction == 'neg' else df['log2FoldChange'] > 0
        result[mask] = (lfc_ok & (df['padj'] < PADJ_CUTOFF)).fillna(False)[mask]
    return result

# Adaptive reports these as ambiguous within/between near-identical V-gene family
# members (its sequencing can't resolve them). We pick one representative member
# so TCRdock has a concrete germline to model, and flag the row as ambiguous so
# it can be filtered out downstream if allele-level precision matters.
ADAPTIVE_AMBIGUOUS_FALLBACK = {
    'TCRBV03-01/03-02': 'TRBV3-1*01',
    'TCRBV05-X':        'TRBV5-1*01',
    'TCRBV06-02/06-03': 'TRBV6-2*01',
    'TCRBV06-X':        'TRBV6-1*01',
    'TCRBV07-X':        'TRBV7-2*01',
    'TCRBV11-X':        'TRBV11-1*01',
    'TCRBV12-03/12-04': 'TRBV12-3*01',
    'TCRBV12-X':        'TRBV12-3*01',
    'TCRBV20-X':        'TRBV20-1*01',
}


def load_adaptive_lookup():
    lookup = {}
    with open(DT / "ref" / "adaptive_to_imgt_human.csv") as f:
        for row in csv.DictReader(f):
            lookup[row['adaptive']] = row['imgt']
    return lookup


def adaptive_to_imgt(code, lookup):
    if code in lookup:
        return lookup[code], False
    if code in ADAPTIVE_AMBIGUOUS_FALLBACK:
        return ADAPTIVE_AMBIGUOUS_FALLBACK[code], True
    raise KeyError(f"no IMGT mapping for Adaptive gene code {code!r}")


def load_valid_human_genes():
    """Gene ids (with allele) that TCRdock actually has a germline structure for.

    V genes need an entry in new_human_vg_alignments_v1.tsv (the structural
    alignment used to build AlphaFold templates) -- combo_xcr_w_mouse_and_human.tsv
    alone is a broader sequence reference and includes alleles with no alignment.
    J genes are only checked against combo_xcr_w_mouse_and_human.tsv.
    """
    v_genes, j_genes = set(), set()
    combo_path = TCRDOCK_DIR / "tcrdock" / "tcrdist" / "db" / "combo_xcr_w_mouse_and_human.tsv"
    with open(combo_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['organism'] == 'human' and row['chain'] in ('A', 'B') and row['region'] == 'J':
                j_genes.add(row['id'])

    valign_path = TCRDOCK_DIR / "tcrdock" / "db" / "new_human_vg_alignments_v1.tsv"
    with open(valign_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            v_genes.add(row['v_gene'])

    return {'va': v_genes, 'vb': v_genes, 'ja': j_genes, 'jb': j_genes}


def resolve_gene_allele(gene: str, valid_genes: set):
    """Return (resolved_gene, used_fallback_allele). None if the gene family
    itself (ignoring allele) isn't in TCRdock's database at all."""
    if gene in valid_genes:
        return gene, False
    base = gene.split('*')[0]
    fallback = f"{base}*01"
    if fallback in valid_genes:
        return fallback, True
    return None, None


def load_valid_mhc_alleles():
    """2-field alleles (e.g. 'A*08:01') with protein sequence coverage in
    TCRdock's MHC database. The fasta headers are 3/4-field IMGT accessions
    (e.g. 'A*01:01:01:01'), so coverage of a 2-field allele means some entry
    starts with '<allele>:'. Unlike TCR V/J genes there is no *01-style
    fallback for a missing allele -- if the family isn't there at all
    (e.g. no A*08 entries whatsoever), nothing can be modeled for it."""
    path = TCRDOCK_DIR / "tcrdock" / "db" / "hla_prot_plus_trimmed_minus_funny_w_CD1s_nr_v2.fasta"
    fasta_alleles = set()
    with open(path) as f:
        for line in f:
            if line.startswith('>'):
                fasta_alleles.add(line[1:].strip())

    def has_coverage(allele):
        return any(a == allele or a.startswith(allele + ':') for a in fasta_alleles)

    return has_coverage


def clean_mhc(allele: str) -> str:
    allele = allele.strip()
    allele = re.sub(r'^HLA-', '', allele)
    return allele


def load_immrep23_train():
    train = pd.read_csv(DT / "IMMREP23" / "data" / "VDJdb_paired_chain.csv")
    train = train.rename(columns={
        'Peptide': 'peptide', 'HLA': 'mhc', 'Va': 'va', 'Ja': 'ja', 'CDR3a': 'cdr3a',
        'Vb': 'vb', 'Jb': 'jb', 'CDR3b': 'cdr3b', 'Target': 'label',
    })
    train['source'] = 'immrep23_train'
    train = train[['source', 'peptide', 'mhc', 'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b', 'label']].copy()
    train['mhc'] = train['mhc'].map(clean_mhc)
    train['va_ambiguous'] = False
    train['vb_ambiguous'] = False
    return train


def load_immrep23_test():
    test = pd.read_csv(DT / "IMMREP23" / "data" / "solutions.csv")
    test = test.rename(columns={
        'Peptide': 'peptide', 'HLA': 'mhc', 'Va': 'va', 'Ja': 'ja', 'CDR3a': 'cdr3a',
        'Vb': 'vb', 'Jb': 'jb', 'CDR3b': 'cdr3b', 'Label': 'label',
    })
    test['source'] = 'immrep23_test'
    test = test[['source', 'peptide', 'mhc', 'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b', 'label']].copy()
    test['mhc'] = test['mhc'].map(clean_mhc)
    test['va_ambiguous'] = False
    test['vb_ambiguous'] = False
    return test


def load_immrep23():
    return pd.concat([load_immrep23_train(), load_immrep23_test()], ignore_index=True)


# IMMREP22's true_set/testSet_Global.txt has no MHC/HLA column at all -- just
# TCR sequences and the ground-truth epitope. Its own README says the epitopes
# come from VDJdb, so we look up each epitope's restricting allele from our
# other VDJdb-derived sources (TCRvdb, then IMMREP23 for the ones TCRvdb
# doesn't have) rather than guessing. Every epitope resolved to one dominant
# allele in both sources (no real ambiguity).
IMMREP22_EPITOPE_MHC = {
    'ATDALMTGF':  'A*01:01',
    'CINGVCWTV':  'A*02:01',
    'GILGFVFTL':  'A*02:01',
    'GLCTLVAML':  'A*02:01',
    'GPRLGVRAT':  'B*07:02',
    'HPVTKYIM':   'A*08:01',
    'KSKRTPMGF':  'B*57:01',
    'LLWNGPMAV':  'A*02:01',
    'LTDEMIAQY':  'A*01:01',
    'NLVPMVATV':  'A*02:01',
    'NQKLIANQF':  'B*15:01',
    'NYNYLYRLF':  'A*24:02',
    'RAQAPPPSW':  'B*57:01',
    'SPRWYFYYL':  'B*07:02',
    'TPRVTGGGAM': 'B*07:02',
    'TTDPSFLGRY': 'A*01:01',
    'YLQPRTFLL':  'A*02:01',
}


def load_immrep22_test():
    df = pd.read_csv(DT / "IMMREP22" / "true_set" / "testSet_Global.txt", sep="\t")
    df = df.rename(columns={
        'Epitope_GroundTruth': 'peptide', 'TRAV': 'va', 'TRAJ': 'ja', 'TRA_CDR3': 'cdr3a',
        'TRBV': 'vb', 'TRBJ': 'jb', 'TRB_CDR3': 'cdr3b',
    })
    df['mhc'] = df['peptide'].map(IMMREP22_EPITOPE_MHC)
    unmapped = df['mhc'].isna().sum()
    if unmapped:
        print(f"WARNING: {unmapped} immrep22 rows have no known MHC for their peptide, dropping")
        df = df[df['mhc'].notna()]
    df['source'] = 'immrep22_test'
    df['label'] = 1  # ground-truth ground TCR:epitope pairs from the actual challenge; no negatives in this file
    df['va_ambiguous'] = False
    df['vb_ambiguous'] = False
    return df[['source', 'peptide', 'mhc', 'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b', 'label', 'va_ambiguous', 'vb_ambiguous']]


def load_tcrvdb():
    df = pd.read_csv(DT / "01_05_2025_TCRvdb.csv")
    df = df.rename(columns={
        'epitope_aa': 'peptide', 'hla_long': 'mhc',
        'TRAV_IMGT': 'va', 'TRAJ_IMGT': 'ja', 'cdr3_alpha_aa': 'cdr3a',
        'TRBV_IMGT': 'vb', 'TRBJ_IMGT': 'jb', 'cdr3_beta_aa': 'cdr3b',
    })
    df['source'] = 'tcrvdb'
    # default: VDJdb-annotated observed pairs, no functional readout -> treat as binder.
    # For YLQ/GLC, which do have a functional validation screen (log2FoldChange/padj),
    # override with the actual validate/non-validate call.
    df['label'] = 1
    has_screen = df['peptide'].isin(EPITOPE_VALIDATION_DIRECTION)
    df.loc[has_screen, 'label'] = compute_validates(df.loc[has_screen]).astype(int)
    df['has_binding_data'] = has_screen  # only YLQ/GLC have an actual functional call
    df['mhc'] = df['mhc'].map(clean_mhc)
    df['va_ambiguous'] = False
    df['vb_ambiguous'] = False
    keep = ['source', 'peptide', 'mhc', 'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b',
            'label', 'va_ambiguous', 'vb_ambiguous', 'vdjdb_score', 'has_binding_data']
    return df[keep]


def load_immrep25(lookup):
    df = pd.read_csv(DT / "immrep2025_for_release.tsv", sep="\t")

    va, va_amb, vb, vb_amb, ja, jb = [], [], [], [], [], []
    for _, row in df.iterrows():
        g, amb = adaptive_to_imgt(row['tcra_v'], lookup)
        va.append(g); va_amb.append(amb)
        g, amb = adaptive_to_imgt(row['tcra_j'], lookup)
        ja.append(g)
        g, amb = adaptive_to_imgt(row['tcrb_v'], lookup)
        vb.append(g); vb_amb.append(amb)
        g, amb = adaptive_to_imgt(row['tcrb_j'], lookup)
        jb.append(g)

    out = pd.DataFrame({
        'source': 'immrep25',
        'peptide': df['peptide'],
        'mhc': df['hla'].map(clean_mhc),
        'va': va, 'ja': ja, 'cdr3a': df['tcra_cdr3'],
        'vb': vb, 'jb': jb, 'cdr3b': df['tcrb_cdr3'],
        'label': df['label'],
        'va_ambiguous': va_amb, 'vb_ambiguous': vb_amb,
    })
    return out


def build_and_write(frames, out_path: Path):
    """Concat per-source frames (as returned by the load_* functions), clean up
    gene names, resolve/drop ungenerated alleles, dedupe TCR:pMHC complexes,
    and write the final TCRdock-ready TSV to out_path."""
    df = pd.concat(frames, ignore_index=True, sort=False)
    df['organism'] = 'human'
    df['mhc_class'] = 1

    for col in ['peptide', 'mhc', 'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b']:
        df[col] = df[col].astype(str).str.strip()

    # not every source has a real functional binding readout (see load_tcrvdb)
    if 'has_binding_data' not in df.columns:
        df['has_binding_data'] = True
    df['has_binding_data'] = df['has_binding_data'].fillna(True)

    # only TCRvdb rows carry a vdjdb_score
    if 'vdjdb_score' not in df.columns:
        df['vdjdb_score'] = pd.NA

    # TCRvdb's *_IMGT columns write TRAV/DV genes with an underscore
    # (e.g. "TRAV29_DV5"); IMGT/TCRdock use a slash ("TRAV29/DV5")
    for col in ['va', 'vb']:
        df[col] = df[col].str.replace(r'_(DV\d+)', r'/\1', regex=True)

    before = len(df)
    df = df[(df[REQUIRED] != '').all(axis=1) & df[REQUIRED].notna().all(axis=1)]
    print(f"dropped {before - len(df)} rows with missing required fields")

    # Unlike TCR genes, a missing MHC allele has no fallback -- if the whole
    # family isn't in TCRdock's MHC database (e.g. no A*08 at all), nothing
    # can be modeled for it, so drop up front rather than fail at run time.
    has_mhc_coverage = load_valid_mhc_alleles()
    before = len(df)
    bad_mhc = sorted(a for a in df['mhc'].unique() if not has_mhc_coverage(a))
    if bad_mhc:
        print(f"dropping {(df['mhc'].isin(bad_mhc)).sum()} rows with no MHC "
              f"structure available for allele(s): {bad_mhc}")
        df = df[~df['mhc'].isin(bad_mhc)]

    # TCRdock only has modeled germline structures for specific alleles; if the
    # exact allele called in the source data isn't one of them, fall back to
    # *01 (usually a handful of framework residues differ at most). If the
    # gene family itself isn't modeled at all, drop the row.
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

    unresolved = df[['va', 'ja', 'vb', 'jb']].isna().any(axis=1)
    if unresolved.any():
        print(f"dropping {unresolved.sum()} rows with no modeled gene family: "
              f"{sorted(unresolved_genes)}")
    df = df[~unresolved].copy()

    # dedupe identical TCR:pMHC complexes across datasets -- one structural
    # target is enough regardless of how many datasets contain it
    group_cols = ['va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b', 'mhc', 'peptide']
    before = len(df)

    def agg_labels(s):
        u = sorted(set(int(x) for x in s if pd.notna(x)))
        return u[0] if len(u) == 1 else -1  # -1 marks conflicting labels across sources

    combined = df.groupby(group_cols, as_index=False).agg(
        label=('label', agg_labels),
        sources=('source', lambda s: ','.join(sorted(set(s)))),
        n_sources=('source', lambda s: len(set(s))),
        va_ambiguous=('va_ambiguous', 'any'),
        vb_ambiguous=('vb_ambiguous', 'any'),
        va_allele_fallback=('va_allele_fallback', 'any'),
        ja_allele_fallback=('ja_allele_fallback', 'any'),
        vb_allele_fallback=('vb_allele_fallback', 'any'),
        jb_allele_fallback=('jb_allele_fallback', 'any'),
        has_binding_data=('has_binding_data', 'any'),
        vdjdb_score=('vdjdb_score', 'max'),
    )
    print(f"deduplicated {before} -> {len(combined)} unique TCR:pMHC complexes")

    combined['organism'] = 'human'
    combined['mhc_class'] = 1
    combined = combined.sort_values(['sources', 'peptide']).reset_index(drop=True)
    combined.insert(0, 'complex_name', [f"complex_{i}" for i in range(len(combined))])

    ordered = ['complex_name', 'organism', 'mhc_class', 'mhc', 'peptide',
               'va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b',
               'label', 'sources', 'n_sources', 'has_binding_data',
               'va_ambiguous', 'vb_ambiguous',
               'va_allele_fallback', 'ja_allele_fallback', 'vb_allele_fallback',
               'jb_allele_fallback', 'vdjdb_score']
    combined = combined[ordered]

    combined.to_csv(out_path, sep="\t", index=False)
    print(f"wrote {len(combined)} rows to {out_path}")
    print(combined['sources'].value_counts())
    print(combined['label'].value_counts())
    return combined


def main():
    lookup = load_adaptive_lookup()

    df23 = load_immrep23()
    dfvdb = load_tcrvdb()
    df25 = load_immrep25(lookup)

    build_and_write([df23, dfvdb, df25], DT / "combined_immrep23_immrep25_tcrvdb.tsv")


if __name__ == "__main__":
    main()
