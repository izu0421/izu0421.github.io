#!/usr/bin/env python3
"""
The IMMREP25 non-binders (9000) were downsampled to 1000 for the balanced
tcrvdb_immrep batch (subsample_immrep25_nonbinders.py / combined_immrep25_
tcrvdb_binding_balanced.tsv), which has already been folded. This builds the
complement: the remaining 8000 immrep25 non-binders that were left out, so
they can be folded too.

usage: python combine_immrep25_remaining_negatives.py
output: dt/combined_immrep25_remaining_negatives.tsv
"""
import pandas as pd

from combine_immrep_tcrvdb import DT, build_and_write, load_adaptive_lookup, load_immrep25

ALREADY_FOLDED_PATH = DT / "combined_immrep25_tcrvdb_binding_balanced.tsv"
KEY_COLS = ['va', 'ja', 'cdr3a', 'vb', 'jb', 'cdr3b', 'mhc', 'peptide']


def main():
    lookup = load_adaptive_lookup()
    full25 = load_immrep25(lookup)

    already = pd.read_csv(ALREADY_FOLDED_PATH, sep="\t")
    already_negatives = already[(already['sources'] == 'immrep25') & (already['label'] == 0)]

    # match build_and_write's own normalization so the key columns line up
    for c in KEY_COLS:
        full25[c] = full25[c].astype(str).str.strip()
    full25['va'] = full25['va'].str.replace(r'_(DV\d+)', r'/\1', regex=True)
    full25['vb'] = full25['vb'].str.replace(r'_(DV\d+)', r'/\1', regex=True)

    negatives = full25[full25['label'] == 0]
    merged = negatives.merge(already_negatives[KEY_COLS].drop_duplicates(), on=KEY_COLS, how='left', indicator=True)
    remaining = merged[merged['_merge'] == 'left_only'].drop(columns='_merge')
    print(f"remaining immrep25 non-binders to fold: {len(remaining)} / {len(negatives)}")

    build_and_write([remaining], DT / "combined_immrep25_remaining_negatives.tsv")


if __name__ == "__main__":
    main()
