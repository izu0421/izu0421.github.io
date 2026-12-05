#!/usr/bin/env python3
"""
IMMREP25 non-binders (9000) heavily outnumber its binders (1000, 9:1). Down-
sample the IMMREP25 non-binders to 1000 -- stratified evenly across its 20
peptide:HLA groups (450 each -> 50 each) so the peptide/HLA balance of the
original set is preserved -- while leaving TCRvdb rows and IMMREP25 binders
untouched.

usage: python subsample_immrep25_nonbinders.py
input:  dt/combined_immrep25_tcrvdb_binding.tsv
output: dt/combined_immrep25_tcrvdb_binding_balanced.tsv
"""
from pathlib import Path

import pandas as pd

from combine_immrep_tcrvdb import DT

IN_PATH = DT / "combined_immrep25_tcrvdb_binding.tsv"
OUT_PATH = DT / "combined_immrep25_tcrvdb_binding_balanced.tsv"
N_PER_PEPTIDE = 50  # 20 peptides x 50 = 1000, matching the 1000 immrep25 binders
RANDOM_STATE = 0


def main():
    df = pd.read_csv(IN_PATH, sep="\t")

    immrep25_nonbinders = df[(df['sources'] == 'immrep25') & (df['label'] == 0)]
    other = df[~((df['sources'] == 'immrep25') & (df['label'] == 0))]

    sampled = (
        immrep25_nonbinders
        .groupby(['peptide', 'mhc'], group_keys=False)
        .apply(lambda g: g.sample(n=min(N_PER_PEPTIDE, len(g)), random_state=RANDOM_STATE))
    )
    print(f"immrep25 non-binders: {len(immrep25_nonbinders)} -> {len(sampled)}")
    print(sampled.groupby(['peptide', 'mhc']).size())

    out = pd.concat([other, sampled], ignore_index=True)
    out = out.sort_values(['sources', 'peptide']).reset_index(drop=True)
    out.to_csv(OUT_PATH, sep="\t", index=False)

    print(f"\nwrote {len(out)} rows to {OUT_PATH}")
    print(out.groupby(['sources', 'label']).size())


if __name__ == "__main__":
    main()
