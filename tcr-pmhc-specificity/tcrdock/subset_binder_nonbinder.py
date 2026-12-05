#!/usr/bin/env python3
"""
Split a combined TCRdock-ready TSV (as produced by combine_immrep_tcrvdb.py or
combine_immrep25_tcrvdb_binding.py) into binder / non-binder / conflicting-label
TSVs, based on the `label` column
(1 = binder, 0 = non-binder, -1 = conflicting calls across source datasets).

usage: python subset_binder_nonbinder.py [input.tsv]
input:  dt/combined_immrep23_immrep25_tcrvdb.tsv (default) or any similarly-
        shaped TSV passed as the first argument
output: <input_stem>_binders.tsv / _nonbinders.tsv / _conflicting.tsv, next to
        the input file
"""
import sys
from pathlib import Path

import pandas as pd

from combine_immrep_tcrvdb import DT

DEFAULT_IN_PATH = DT / "combined_immrep23_immrep25_tcrvdb.tsv"


def main():
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IN_PATH
    df = pd.read_csv(in_path, sep="\t")

    binders = df[df['label'] == 1]
    nonbinders = df[df['label'] == 0]
    conflicting = df[df['label'] == -1]

    stem = in_path.with_suffix('')
    binders.to_csv(f"{stem}_binders.tsv", sep="\t", index=False)
    nonbinders.to_csv(f"{stem}_nonbinders.tsv", sep="\t", index=False)
    conflicting.to_csv(f"{stem}_conflicting.tsv", sep="\t", index=False)

    print(f"{len(df)} total complexes")
    print(f"  binders:      {len(binders)}")
    print(f"  non-binders:  {len(nonbinders)}")
    print(f"  conflicting:  {len(conflicting)}  (dropped from binder/non-binder split)")
    print()
    print("binders by source:")
    print(binders['sources'].value_counts())
    print()
    print("non-binders by source:")
    print(nonbinders['sources'].value_counts())


if __name__ == "__main__":
    main()
