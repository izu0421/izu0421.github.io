#!/usr/bin/env python3
"""
Collate every dt_out/tcrvdb_immrep/complex_*/pred_complex_*_final.tsv (one per
TCRdock modeling job) into a single results TSV.

usage: python collate_tcrvdb_immrep_results.py
output: dt_out/tcrvdb_immrep/collated_results.tsv
"""
from pathlib import Path

import pandas as pd

OUT_ROOT = Path("dt_out/tcrvdb_immrep")
OUT_PATH = OUT_ROOT / "collated_results.tsv"


def main():
    files = sorted(OUT_ROOT.glob("complex_*/pred_complex_*_final.tsv"))
    print(f"found {len(files)} result files")

    frames = [pd.read_csv(f, sep="\t") for f in files]
    df = pd.concat(frames, ignore_index=True, sort=False)

    df.to_csv(OUT_PATH, sep="\t", index=False)
    print(f"wrote {len(df)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
