#!/usr/bin/env python3
"""Collate the 117 atlas-match TCRdock predictions into one TSV."""
from pathlib import Path
import pandas as pd

ROOT = Path("dt_out/atlas_tcrdist_matches")
files = sorted(ROOT.glob("*/pred_*_final.tsv"))
print(f"found {len(files)} result files")

frames = []
for f in files:
    d = pd.read_csv(f, sep="\t")
    assert len(d) == 1, f"{f}: {len(d)} rows"
    frames.append(d)

df = pd.concat(frames, ignore_index=True, sort=False)
out = ROOT / "collated_results.tsv"
df.to_csv(out, sep="\t", index=False)
print(f"wrote {len(df)} rows x {df.shape[1]} cols -> {out}")
print("peptides:", df["peptide"].value_counts().to_dict())
