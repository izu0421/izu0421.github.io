#!/usr/bin/env python3
"""How many of the 11 A*02:01 TCRs from 2_3 are present in the T-cell atlas?

Both sources use full-length CDR3s (C...F/W), so no flank handling is needed.
Matched at four strictnesses because allele calls differ between the sources.
"""
import pandas as pd

SC = ("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/"
      "-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/"
      "0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")

df = pd.read_csv("dt_out/sars_cov2_analysis/"
                 "SARS_CoV_2_enriched_interim_analysis2_w_pae_w_prediction.csv")
q = df[df.dataset == "query_COVID"]
a2 = (q[q.mhc == "A*02:01"][["va", "ja", "cdr3a", "vb", "jb", "cdr3b"]]
      .drop_duplicates().reset_index(drop=True))
assert len(a2) == 11
print(f"{len(a2)} unique TCRs tested against A*02:01 in 2_3")

atlas = (pd.read_parquet(f"{SC}/atlas_tcr_aggregated.parquet")
         .rename(columns={"vj_aa": "cdr3a", "vj_v": "va", "vj_j": "ja",
                          "vdj_aa": "cdr3b", "vdj_v": "vb", "vdj_j": "jb"}))
print(f"atlas: {len(atlas):,} distinct paired TCRs "
      f"({atlas.in_covid.sum():,} seen in a SARS-CoV-2 sample)\n")

g = lambda s: s.str.replace(r"\*\d+$", "", regex=True)
for t in (a2, atlas):
    for c in ("va", "ja", "vb", "jb"):
        t[c + "_g"] = g(t[c])

def match(name, cols):
    kl = a2[cols].astype(str).agg("|".join, axis=1)
    kr = set(atlas[cols].astype(str).agg("|".join, axis=1))
    hit = kl.isin(kr)
    print(f"  {name:34s}: {hit.sum():2d} / 11")
    return hit

print("=== matches against the full atlas ===")
h_exact = match("exact (V+J allele + both CDR3s)", ["va","ja","cdr3a","vb","jb","cdr3b"])
h_gene  = match("gene-level (allele stripped)",    ["va_g","ja_g","cdr3a","vb_g","jb_g","cdr3b"])
h_pair  = match("CDR3a + CDR3b only",              ["cdr3a","cdr3b"])
h_a     = match("CDR3a only (beta ignored)",       ["cdr3a"])
h_b     = match("CDR3b only (alpha ignored)",      ["cdr3b"])

a2["in_atlas"] = h_pair.values
print("\n=== the 11 TCRs ===")
print(a2[["va","cdr3a","vb","cdr3b","in_atlas"]].to_string(index=False))

hits = atlas.merge(a2.loc[h_pair.values, ["cdr3a","cdr3b"]], on=["cdr3a","cdr3b"])
if len(hits):
    print(f"\n=== atlas entries for the matched TCRs ({len(hits)} atlas clonotypes) ===")
    print(hits[["cdr3a","va","cdr3b","vb","n_cells","n_donors","in_covid"]]
          .sort_values("n_cells", ascending=False).to_string(index=False))
