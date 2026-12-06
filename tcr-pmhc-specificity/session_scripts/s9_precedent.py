import pandas as pd, numpy as np
pd.set_option('display.width', 240)
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
D = "/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/dt/"
q = pd.read_csv(D + "SARS_CoV_2_enriched_interim_analysis2_w_pae.tsv", sep="\t",
                usecols=["mhc", "peptide", "va", "ja", "cdr3a", "vb", "jb", "cdr3b"])
print("=== PRECEDENT: SARS_CoV_2_enriched (already folded) ===")
print("rows (structures):", len(q))
print("unique TCRs:", q[["va", "ja", "cdr3a", "vb", "jb", "cdr3b"]].drop_duplicates().shape[0])
print("unique peptides:", q.peptide.nunique())
print(q.groupby(["mhc", "peptide"]).size().sort_values(ascending=False).head(25))
r = pd.read_csv(D + "SARS_CoV_2_enriched_randomised_peptides_w_pae.tsv", sep="\t",
                usecols=["mhc", "peptide", "cdr3a", "cdr3b"])
print("\ncontrol arm rows:", len(r), "unique peptides:", r.peptide.nunique(),
      "unique TCRs:", r[["cdr3a", "cdr3b"]].drop_duplicates().shape[0])

# overlap of already-folded TCRs with the atlas
agg = pd.read_parquet(SP + "atlas_clono_agg.parquet")
q["k2"] = q.cdr3a.astype(str) + "|" + q.cdr3b.astype(str)
print("\nalready-folded TCR pairs also in atlas clonotypes:",
      agg.k2.isin(set(q.k2)).sum(), "/ atlas clonotypes;",
      "unique folded pairs found in atlas:", len(set(q.k2) & set(agg.k2)), "of", q.k2.nunique())

# per-epitope structure cost multiplier
print("\nmedian structures per TCR in precedent run: %.2f" % (len(q) / q[["va","ja","cdr3a","vb","jb","cdr3b"]].drop_duplicates().shape[0]))
