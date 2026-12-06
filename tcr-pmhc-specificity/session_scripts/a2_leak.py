#!/usr/bin/env python3
"""Are the 31 TCRs that 2_3 scores against SARS-CoV-2 peptides already in the
model's TRAINING data (with a known, different specificity)?"""
import pandas as pd

df = pd.read_csv("dt_out/sars_cov2_analysis/"
                 "SARS_CoV_2_enriched_interim_analysis2_w_pae_w_prediction.csv")
q = df[df.dataset == "query_COVID"]
tcrs = (q[["va", "ja", "cdr3a", "vb", "jb", "cdr3b", "mhc"]]
        .drop_duplicates(subset=["va", "ja", "cdr3a", "vb", "jb", "cdr3b"])
        .reset_index(drop=True))

pool = pd.read_csv("dt/training_pool.tsv", sep="\t", low_memory=False)
print(f"training pool: {len(pool):,} rows, {pool.peptide.nunique()} peptides")

pk = pool[["cdr3a", "cdr3b"]].astype(str).agg("|".join, axis=1)
qk = tcrs[["cdr3a", "cdr3b"]].astype(str).agg("|".join, axis=1)
tcrs["in_training"] = qk.isin(set(pk))
print(f"\nof the {len(tcrs)} query TCRs, {tcrs.in_training.sum()} are in the training pool "
      "(CDR3a+CDR3b exact)\n")
print(tcrs.groupby("mhc")["in_training"].agg(["sum", "count"]).to_string())

pool["_k"] = pk
hit = pool[pool._k.isin(set(qk[tcrs.in_training]))]
if len(hit):
    print(f"\n=== what those TCRs are labelled as IN TRAINING ({len(hit)} rows) ===")
    print(hit.groupby(["peptide", "positive"]).size()
             .rename("rows").reset_index().to_string(index=False))

# and the TCRvdb screen panel
panel = pd.read_csv("ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv")
panel["_k"] = (panel.cdr3_alpha_aa.astype(str) + "|" + panel.cdr3_beta_aa.astype(str))
ph = panel[panel._k.isin(set(qk))]
print(f"\n=== the same TCRs in the TCRvdb screen panel ({len(ph)} rows) ===")
if len(ph):
    print(ph.groupby(["epitope_aa", "hla_short"])[["pos", "neg", "ambiguous"]]
            .sum().to_string())

print("\n=== per-TCR detail for the 11 A*02:01 TCRs ===")
a2 = tcrs[tcrs.mhc == "A*02:01"].copy()
for _, r in a2.iterrows():
    k = f"{r.cdr3a}|{r.cdr3b}"
    pe = sorted(pool.loc[pool._k == k, "peptide"].unique())
    pa = sorted(panel.loc[panel._k == k, "epitope_aa"].unique())
    print(f"  {r.cdr3a:15s} {r.cdr3b:16s} train={pe or '-'}  panel={pa or '-'}")
