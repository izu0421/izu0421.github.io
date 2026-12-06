#!/usr/bin/env python3
"""Are the 117 TCRdist matches COVID-RESTRICTED (found only in COVID-19 donors),
or merely COVID-enriched (seen in at least one)?"""
import numpy as np, pandas as pd

SC = ("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/"
      "-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/"
      "0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
KEY = ["vj_v", "vj_j", "vj_aa", "vdj_v", "vdj_j", "vdj_aa"]

cells = pd.read_parquet(f"{SC}/atlas_cells.parquet")
m = pd.read_csv("dt_out/atlas_sarscov2/atlas_tcrdist_matches_lt35_folded_scored.tsv", sep="\t")
m = m.rename(columns={"v_a_gene": "vj_v", "j_a_gene": "vj_j", "cdr3_a_aa": "vj_aa",
                      "v_b_gene": "vdj_v", "j_b_gene": "vdj_j", "cdr3_b_aa": "vdj_aa"})

# the cells belonging to the 117
h = cells.merge(m[KEY + ["nearest_epitope"]], on=KEY, how="inner")
print(f"{h[KEY].drop_duplicates().shape[0]} of 117 clonotypes found in the cell table; "
      f"{len(h)} cells total\n")

h["is_covid"] = h.disease == "COVID-19"

per = (h.groupby(KEY + ["nearest_epitope"], observed=True)
        .agg(n_cells=("is_covid", "size"),
             covid_cells=("is_covid", "sum"),
             n_donors=("donor_id", "nunique"),
             diseases=("disease", lambda s: tuple(sorted(set(s.astype(str))))))
        .reset_index())
per["noncovid_cells"] = per.n_cells - per.covid_cells
per["restricted"] = per.noncovid_cells == 0
per["covid_only_disease"] = per.diseases.apply(lambda t: t == ("COVID-19",))

print("=== strict definition: EVERY cell of the clonotype is from a COVID-19 donor ===")
for ep in ["ALL", "TTDPSFLGRY", "YLQPRTFLL"]:
    d = per if ep == "ALL" else per[per.nearest_epitope == ep]
    n = len(d)
    print(f"  {ep:12s} n={n:3d}  COVID-restricted={d.restricted.sum():3d} "
          f"({d.restricted.mean()*100:5.1f}%)  "
          f"not restricted={(~d.restricted).sum():3d}  "
          f"never in a COVID donor={(d.covid_cells == 0).sum():3d}")

print("\n=== where the 117's cells actually come from ===")
print(h.disease.value_counts().loc[lambda s: s > 0].to_string())
print("\n=== by epitope ===")
print(pd.crosstab(h.nearest_epitope, h.disease).loc[:, lambda d: d.sum() > 0].to_string())

print("\n=== donors, not cells ===")
print(h.groupby("nearest_epitope").donor_id.nunique().to_string())
print("distinct donors overall:", h.donor_id.nunique())
nd = h.groupby("disease", observed=True).donor_id.nunique()
print("\ndonors per disease:")
print(nd[nd > 0].sort_values(ascending=False).to_string())

print("\n=== clonotypes appearing in a HEALTHY donor ===")
healthy = (h[h.disease == "Healthy"].groupby(KEY, observed=True).size())
print(f"{len(healthy)} of 117 are seen in at least one healthy donor")
print("\n=== clonotypes seen in NO covid donor at all ===")
print(per[per.covid_cells == 0].groupby("nearest_epitope").size().to_string())
