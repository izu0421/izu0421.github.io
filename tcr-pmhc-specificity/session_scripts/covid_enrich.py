#!/usr/bin/env python3
"""Per-clonotype COVID-19 exposure across the atlas; raw enrichment of the 117."""
import numpy as np, pandas as pd

SC = ("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/"
      "-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/"
      "0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
KEY = ["vj_v", "vj_j", "vj_aa", "vdj_v", "vdj_j", "vdj_aa"]

cells = pd.read_parquet(f"{SC}/atlas_cells.parquet")
cells["is_covid"] = (cells.disease == "COVID-19").to_numpy()
ndon = cells.donor_id.nunique()
print(f"atlas: {len(cells):,} cells, {ndon} donors, "
      f"{cells.is_covid.mean()*100:.1f}% COVID cells, "
      f"{cells.loc[cells.is_covid,'donor_id'].nunique()/ndon*100:.1f}% COVID donors", flush=True)

# clonotype id via factorize (much faster than a multi-column groupby with lambdas)
codes, uniq = pd.factorize(pd.MultiIndex.from_frame(cells[KEY]))
cells["cid"] = codes
print(f"clonotypes: {len(uniq):,}", flush=True)

base = cells.groupby("cid", observed=True).agg(
    n_cells=("is_covid", "size"),
    covid_cells=("is_covid", "sum"),
    n_donors=("donor_id", "nunique"))
cov = (cells[cells.is_covid].groupby("cid", observed=True)
       .donor_id.nunique().rename("covid_donors"))
per = base.join(cov).fillna({"covid_donors": 0})
per["covid_donors"] = per.covid_donors.astype(int)
per[KEY] = pd.DataFrame(uniq.tolist(), columns=KEY, index=range(len(uniq))).loc[per.index].values
per["frac_covid_cells"] = per.covid_cells / per.n_cells
per["any_covid"] = per.covid_donors > 0
per.to_parquet(f"{SC}/clonotype_covid_stats.parquet")
print(f"saved per-clonotype stats: {per.shape}\n", flush=True)

m = pd.read_csv("dt_out/atlas_sarscov2/atlas_tcrdist_matches_lt35_folded_scored.tsv", sep="\t")
m = m.rename(columns={"v_a_gene":"vj_v","j_a_gene":"vj_j","cdr3_a_aa":"vj_aa",
                      "v_b_gene":"vdj_v","j_b_gene":"vdj_j","cdr3_b_aa":"vdj_aa"})
hit = per.merge(m[KEY + ["nearest_epitope"]], on=KEY, how="inner")
print(f"matched {len(hit)} / {len(m)} back to atlas clonotypes\n")

def row(d, label):
    print(f"  {label:24s} n={len(d):7,d}  cells={d.n_cells.sum():9,d}  "
          f"seen in >=1 COVID donor={d.any_covid.mean()*100:5.1f}%  "
          f"COVID cell frac={d.covid_cells.sum()/d.n_cells.sum()*100:5.1f}%  "
          f"median COVID donors={d.covid_donors.median():.0f}")

print("=== raw COVID-19 exposure ===")
row(per, "whole atlas")
row(hit, "the 117 matches")
for ep in ["TTDPSFLGRY", "YLQPRTFLL"]:
    row(hit[hit.nearest_epitope == ep], f"  {ep}")
print()
print("=== fold-enrichment (no abundance matching) ===")
for name, d in [("the 117", hit)] + [(ep, hit[hit.nearest_epitope == ep])
                                     for ep in ["TTDPSFLGRY", "YLQPRTFLL"]]:
    print(f"  {name:12s} any-COVID {d.any_covid.mean()/per.any_covid.mean():.2f}x   "
          f"COVID-cell-frac "
          f"{(d.covid_cells.sum()/d.n_cells.sum())/(per.covid_cells.sum()/per.n_cells.sum()):.2f}x")
