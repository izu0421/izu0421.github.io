import numpy as np, pandas as pd
pd.set_option('display.width',220)
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
V="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
v=pd.read_csv(V)
print("validation rows", len(v))
print("\nlabel balance overall:"); print(v[["pos","neg","ambiguous"]].sum())
print("\nby epitope:")
print(v.groupby("epitope_aa")[["pos","neg","ambiguous"]].sum().assign(n=v.groupby("epitope_aa").size(),
      pos_rate=lambda d: d.pos/d.n))
print("\nvdjdb_score:", v.vdjdb_score.value_counts().to_dict())

cl=pd.read_parquet(SP+"atlas_clonotypes.parquet")
print("\natlas clonotype table:", cl.shape, list(cl.columns))
cl["pathogen"]=cl["pathogen"].astype(str)
v["k2"]=v.cdr3_alpha_aa.astype(str)+"|"+v.cdr3_beta_aa.astype(str)
cl["k2"]=cl.vj_aa.astype(str)+"|"+cl.vdj_aa.astype(str)
m=cl.merge(v, on="k2", how="inner")
print("\n=== EXACT (cdr3a,cdr3b) matches ===")
print("atlas clonotype rows matched:", len(m), " unique k2:", m.k2.nunique())
print("within SARS-CoV-2 pathogen:", (m.pathogen=="SARS-CoV-2").sum())
print("\nmatched pos/neg/amb:"); print(m[["pos","neg","ambiguous"]].sum())
print("\nmatched by epitope:")
print(m.groupby("epitope_aa").agg(n=("k2","size"), pos=("pos","sum"), neg=("neg","sum"), amb=("ambiguous","sum")))
print("\nmatched, COVID subset only, by epitope:")
mc=m[m.pathogen=="SARS-CoV-2"]
print(mc.groupby("epitope_aa").agg(n=("k2","size"), pos=("pos","sum"), neg=("neg","sum"), amb=("ambiguous","sum")))
print("\nmatched rows by atlas pathogen:"); print(m.pathogen.value_counts())

# unique (cdr3a,cdr3b) pairs with label, after dedupe
u=m.drop_duplicates("k2")
print("\nunique matched pairs:", len(u), "pos",u.pos.sum(),"neg",u.neg.sum(),"amb",u.ambiguous.sum())
# V/J agreement between atlas and vdjdb for matched pairs
import re
def norm(x):
    x=str(x); x=x.split("*")[0]; x=x.replace("/","_"); return x
u2=u.copy()
for a,b in [("vj_v","TRAV_vdjdb"),("vj_j","TRAJ_vdjdb"),("vdj_v","TRBV_vdjdb"),("vdj_j","TRBJ_vdjdb")]:
    u2[a+"_match"]=u2[a].map(norm)==u2[b].map(norm)
print("\nV/J gene agreement atlas vs vdjdb among matched pairs:")
print(u2[[c for c in u2.columns if c.endswith("_match")]].mean())
print("all four agree:", u2[[c for c in u2.columns if c.endswith("_match")]].all(axis=1).sum(), "/", len(u2))

# beta-only
vb=set(v.cdr3_beta_aa.astype(str))
print("\nbeta-only matches (atlas clonotypes):", cl.vdj_aa.astype(str).isin(vb).sum())
print("beta-only matches within COVID:", ((cl.pathogen=="SARS-CoV-2") & cl.vdj_aa.astype(str).isin(vb)).sum())
va=set(v.cdr3_alpha_aa.astype(str))
print("alpha-only matches (atlas clonotypes):", cl.vj_aa.astype(str).isin(va).sum())
u.to_parquet(SP+"matched_108.parquet", index=False)
