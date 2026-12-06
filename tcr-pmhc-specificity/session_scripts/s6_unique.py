import numpy as np, pandas as pd
pd.set_option('display.width',220)
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
V="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
v=pd.read_csv(V); v["k2"]=v.cdr3_alpha_aa.astype(str)+"|"+v.cdr3_beta_aa.astype(str)
cl=pd.read_parquet(SP+"atlas_clonotypes.parquet"); cl["pathogen"]=cl["pathogen"].astype(str)
cl["k2"]=cl.vj_aa.astype(str)+"|"+cl.vdj_aa.astype(str)
m=cl.merge(v,on="k2")
# unique pairs, and which of them appear in >=1 COVID-pathogen clonotype row
cov_k2=set(cl.loc[cl.pathogen=="SARS-CoV-2","k2"])
u=m.drop_duplicates("k2").copy()
u["in_covid_donor"]=u.k2.isin(cov_k2)
print("unique matched pairs:",len(u)," of which present in a COVID-pathogen atlas clonotype:",u.in_covid_donor.sum())
print("\nUNIQUE-PAIR level by epitope (all 108):")
print(u.groupby("epitope_aa").agg(n=("k2","size"),pos=("pos","sum"),neg=("neg","sum"),amb=("ambiguous","sum")))
print("\nUNIQUE-PAIR level, restricted to pairs seen in COVID atlas cells:")
print(u[u.in_covid_donor].groupby("epitope_aa").agg(n=("k2","size"),pos=("pos","sum"),neg=("neg","sum"),amb=("ambiguous","sum")))
print("\nSARS-CoV-2 EPITOPES ONLY (YLQ+TTD) among the 108:")
sc=u[u.epitope_aa.isin(["YLQPRTFLL","TTDPSFLGRY"])]
print(len(sc),"pairs; pos",sc.pos.sum(),"neg",sc.neg.sum(),"amb",sc.ambiguous.sum())
print("  of these, in COVID atlas cells:", sc.in_covid_donor.sum())
# beta-only: unique beta seqs
vb=set(v.cdr3_beta_aa.astype(str))
cb=cl.vdj_aa.astype(str)
print("\n--- beta-only ---")
print("atlas clonotype ROWS with beta in validation file:", cb.isin(vb).sum())
print("UNIQUE atlas beta seqs that are in validation file:", cl.loc[cb.isin(vb),"vdj_aa"].astype(str).nunique())
print("UNIQUE validation beta seqs found in atlas:", len(vb & set(cb)))
print("COVID clonotype rows with matching beta:", ((cl.pathogen=="SARS-CoV-2")&cb.isin(vb)).sum())
u.to_parquet(SP+"matched_108_unique.parquet",index=False)
