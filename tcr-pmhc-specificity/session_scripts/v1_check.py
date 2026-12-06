import pandas as pd, numpy as np
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
V="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
v=pd.read_csv(V)
print("=== CSV ===")
print("rows",len(v),"cols",len(v.columns))
print("unique (a,b) pairs:", v.drop_duplicates(["cdr3_alpha_aa","cdr3_beta_aa"]).shape[0])
print("labels sum pos/neg/amb:", v.pos.sum(), v.neg.sum(), v.ambiguous.sum())
print("label dtype", v.pos.dtype, "unique", sorted(v.pos.unique()))
print("rows with exactly one label set:", (v[['pos','neg','ambiguous']].sum(axis=1)==1).sum())
print("epitope counts:", v.epitope_aa.value_counts().to_dict())
print("hla_long:", v.hla_long.value_counts().to_dict())
print("data_origin:", v.data_origin.value_counts().to_dict())
# how many unique pairs tested vs >1 epitope
g=v.groupby(["cdr3_alpha_aa","cdr3_beta_aa"]).epitope_aa.nunique()
print("unique pairs vs >1 epitope:", (g>1).sum(), " vs exactly 1:", (g==1).sum())
print("vdjdb_score counts:", v.vdjdb_score.value_counts(dropna=False).to_dict())
print("neg rows with score>0:", ((v.neg==1)&(v.vdjdb_score>0)).sum(), " pos rows score>0:", ((v.pos==1)&(v.vdjdb_score>0)).sum())
print("score==3 rows:", (v.vdjdb_score==3).sum(), " of which neg:", ((v.vdjdb_score==3)&(v.neg==1)).sum())

print("\n=== PARQUET ===")
cl=pd.read_parquet(SP+"atlas_clonotypes.parquet")
print("shape",cl.shape,"cols",list(cl.columns))
for c in cl.columns:
    print("  ",c, cl[c].dtype, "nan-string count:", (cl[c].astype(str)=="nan").sum())
print("dup rows on 6 TCR cols:", cl.duplicated(subset=["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j"]).sum())
print("pathogen value_counts:"); print(cl.pathogen.astype(str).value_counts().head(20))
print("unique k2 pairs in atlas:", cl.drop_duplicates(["vj_aa","vdj_aa"]).shape[0])

print("\n=== OVERLAP ===")
v["k2"]=v.cdr3_alpha_aa.astype(str)+"|"+v.cdr3_beta_aa.astype(str)
cl["k2"]=cl.vj_aa.astype(str)+"|"+cl.vdj_aa.astype(str)
vk=set(v.k2); ck=set(cl.k2)
print("unique pairs in BOTH:", len(vk & ck))
m=cl[cl.k2.isin(vk)]
print("atlas clonotype ROWS matching (V/J-resolved):", len(m))
print("  of which pathogen==SARS-CoV-2:", (m.pathogen.astype(str)=="SARS-CoV-2").sum())
print("  unique pairs among SARS-CoV-2 rows:", m.loc[m.pathogen.astype(str)=="SARS-CoV-2","k2"].nunique())
print("atlas pathogen breakdown of the matching clonotype rows:")
print(m.pathogen.astype(str).value_counts())
# labels at unique-pair level, aggregating over epitopes properly
sub=v[v.k2.isin(ck)]
print("\nvalidation ROWS matched:", len(sub), "unique pairs:", sub.k2.nunique())
up=sub.drop_duplicates("k2")
print("unique-pair labels (first row per pair): pos",up.pos.sum(),"neg",up.neg.sum(),"amb",up.ambiguous.sum())
agg=sub.groupby("k2")[["pos","neg","ambiguous"]].max()
print("unique-pair labels (max over rows):      pos",agg.pos.sum(),"neg",agg.neg.sum(),"amb",agg.ambiguous.sum())
print("matched unique pairs by epitope:", up.epitope_aa.value_counts().to_dict())
print("matched ROWS by epitope:", sub.epitope_aa.value_counts().to_dict())
sars=up[up.epitope_aa.isin(["YLQPRTFLL","TTDPSFLGRY"])]
print("SARS epitope-only matched pairs:",len(sars),"pos",sars.pos.sum(),"neg",sars.neg.sum(),"amb",sars.ambiguous.sum())
# beta only
vb=set(v.cdr3_beta_aa.astype(str))
cb=cl.vdj_aa.astype(str)
print("\nbeta-only: unique validation betas found in atlas:", len(vb & set(cb)))
print("beta-only: atlas clonotype ROWS:", cb.isin(vb).sum())
# alpha-only sanity: make sure we are not swapping chains
va=set(v.cdr3_alpha_aa.astype(str))
print("CHAIN SANITY: validation alpha vs atlas vj_aa(alpha) overlap:", len(va & set(cl.vj_aa.astype(str))))
print("CHAIN SANITY: validation alpha vs atlas vdj_aa(beta)  overlap:", len(va & set(cb)))
print("CHAIN SANITY: validation beta  vs atlas vj_aa(alpha) overlap:", len(vb & set(cl.vj_aa.astype(str))))
