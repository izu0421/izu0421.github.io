import pandas as pd, numpy as np, h5py
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
tcr=["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j"]
cov=pd.read_parquet(SP+"v2_covid.parquet")
cov["cid"]=cov[tcr].agg("|".join,axis=1)
cov["k2"]=cov.vj_aa+"|"+cov.vdj_aa
g=cov.groupby("cid")
n=g.size(); nd=g.donor_id.nunique()
cd8ids=set(cov.loc[cov.annotation_level_1=="T CD8","cid"]); iscd8=n.index.isin(list(cd8ids))
# STRICT CD8: count only CD8 cells
n8=cov[cov.annotation_level_1=="T CD8"].groupby("cid").size()
print("=== CD8 ladder, TWO DEFINITIONS ===")
for t in [2,3,5,10,20,50]:
    print(f"  >={t}: cd8-CELL count = {(n8>=t).sum():7d}   |  (>=1 CD8 cell) & TOTAL cells = {((n>=t)&iscd8).sum():7d}")
print("\n682 under strict CD8-cell counting (>=5 CD8 cells & >=2 donors):",
      ((n8>=5)&(nd.reindex(n8.index)>=2)).sum())
# motif cluster sizes among covid clonotypes
cm=cov[cov.motif!="nan"].groupby("cid").motif.first()
cs=cm.value_counts(); big=set(cs[cs>=2].index)
mot=cm.reindex(n.index)   # NaN where no motif
val=pd.read_csv("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv")
vk=set(val.cdr3_alpha_aa.astype(str)+"|"+val.cdr3_beta_aa.astype(str))
k2=g.k2.first().reindex(n.index); inval=k2.isin(vk)
base=(n==1)&iscd8&(~inval.values)
strict = base & mot.notna().values & (~mot.isin(big).values)      # HAS a motif, cluster size 1
loose  = base & (~mot.isin(big).values)                            # not in a >=2 cluster (nan passes)
print("\n=== CONTROL POOL ===")
print("STRICT (has motif, singleton cluster):", strict.sum())
print("LOOSE  (not in >=2 cluster; no-motif clonotypes pass):", loose.sum())
print("  of the loose pool, how many have NO motif at all:", (base & mot.isna().values).sum())
# union
A=set(n.index[inval.values])
B=set(n.index[(n>=5)&(nd>=5-5+2)&iscd8]) if False else set(n.index[(n>=5)&(nd>=2)&iscd8])
print("\n=== UNION ===")
print("A=",len(A)," B3=",len(B))
agg=pd.read_parquet(SP+"atlas_clono_agg.parquet")
val_motifs=set(agg.loc[agg.k2.isin(vk)&(agg.motif!="nan"),"motif"])
C=set(n.index[mot.isin(val_motifs).values & iscd8 & (~inval.values)])
print("C1=",len(C))
print("A&B3=",len(A&B)," B3&C1=",len(B&C)," A&C1=",len(A&C))
print("union A|B3|C1 =",len(A|B|C)," + 500 controls =",len(A|B|C)+500)
# samples
f=h5py.File("/home/yzy21/rfs/rfs-teichlab-nfs-iCNyzSAaucw/lmd76/code_hpc/data/tcellatlas.h5ad","r")
sg=f["obs"]["sample_id"]; cats=np.array([c.decode() for c in sg["categories"][:]]); codes=sg["codes"][:]
sid=np.where(codes<0,"nan",cats[np.clip(codes,0,None)])
pa=pd.read_parquet(SP+"v2_paired.parquet")
mask=np.zeros(len(sid),bool)
print("\nCOVID paired samples:", pd.Series(sid).iloc[cov.index].nunique() if False else "see below")
print("total obs sample_id categories:", len(cats))
# precedent pairs in atlas
q=pd.read_csv("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/dt/SARS_CoV_2_enriched_interim_analysis2_w_pae.tsv",sep="\t",usecols=["cdr3a","cdr3b"])
qk=set(q.cdr3a.astype(str)+"|"+q.cdr3b.astype(str))
print("\nprecedent unique pairs:",len(qk)," present in atlas clonotypes:",len(qk & set(agg.k2)))
