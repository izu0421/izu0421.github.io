import pandas as pd, numpy as np
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
tcr=["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j"]
cov=pd.read_parquet(SP+"v2_covid.parquet"); cov["cid"]=cov[tcr].agg("|".join,axis=1); cov["k2"]=cov.vj_aa+"|"+cov.vdj_aa
g=cov.groupby("cid"); n=g.size(); nd=g.donor_id.nunique()
n8=cov[cov.annotation_level_1=="T CD8"].groupby("cid").size().reindex(n.index).fillna(0)
nd8=cov[cov.annotation_level_1=="T CD8"].groupby("cid").donor_id.nunique().reindex(n.index).fillna(0)
iscd8=(n8>0).values
cm=cov[cov.motif!="nan"].groupby("cid").motif.first(); cs=cm.value_counts(); big=set(cs[cs>=2].index)
mot=cm.reindex(n.index)
val=pd.read_csv("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv")
vk=set(val.cdr3_alpha_aa.astype(str)+"|"+val.cdr3_beta_aa.astype(str))
inval=g.k2.first().reindex(n.index).isin(vk)
agg=pd.read_parquet(SP+"atlas_clono_agg.parquet")
vm=set(agg.loc[agg.k2.isin(vk)&(agg.motif!="nan"),"motif"])
A=set(n.index[inval.values])
C=set(n.index[mot.isin(vm).values & iscd8 & (~inval.values)])
print("--- as-reported (total-cell) definition ---")
B=set(n.index[(n>=5)&(nd>=2)&iscd8]); print("B3=",len(B)," union+500 =",len(A|B|C)+500)
print("--- strict CD8-cell definition ---")
Bs=set(n.index[(n8>=5).values&(nd8>=2).values]); print("B3_strict=",len(Bs)," union+500 =",len(A|Bs|C)+500)
print("   (>=5 CD8 cells, >=2 donors-with-CD8-cells)")
Bs2=set(n.index[(n8>=5).values&(nd>=2).values]); print("B3 (>=5 CD8 cells, >=2 donors any):",len(Bs2)," union+500 =",len(A|Bs2|C)+500)
print("\n--- control pool, both readings ---")
base=(n==1).values&iscd8&(~inval.values)
print("STRICT has-motif & singleton cluster:",(base & mot.notna().values & (~mot.isin(big).values)).sum())
print("LOOSE  ~isin(big) (nan leaks in)    :",(base & (~mot.isin(big).values)).sum())
