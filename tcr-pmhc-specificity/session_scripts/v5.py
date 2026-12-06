import pandas as pd, numpy as np, h5py
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
tcr=["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j"]
H="/home/yzy21/rfs/rfs-teichlab-nfs-iCNyzSAaucw/lmd76/code_hpc/data/tcellatlas.h5ad"
f=h5py.File(H,"r"); obs=f["obs"]
def gc(n):
    g=obs[n]; c=np.array([x.decode() if isinstance(x,bytes) else str(x) for x in g["categories"][:]])
    k=g["codes"][:]; return np.where(k<0,"nan",c[np.clip(k,0,None)])
cols={n:gc(n) for n in tcr+["motif","pathogen","sample_id"]}
df=pd.DataFrame(cols)
ok=np.ones(len(df),bool)
for c in tcr: ok&=df[c]!="nan"
p=df[ok].copy()
p["cid"]=p[tcr].agg("|".join,axis=1)
print("=== MOTIF CONSISTENCY, WHOLE ATLAS (not just COVID) ===")
pm=p[p.motif!="nan"]
nu=pm.groupby("cid").motif.nunique()
print("paired clonotypes with >=1 motif:",len(nu)," max distinct motifs:",nu.max()," with >1:",(nu>1).sum())
hasA=p.groupby("cid").motif.apply(lambda s:(s!="nan").any())
hasN=p.groupby("cid").motif.apply(lambda s:(s=="nan").any())
print("clonotypes MIXED assigned/nan (atlas-wide):",(hasA&hasN).sum())
print("\n=== COVID samples ===")
cov=p[p.pathogen=="SARS-CoV-2"]
print("COVID paired cells:",len(cov)," unique sample_id:",cov.sample_id.nunique()," unique donors n/a here")
