import pandas as pd, numpy as np, h5py
tcr=["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j"]
H="/home/yzy21/rfs/rfs-teichlab-nfs-iCNyzSAaucw/lmd76/code_hpc/data/tcellatlas.h5ad"
f=h5py.File(H,"r"); obs=f["obs"]
def codes(n):
    g=obs[n]; c=np.array([x.decode() if isinstance(x,bytes) else str(x) for x in g["categories"][:]])
    return g["codes"][:].astype(np.int64), c
# build integer clonotype id from the 6 code arrays (fast, no strings)
arrs=[];cats={}
for n in tcr:
    k,c=codes(n); arrs.append(k); cats[n]=c
    # "nan" may also be an explicit category
ok=np.ones(len(arrs[0]),bool)
for n,k in zip(tcr,arrs):
    nanidx=np.where(cats[n]=="nan")[0]
    bad=(k<0)
    if len(nanidx): bad |= np.isin(k,nanidx)
    ok &= ~bad
print("paired cells:",ok.sum())
key=np.stack([a[ok] for a in arrs],1)
_,cid=np.unique(key,axis=0,return_inverse=True)
print("clonotypes:",cid.max()+1)
mk,mc=codes("motif")
mk=mk[ok]
nanm=np.where(mc=="nan")[0]
mnan=(mk<0)|(np.isin(mk,nanm) if len(nanm) else False)
print("\n=== MOTIF CONSISTENCY, WHOLE ATLAS ===")
d=pd.DataFrame({"cid":cid,"m":mk,"nan":mnan})
sub=d[~d.nan]
nu=sub.groupby("cid").m.nunique()
print("clonotypes with >=1 motif:",len(nu)," max distinct motifs per clonotype:",nu.max()," with >1:",(nu>1).sum())
gg=d.groupby("cid")["nan"].agg(["min","max"])
print("clonotypes MIXED assigned/nan (atlas-wide):",((gg["min"]==False)&(gg["max"]==True)).sum())
sk,sc=codes("sample_id"); pk,pc=codes("pathogen")
sk=sk[ok]; pk=pk[ok]
cov=(pc[pk]=="SARS-CoV-2")
print("\nCOVID paired cells:",cov.sum()," unique sample_id:",len(np.unique(sk[cov])))
