
import scanpy as sc, anndata as ad, numpy as np, pandas as pd, json, time
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
H5="/data/yzy21/vitaminD_AD_PFC427/PFC427_raw_data.h5ad"
gs=json.load(open(f"{PROJ}/vdr_response_genesets.json"))
sets={"panel":gs["panel_chipseq"],"chea":gs["chea_consensus"],"canon":gs["canonical_core"]}
union=sorted(set().union(*[set(v) for v in sets.values()]))
t0=time.time()
A=sc.read_h5ad(H5, backed="r")
var_names=set(A.var_index if hasattr(A,"var_index") else A.var_names)
present={g for g in union if g in var_names}
print("union genes:",len(union),"| present in h5ad:",len(present),flush=True)
for k,v in sets.items():
    p=[g for g in v if g in present]
    print(f"  {k}: {len(p)}/{len(v)} present",flush=True)
# subset columns
cols=[g for g in union if g in present]
sub=A[:, cols].to_memory()
print("submatrix:",sub.shape,"t=%.0f"%(time.time()-t0),flush=True)
# normalize
sc.pp.normalize_total(sub, target_sum=1e4)
sc.pp.log1p(sub)
X=sub.X
X=np.asarray(X.todense()) if hasattr(X,"todense") else np.asarray(X)
gidx={g:i for i,g in enumerate(cols)}
scores={}
for k,v in sets.items():
    idx=[gidx[g] for g in v if g in gidx]
    scores[f"score_{k}"]=X[:,idx].mean(axis=1)
df=pd.DataFrame(scores)
df["obsnames"]=list(sub.obs_names)
df["n_counts"]=A.obs["n_counts"].values if "n_counts" in A.obs else np.nan
df.to_parquet(f"{PROJ}/results/pfc427_vdr_response_scores_raw.parquet")
print("scores saved:",df.shape,flush=True)
print("EXTRACT_DONE",flush=True)
