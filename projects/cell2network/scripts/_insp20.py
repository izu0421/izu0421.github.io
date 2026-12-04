import numpy as np, anndata as ad, pandas as pd, os
INT=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"data","integrated")
A=ad.read_h5ad(os.path.join(INT,"cd4_BC_singlecell_v2.h5ad"), backed="r")
print("V2", A.shape, "Xdtype", A.X.dtype)
print("obs_cols", list(A.obs.columns))
print("obs_index0", A.obs_names[0])
d=np.load(os.path.join(INT,"cd4_BC_scvi_latent.npz"), allow_pickle=True)
print("SCVI_npz_keys", list(d.keys()))
for k in d.keys():
    print("  ", k, d[k].shape, d[k].dtype)
pc=os.path.join(INT,"disease_enrichment_percell.parquet")
print("percell_exists", os.path.exists(pc))
if os.path.exists(pc):
    p=pd.read_parquet(pc)
    print("percell_shape", p.shape)
    print("percell_cols", list(p.columns))
    print(p.head(3).to_string())
