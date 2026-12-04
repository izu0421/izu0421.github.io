
import anndata as ad, pandas as pd, numpy as np
A = ad.read_h5ad("/data/yzy21/vitaminD_AD_PFC427/PFC427_raw_data.h5ad", backed="r")
obs=A.obs
print("obsnames_sample", list(A.obs_names[:4]))
for cvar in ["bc","obsnames","batch"]:
    if cvar in obs.columns:
        v=obs[cvar].astype(str)
        print(f"{cvar}: n_unique={v.nunique()} sample={list(v.iloc[:3])}")
bm=pd.read_csv("/home/yzy21/yy/cs/vitaminD_AD_PFC427/data/batch_mapping_deidentified.tsv",sep="\t")
print("batch_mapping n_batch=",bm.batch.nunique(),"n_dataset=",bm.dataset.nunique(),"n_subject=",bm.subject.nunique())
ob=set(obs["batch"].astype(str).unique()); print("obs.batch n_unique=",len(ob))
print("overlap obs.batch vs bm.batch=", len(ob & set(bm.batch.astype(str))))
print("overlap obs.batch vs bm.dataset=", len(ob & set(bm.dataset.astype(str))))
