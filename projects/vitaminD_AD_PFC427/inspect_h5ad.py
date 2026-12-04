
import anndata as ad, numpy as np, pandas as pd, json, sys
MB="/home/yzy21/bin/micromamba"
DATA="/data/yzy21/vitaminD_AD_PFC427/PFC427_raw_data.h5ad"
A = ad.read_h5ad(DATA, backed="r")
print("shape", A.shape, flush=True)
print("obs_cols", list(A.obs.columns)[:40], flush=True)
# var index sample
print("var_head", list(A.var.index[:5]), flush=True)
print("var_cols", list(A.var.columns), flush=True)
genes=["VDR","RXRA","RXRB","RXRG","CYP2R1","CYP27B1","CYP24A1","GC","CYP27A1","CYP3A4","DHCR7","CUBN","LRP2","LDLRAP1","ALB"]
vi=A.var.index.astype(str)
present=[g for g in genes if g in set(vi)]
print("genes_present", present, flush=True)
print("genes_absent", [g for g in genes if g not in set(vi)], flush=True)
