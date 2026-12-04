
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp, json, time
t0=time.time()
DATA="/data/yzy21/vitaminD_AD_PFC427"
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
genes=["VDR","RXRA","RXRB","RXRG","CYP2R1","CYP27B1","CYP24A1","GC","CYP27A1","CYP3A4","DHCR7","CUBN","LRP2","LDLRAP1","ALB"]
A=ad.read_h5ad(f"{DATA}/PFC427_raw_data.h5ad", backed="r")
vi=A.var.index.astype(str)
gidx=[int(np.where(vi==g)[0][0]) for g in genes]
# pull the 15-gene submatrix across all cells (backed -> load only these columns)
X=A[:, gidx].to_memory().X
X=sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
cells=A.obs_names.astype(str).values
print("submatrix", X.shape, "t=%.0fs"%(time.time()-t0), flush=True)
# library-size normalize to 1e4 + log1p on FULL library size (use obs n_counts as total)
ncounts=A.obs["n_counts"].values.astype(float)
ncounts[ncounts==0]=1
Xn=X.multiply((1e4/ncounts)[:,None]).tocsr(); Xn.data=np.log1p(Xn.data)
score=np.asarray(Xn.mean(1)).ravel()
expr=pd.DataFrame(Xn.toarray(), columns=genes); expr.insert(0,"cellName",cells)
expr["score"]=score
expr.to_parquet(f"{PROJ}/results/pfc427_vitD_expr_score.parquet")
print("saved expr+score", expr.shape, "t=%.0fs"%(time.time()-t0), flush=True)
# join meta
meta=pd.read_csv(f"{PROJ}/data/meta.tsv", sep="\t", usecols=["cellName","Major_Cell_Type","Cell_Type","Individual"])
ind=pd.read_csv(f"{PROJ}/data/individual_metadata_deidentified.tsv", sep="\t")
ind=ind.rename(columns={"subject":"Individual","msex":"sex_male","Pathologic_diagnosis_of_AD":"AD"})
df=expr[["cellName","score"]].merge(meta,on="cellName",how="inner").merge(ind[["Individual","sex_male","AD"]],on="Individual",how="left")
df["sex"]=df.sex_male.map({1:"male",0:"female"})
df["grp"]=df.AD.map({"yes":"AD","no":"Control"})
df.to_parquet(f"{PROJ}/results/pfc427_percell_annotated.parquet")
print("annotated", df.shape, "matched_meta=%d"%df.Major_Cell_Type.notna().sum(), flush=True)
print("grp counts", df.grp.value_counts().to_dict(), flush=True)
print("sex counts", df.sex.value_counts().to_dict(), flush=True)
print("n_individuals", df.Individual.nunique(), flush=True)
print("DONE t=%.0fs"%(time.time()-t0), flush=True)
