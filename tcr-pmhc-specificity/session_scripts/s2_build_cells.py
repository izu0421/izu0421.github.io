import h5py, numpy as np, pandas as pd, time
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
H="/home/yzy21/rfs/rfs-teichlab-nfs-iCNyzSAaucw/lmd76/code_hpc/data/tcellatlas.h5ad"
cols=["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j","pathogen","pathogen_type","disease",
      "motif","donor_id","sample_id","severity","tissue",
      "annotation_level_1","annotation_level_2","annotation_level_3","annotation_level_4"]
f=h5py.File(H,'r'); obs=f['obs']
d={}
for k in cols:
    t=time.time()
    g=obs[k]
    cats=g['categories'][:]
    cats=np.array([c.decode() if isinstance(c,bytes) else c for c in cats])
    codes=g['codes'][:]
    d[k]=pd.Categorical.from_codes(codes, categories=cats)
    print(k, "ncat",len(cats), "%.1fs"%(time.time()-t), flush=True)
df=pd.DataFrame(d)
print(df.shape)
df.to_parquet(SP+"atlas_cells.parquet", index=False)
print("saved")
