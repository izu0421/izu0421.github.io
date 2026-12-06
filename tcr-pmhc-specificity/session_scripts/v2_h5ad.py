import h5py, numpy as np, pandas as pd
H="/home/yzy21/rfs/rfs-teichlab-nfs-iCNyzSAaucw/lmd76/code_hpc/data/tcellatlas.h5ad"
f=h5py.File(H,"r")
obs=f["obs"]
print("obs keys:", list(obs.keys()))
def getcol(name):
    g=obs[name]
    if isinstance(g,h5py.Group):
        cats=g["categories"][:]
        cats=np.array([c.decode() if isinstance(c,bytes) else str(c) for c in cats])
        codes=g["codes"][:]
        out=np.where(codes<0,"nan",cats[np.clip(codes,0,None)])
        return out, True
    else:
        return g[:], False
need=["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j","pathogen","annotation_level_1","donor_id","severity","tissue","motif","disease"]
cols={}
for n in need:
    cols[n],iscat=getcol(n)
    print(n,"len",len(cols[n]),"categorical" if iscat else "raw")
N=len(cols["pathogen"])
print("\nTOTAL CELLS:",N)
tcr=["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j"]
mask=np.ones(N,bool)
for c in tcr: mask &= (cols[c]!="nan")
print("complete paired TCR cells:",mask.sum())
df=pd.DataFrame({c:cols[c] for c in need})
print("unique V/J-resolved paired clonotypes:", df.loc[mask,tcr].drop_duplicates().shape[0])
print("\npathogen==SARS-CoV-2 ALL cells:", (cols["pathogen"]=="SARS-CoV-2").sum())
cm = mask & (cols["pathogen"]=="SARS-CoV-2")
print("pathogen==SARS-CoV-2 PAIRED cells:", cm.sum())
cov=df[cm]
print("unique COVID clonotypes:", cov[tcr].drop_duplicates().shape[0])
print("COVID donors:",cov.donor_id.nunique(),"disease:",cov.disease.value_counts().to_dict())
print("COVID tissue:",cov.tissue.value_counts().to_dict())
print("COVID annotation_level_1:",cov.annotation_level_1.value_counts().to_dict())
print("COVID severity:",cov.severity.value_counts().to_dict())
print("COVID motif assigned cells:", (cov.motif!="nan").sum())
cov.to_parquet("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/v2_covid.parquet",index=False)
df[mask].to_parquet("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/v2_paired.parquet",index=False)
print("\nhla-like obs keys:",[k for k in obs.keys() if any(s in k.lower() for s in ("hla","allele","mhc"))])
