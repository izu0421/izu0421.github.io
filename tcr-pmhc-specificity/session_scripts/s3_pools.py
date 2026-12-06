import numpy as np, pandas as pd
pd.set_option('display.width',200)
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
df=pd.read_parquet(SP+"atlas_cells.parquet")
print("all cells", len(df))
for c in ["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j"]:
    df[c]=df[c].astype(str)
ok=np.ones(len(df),bool)
for c in ["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j"]:
    ok &= (df[c]!="nan") & (df[c]!="") & df[c].notna()
print("cells with full paired TCR:", ok.sum())
p=df.loc[ok].copy()
p["clono"]=p.vj_aa+"|"+p.vj_v+"|"+p.vj_j+"|"+p.vdj_aa+"|"+p.vdj_v+"|"+p.vdj_j
print("unique paired clonotypes (all):", p.clono.nunique())
print("\n--- pathogen value counts (paired cells) ---")
print(p.pathogen.astype(str).value_counts())
cov=p[p.pathogen.astype(str)=="SARS-CoV-2"].copy()
print("\nCOVID paired cells:", len(cov), " unique clonotypes:", cov.clono.nunique())
cov.to_parquet(SP+"covid_cells.parquet", index=False)
p[["clono","pathogen"]].to_parquet(SP+"paired_clono_cells.parquet", index=False)

# ---- clonal expansion ----
vc=cov.groupby("clono",observed=True).size()
print("\n=== CLONAL EXPANSION (COVID, cells per clonotype) ===")
print("n clonotypes:",len(vc), "total cells:",vc.sum())
print("mean %.3f median %.1f max %d"%(vc.mean(),vc.median(),vc.max()))
for t in [1,2,3,5,10,20,50,100,200,500]:
    n=(vc>=t).sum()
    print("  >=%-4d cells: %8d clonotypes (%6.3f%%)  covering %9d cells"%(t,n,100*n/len(vc),vc[vc>=t].sum()))
print("\nsize histogram (1..10):")
print(vc.value_counts().sort_index().head(12))
print("\ntop 15 clone sizes:", sorted(vc.values)[-15:])

# expansion within donor (same clonotype may span donors)
cd=cov.groupby(["clono","donor_id"],observed=True).size()
print("\nmax cells for one clonotype in ONE donor:", cd.max())
nd=cov.groupby("clono",observed=True)["donor_id"].nunique()
print("clonotypes seen in >1 donor (public):", (nd>1).sum(), " in >=3 donors:", (nd>=3).sum())
