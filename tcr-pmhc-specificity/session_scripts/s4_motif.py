import numpy as np, pandas as pd
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
cov=pd.read_parquet(SP+"covid_cells.parquet")
cov["motif"]=cov["motif"].astype(str)
print("=== MOTIF column, COVID paired cells (n=%d) ==="%len(cov))
print("cells with motif=='nan':", (cov.motif=="nan").sum())
print("cells with motif assigned:", (cov.motif!="nan").sum())
m=cov[cov.motif!="nan"]
print("unique motif ids among COVID cells:", m.motif.nunique())
print("example motif ids:", m.motif.unique()[:5])

# is motif per-cell or per-clonotype-consistent?
g=cov.groupby("clono",observed=True)["motif"].agg(lambda s: s.nunique())
gn=cov[cov.motif!="nan"].groupby("clono",observed=True)["motif"].nunique()
print("\n-- consistency --")
print("clonotypes with >1 DISTINCT non-nan motif id:", (gn>1).sum(), "/", gn.shape[0])
# mixed nan / non-nan within a clonotype
has=cov.assign(hasm=cov.motif!="nan").groupby("clono",observed=True)["hasm"].agg(['sum','size'])
mixed=((has['sum']>0)&(has['sum']<has['size'])).sum()
print("clonotypes with SOME cells motif-assigned and some nan:", mixed)
print("clonotypes fully assigned:", (has['sum']==has['size']).sum(), " fully unassigned:", (has['sum']==0).sum())

# clonotype-level motif
cl=cov.groupby("clono",observed=True).agg(n_cells=("clono","size"),
    motif=("motif", lambda s: (s[s!="nan"].iloc[0] if (s!="nan").any() else "nan")),
    n_donor=("donor_id","nunique"))
cl=cl.reset_index()
print("\n=== CLONOTYPE-LEVEL (COVID, n=%d) ==="%len(cl))
print("clonotypes with a motif:", (cl.motif!="nan").sum(), "(%.2f%%)"%(100*(cl.motif!="nan").mean()))
cm=cl[cl.motif!="nan"]
print("distinct motif clusters covering them:", cm.motif.nunique())
sz=cm.groupby("motif").size().sort_values(ascending=False)
print("cluster size (clonotypes per motif cluster): mean %.2f median %.1f max %d"%(sz.mean(),sz.median(),sz.max()))
for t in [2,3,5,10,20,50]:
    nn=(sz>=t).sum(); print("  clusters with >=%-3d clonotypes: %6d  -> %7d clonotypes"%(t,nn,sz[sz>=t].sum()))
print("\ntop 20 cluster sizes:", sz.head(20).values.tolist())
print("singleton clusters (1 clonotype):", (sz==1).sum())
cl.to_parquet(SP+"covid_clono.parquet", index=False)

# motif clusters spanning >1 donor
dd=cov[cov.motif!="nan"].groupby("motif",observed=True)["donor_id"].nunique()
print("\nmotif clusters spanning >=2 donors:", (dd>=2).sum(), " >=3 donors:", (dd>=3).sum())

# ---- severity ----
print("\n=== SEVERITY (COVID) ===")
print(cov.severity.astype(str).value_counts())
cs=cov.groupby("clono",observed=True)["severity"].agg(lambda s: (s.astype(str)[s.astype(str)!="nan"].iloc[0] if (s.astype(str)!="nan").any() else "nan"))
print("\nCOVID clonotypes with severity annotated:", (cs!="nan").sum(), "of", len(cs), "(%.1f%%)"%(100*(cs!="nan").mean()))
print("\n=== annotation_level_1 / 2 (COVID cells) ===")
print(cov.annotation_level_1.astype(str).value_counts())
print()
print(cov.annotation_level_2.astype(str).value_counts().head(20))
print("\ndonors in COVID subset:", cov.donor_id.nunique(), " tissues:", cov.tissue.astype(str).value_counts().to_dict())
