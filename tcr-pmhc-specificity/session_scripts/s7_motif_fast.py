import numpy as np, pandas as pd
pd.set_option('display.width', 220)
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
cov = pd.read_parquet(SP + "covid_cells.parquet")
cov["motif"] = cov["motif"].astype(str)
n = len(cov)
print("=== MOTIF, COVID paired cells n=%d ===" % n, flush=True)
hasm = (cov.motif != "nan").values
print("cells motif-assigned: %d (%.2f%%)   nan: %d" % (hasm.sum(), 100 * hasm.mean(), (~hasm).sum()))
print("unique motif ids among COVID cells:", cov.loc[hasm, "motif"].nunique(), flush=True)

cov["cc"] = pd.factorize(cov["clono"])[0]
print("\n-- consistency: motif per-cell vs per-clonotype --", flush=True)
sub = cov.loc[hasm, ["cc", "motif"]].drop_duplicates()
cnt = sub.groupby("cc").size()
print("clonotypes with >=1 assigned cell:", len(cnt))
print("clonotypes with >1 DISTINCT motif id across their cells:", (cnt > 1).sum())
print("  max distinct motifs in one clonotype:", cnt.max())
g = pd.DataFrame({"cc": cov.cc.values, "h": hasm}).groupby("cc")["h"].agg(['sum', 'size'])
print("clonotypes fully assigned: %d | fully unassigned: %d | MIXED: %d" % (
    (g['sum'] == g['size']).sum(), (g['sum'] == 0).sum(),
    ((g['sum'] > 0) & (g['sum'] < g['size'])).sum()), flush=True)

first = cov.loc[hasm].drop_duplicates("cc")[["cc", "motif"]]
cl = pd.DataFrame({"cc": g.index, "n_cells": g['size'].values}).merge(first, on="cc", how="left")
cl["motif"] = cl["motif"].fillna("nan")
print("\n=== CLONOTYPE-LEVEL COVID n=%d ===" % len(cl))
print("clonotypes with a motif: %d (%.2f%%)" % ((cl.motif != "nan").sum(), 100 * (cl.motif != "nan").mean()))
sz = cl.loc[cl.motif != "nan"].groupby("motif").size().sort_values(ascending=False)
print("distinct motif clusters:", len(sz))
print("cluster size (clonotypes/cluster): mean %.3f median %.1f max %d" % (sz.mean(), sz.median(), sz.max()))
for t in [2, 3, 5, 10, 20, 50, 100]:
    k = (sz >= t).sum()
    print("  clusters >=%-4d clonotypes: %6d -> %7d clonotypes" % (k and t or t, k, sz[sz >= t].sum()))
print("singleton clusters:", (sz == 1).sum())
print("top 25 cluster sizes:", sz.head(25).values.tolist())
cl.to_parquet(SP + "covid_clono_motif.parquet", index=False)

dmap = cov.loc[hasm].groupby("motif", observed=True)["donor_id"].nunique()
print("\nmotif clusters spanning >=2 donors: %d  >=3: %d  >=5: %d" % (
    (dmap >= 2).sum(), (dmap >= 3).sum(), (dmap >= 5).sum()))

print("\n=== SEVERITY (COVID cells) ===")
print(cov.severity.astype(str).value_counts())
sv = (cov.severity.astype(str) != "nan").values
gs = pd.DataFrame({"cc": cov.cc.values, "h": sv}).groupby("cc")["h"].max()
print("\nCOVID clonotypes with severity annotated: %d / %d (%.1f%%)" % (gs.sum(), len(gs), 100 * gs.mean()))
print("\n=== annotation_level_1 (COVID cells) ===")
print(cov.annotation_level_1.astype(str).value_counts())
print("\n=== annotation_level_2 top 15 ===")
print(cov.annotation_level_2.astype(str).value_counts().head(15))
print("\ndonors:", cov.donor_id.nunique(), "samples:", cov.sample_id.nunique())
print("tissues:", cov.tissue.astype(str).value_counts().to_dict())
print("disease:", cov.disease.astype(str).value_counts().to_dict())
