import numpy as np, pandas as pd
pd.set_option('display.width', 240)
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
V = "/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
v = pd.read_csv(V); v["k2"] = v.cdr3_alpha_aa.astype(str) + "|" + v.cdr3_beta_aa.astype(str)
k2v = set(v.k2); k2sc = set(v.loc[v.epitope_aa.isin(["YLQPRTFLL", "TTDPSFLGRY"]), "k2"])

cl = pd.read_parquet(SP + "covid_clono_full.parquet")
agg = pd.read_parquet(SP + "atlas_clono_agg.parquet")
val_motifs = set(agg.loc[agg.k2.isin(k2v) & (agg.motif != "nan"), "motif"])
sz = cl[cl.motif != "nan"].groupby("motif").size(); big = set(sz[sz >= 2].index)

print("=== strategy (a) inside the COVID subset, authoritative (from cells) ===")
a = cl[cl.k2.isin(k2v)]
print("COVID clonotypes (V/J-resolved) matching validation:", len(a), " unique (cdr3a,cdr3b) pairs:", a.k2.nunique())
print("  CD8:", a.cd8.sum(), " cells total:", a.n_cells.sum(), " mean cells/clonotype %.1f" % a.n_cells.mean(),
      " max:", a.n_cells.max(), " with >=10 cells:", (a.n_cells >= 10).sum())
asc = cl[cl.k2.isin(k2sc)]
print("COVID clonotypes matching a SARS-CoV-2-EPITOPE (YLQ/TTD) validated TCR:", len(asc), "unique pairs:", asc.k2.nunique())

print("\n=== motif-neighbourhood pools, CD8-restricted ===")
mv = cl[cl.motif.isin(val_motifs)]
print("COVID clonotypes in motif clusters of ANY validated TCR: %d (CD8 %d, new/non-validated CD8 %d)"
      % (len(mv), mv.cd8.sum(), mv[mv.cd8 & ~mv.k2.isin(k2v)].shape[0]))
sc_motifs = set(agg.loc[agg.k2.isin(k2sc) & (agg.motif != "nan"), "motif"])
ms = cl[cl.motif.isin(sc_motifs)]
print("COVID clonotypes in motif clusters of YLQ/TTD validated TCRs: %d (CD8 %d, new %d)"
      % (len(ms), ms.cd8.sum(), ms[~ms.k2.isin(k2v)].shape[0]))

print("\n=== FINAL SIZING TABLE (TCRs -> structures, x2 SARS epitopes, x5 full panel) ===")
rows = []
def add(name, d):
    n = len(d); rows.append((name, n, 2 * n, 5 * n))
add("A  validated exact-match (COVID, V/J-resolved)", a)
add("A' validated exact-match (all atlas pathogens, unique pairs)", pd.DataFrame(index=range(108)))
add("B1 CD8 & >=50 cells", cl[cl.cd8 & (cl.n_cells >= 50)])
add("B2 CD8 & >=20 cells", cl[cl.cd8 & (cl.n_cells >= 20)])
add("B3 CD8 & >=5 cells & >=2 donors (public+expanded)", cl[cl.cd8 & (cl.n_cells >= 5) & (cl.n_donor >= 2)])
add("C1 CD8 & motif cluster of a validated TCR (new only)", mv[mv.cd8 & ~mv.k2.isin(k2v)])
add("C2 CD8 & any shared motif cluster (>=2 clonotypes)", cl[cl.cd8 & cl.motif.isin(big)])
add("D  random CD8 COVID singleton (control pool available)", cl[cl.cd8 & (cl.n_cells == 1) & ~cl.motif.isin(big) & ~cl.k2.isin(k2v)])
t = pd.DataFrame(rows, columns=["pool", "N_TCR", "structures_2ep", "structures_5ep"])
print(t.to_string(index=False))

print("\n=== PROPOSED BATCH ===")
prim = cl[cl.cd8 & (cl.n_cells >= 5) & (cl.n_donor >= 2)]
print("primary  B3 public+expanded CD8 : N=%d (min cells %d, max %d, donors up to %d)"
      % (len(prim), prim.n_cells.min(), prim.n_cells.max(), prim.n_donor.max()))
anchor = a
print("anchor   A validated exact-match : N=%d" % len(anchor))
c1 = mv[mv.cd8 & ~mv.k2.isin(k2v)]
print("bridge   C1 motif nbrs of validated: N=%d" % len(c1))
rng = np.random.default_rng(42)
pool_d = cl[cl.cd8 & (cl.n_cells == 1) & ~cl.motif.isin(big) & ~cl.k2.isin(k2v)]
ctrl = pool_d.sample(500, random_state=42)
print("control  D random CD8 singletons  : N=500 (drawn from %d)" % len(pool_d))
u = pd.concat([anchor, prim, c1, ctrl]).drop_duplicates("clono")
print("\nUNION (dedup on clonotype): N_TCR=%d -> structures: %d (2 SARS epitopes) / %d (5-epitope panel)"
      % (len(u), 2 * len(u), 5 * len(u)))
print("precedent affordable run was 8,702 structures (31 TCRs x 949 peptides)")
# 400-TCR trimmed version
prim2 = prim.sort_values(["n_donor", "n_cells"], ascending=False).head(300)
u2 = pd.concat([anchor, prim2, c1.head(150), pool_d.sample(300, random_state=7)]).drop_duplicates("clono")
print("\nTRIMMED (anchor %d + top300 public/expanded + 150 motif nbrs + 300 controls) = N_TCR %d -> %d structures (2 ep) / %d (5 ep)"
      % (len(anchor), len(u2), 2 * len(u2), 5 * len(u2)))
# severity balance of the primary
cells = pd.read_parquet(SP + "covid_cells.parquet", columns=["clono", "severity"])
cells["severity"] = cells["severity"].astype(str)
sv = cells[cells.clono.isin(set(prim.clono))]
print("\nseverity of cells in primary pool:"); print(sv.severity.value_counts())
