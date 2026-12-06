import numpy as np, pandas as pd
pd.set_option('display.width', 240)
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
V = "/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"

cells = pd.read_parquet(SP + "atlas_cells.parquet",
                        columns=["vj_aa", "vdj_aa", "vj_v", "vj_j", "vdj_v", "vdj_j",
                                 "pathogen", "motif", "donor_id", "severity",
                                 "annotation_level_1", "annotation_level_2"])
for c in ["vj_aa", "vdj_aa", "vj_v", "vj_j", "vdj_v", "vdj_j", "pathogen", "motif", "annotation_level_1", "annotation_level_2"]:
    cells[c] = cells[c].astype(str)
ok = np.ones(len(cells), bool)
for c in ["vj_aa", "vj_v", "vj_j", "vdj_aa", "vdj_v", "vdj_j"]:
    ok &= cells[c] != "nan"
p = cells.loc[ok].copy()
p["k2"] = p.vj_aa + "|" + p.vdj_aa
p["clono"] = p.vj_aa + "|" + p.vj_v + "|" + p.vj_j + "|" + p.vdj_aa + "|" + p.vdj_v + "|" + p.vdj_j
print("paired cells:", len(p), "clonotypes:", p.clono.nunique(), flush=True)

# -------- clonotype-level table across whole atlas --------
agg = p.groupby("clono", observed=True, sort=False).agg(
    n_cells=("clono", "size"),
    motif=("motif", "first"),
    k2=("k2", "first"),
    n_covid_cells=("pathogen", lambda s: (s == "SARS-CoV-2").sum()),
)
print("done agg", agg.shape, flush=True)

# -------- CD8 restriction (class I epitopes) --------
is_cd8 = (p.annotation_level_1 == "T CD8")
cd8 = p.loc[is_cd8]
cov_cd8 = cd8.loc[cd8.pathogen == "SARS-CoV-2"]
print("\n=== CD8 restriction ===")
print("COVID CD8 paired cells:", len(cov_cd8), " unique clonotypes:", cov_cd8.clono.nunique())
vc8 = cov_cd8.groupby("clono", observed=True).size()
for t in [2, 3, 5, 10, 20, 50]:
    print("  COVID CD8 clonotypes with >=%-3d cells: %7d" % (t, (vc8 >= t).sum()))
# CD8 + expanded + motif-clustered
m8 = cov_cd8.loc[cov_cd8.motif != "nan"]
sz8 = m8.drop_duplicates("clono").groupby("motif").size()
print("COVID CD8 clonotypes with motif:", m8.clono.nunique(),
      "| in clusters with >=2 CD8 COVID clonotypes:", sz8[sz8 >= 2].sum(),
      "| >=3:", sz8[sz8 >= 3].sum())

# -------- validated set --------
v = pd.read_csv(V)
v["k2"] = v.cdr3_alpha_aa.astype(str) + "|" + v.cdr3_beta_aa.astype(str)
k2v = set(v.k2)
agg["is_val"] = agg.k2.isin(k2v)
print("\nclonotypes matching validation file:", agg.is_val.sum())

# motif clusters containing a validated TCR
val_motifs = set(agg.loc[agg.is_val & (agg.motif != "nan"), "motif"])
print("validated clonotypes that have a motif:", (agg.is_val & (agg.motif != "nan")).sum(),
      "-> distinct motif clusters:", len(val_motifs))
nb = agg.loc[agg.motif.isin(val_motifs)]
print("ALL atlas clonotypes in those clusters:", len(nb), " (excluding the validated ones:", len(nb) - nb.is_val.sum(), ")")
print("  of which have >=1 COVID cell:", (nb.n_covid_cells > 0).sum())

# restrict to the SARS-CoV-2 epitopes only
sc = v.loc[v.epitope_aa.isin(["YLQPRTFLL", "TTDPSFLGRY"])]
k2sc = set(sc.k2)
agg["is_val_sc"] = agg.k2.isin(k2sc)
sc_motifs = set(agg.loc[agg.is_val_sc & (agg.motif != "nan"), "motif"])
print("\nSARS-CoV-2-epitope validated clonotypes present in atlas:", agg.is_val_sc.sum(),
      "with motif:", (agg.is_val_sc & (agg.motif != "nan")).sum(), "-> clusters:", len(sc_motifs))
nbs = agg.loc[agg.motif.isin(sc_motifs)]
print("atlas clonotypes in SARS-epitope binder clusters:", len(nbs),
      " new (non-validated):", len(nbs) - nbs.is_val_sc.sum(),
      " with >=1 COVID cell:", (nbs.n_covid_cells > 0).sum())
print("cluster sizes:", nbs.groupby("motif").size().sort_values(ascending=False).values.tolist()[:20])

# -------- cross-pathogen motif sharing --------
mp = p.loc[p.motif != "nan"].groupby("motif", observed=True)["pathogen"].nunique()
covm = set(p.loc[(p.pathogen == "SARS-CoV-2") & (p.motif != "nan"), "motif"])
print("\n=== cross-pathogen motif sharing ===")
print("motif clusters containing COVID cells:", len(covm))
shared = mp.loc[list(covm)]
print("  of those, clusters also containing >=1 non-COVID pathogen:", (shared >= 2).sum())

agg.reset_index().to_parquet(SP + "atlas_clono_agg.parquet", index=False)
print("\nsaved atlas_clono_agg.parquet")
