import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
pd.set_option('display.width', 240)
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
V = "/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
v = pd.read_csv(V)
v["k2"] = v.cdr3_alpha_aa.astype(str) + "|" + v.cdr3_beta_aa.astype(str)

print("=== validation file structure ===")
per = v.groupby("k2")["epitope_aa"].nunique()
print("TCR pairs tested against >1 epitope:", (per > 1).sum(), "of", len(per))
print("pos rows with vdjdb_score>0:", ((v.pos == 1) & (v.vdjdb_score > 0)).sum(),
      "| neg rows with vdjdb_score>0:", ((v.neg == 1) & (v.vdjdb_score > 0)).sum())
print("\nvdjdb_score x label:")
print(pd.crosstab(v.vdjdb_score, v[["pos", "neg", "ambiguous"]].idxmax(axis=1)))

# ---- AUC variance on the matched set ----
def hanley(A, np_, nn_):
    Q1 = A / (2 - A); Q2 = 2 * A * A / (1 + A)
    return np.sqrt((A * (1 - A) + (np_ - 1) * (Q1 - A * A) + (nn_ - 1) * (Q2 - A * A)) / (np_ * nn_))

print("\n=== AUC precision on the 108-pair matched set (88 pos / 9 neg after dropping 11 ambiguous) ===")
for A in [0.6, 0.7, 0.8, 0.9]:
    se = hanley(A, 88, 9)
    print("  true AUC %.2f -> SE %.3f, 95%% CI [%.2f, %.2f]" % (A, se, max(0, A - 1.96 * se), min(1, A + 1.96 * se)))
print("  compare a balanced 300/300 set at AUC 0.80 -> SE %.3f" % hanley(0.8, 300, 300))
print("  compare 400 pos / 400 random-atlas neg at AUC 0.80 -> SE %.3f" % hanley(0.8, 400, 400))
# empirical null: how often does a random scorer reach AUC>=0.8 with 88/9?
rng = np.random.default_rng(0)
y = np.r_[np.ones(88), np.zeros(9)]
null = np.array([roc_auc_score(y, rng.random(97)) for _ in range(20000)])
print("  random-scorer null with 88/9: mean %.3f sd %.3f; P(AUC>=0.70)=%.3f P(AUC>=0.80)=%.3f P(AUC<=0.30)=%.3f"
      % (null.mean(), null.std(), (null >= .7).mean(), (null >= .8).mean(), (null <= .3).mean()))
print("  SARS-epitope-only subset (10 pos / 2 neg): AUC takes only %d distinct values" % (10 * 2 + 1))
y2 = np.r_[np.ones(10), np.zeros(2)]
null2 = np.array([roc_auc_score(y2, rng.random(12)) for _ in range(20000)])
print("    random-scorer null with 10/2: sd %.3f; P(AUC>=0.80)=%.3f  P(AUC==1.0)=%.3f"
      % (null2.std(), (null2 >= .8).mean(), (null2 >= 1.0).mean()))

# ---- candidate pools, exact N ----
cells = pd.read_parquet(SP + "covid_cells.parquet",
                        columns=["clono", "motif", "donor_id", "annotation_level_1", "severity"])
cells["motif"] = cells["motif"].astype(str)
cells["annotation_level_1"] = cells["annotation_level_1"].astype(str)
cl = cells.groupby("clono", observed=True).agg(
    n_cells=("clono", "size"),
    motif=("motif", "first"),
    n_donor=("donor_id", "nunique"),
    n_cd8=("annotation_level_1", lambda s: (s == "T CD8").sum()),
)
cl = cl.reset_index()
cl["k2"] = cl.clono.str.split("|").str[0] + "|" + cl.clono.str.split("|").str[3]
cl["cd8"] = cl.n_cd8 > 0
print("\n=== COVID clonotype pool, exact N ===")
print("total COVID clonotypes:", len(cl))
agg = pd.read_parquet(SP + "atlas_clono_agg.parquet")
val_motifs = set(agg.loc[agg.k2.isin(set(v.k2)) & (agg.motif != "nan"), "motif"])
sc_motifs = set(agg.loc[agg.k2.isin(set(v.loc[v.epitope_aa.isin(["YLQPRTFLL", "TTDPSFLGRY"]), "k2"])) & (agg.motif != "nan"), "motif"])

pools = {}
pools["A_validated_exact"] = cl[cl.k2.isin(set(v.k2))]
pools["B_exp_ge10"] = cl[cl.n_cells >= 10]
pools["B_exp_ge10_cd8"] = cl[(cl.n_cells >= 10) & cl.cd8]
pools["B_exp_ge20_cd8"] = cl[(cl.n_cells >= 20) & cl.cd8]
pools["B_exp_ge50_cd8"] = cl[(cl.n_cells >= 50) & cl.cd8]
pools["B_public_cd8"] = cl[(cl.n_donor >= 2) & cl.cd8]
pools["B_public_exp5_cd8"] = cl[(cl.n_donor >= 2) & (cl.n_cells >= 5) & cl.cd8]
sz = cl[cl.motif != "nan"].groupby("motif").size()
big = set(sz[sz >= 2].index)
pools["C_motif_shared_any"] = cl[cl.motif.isin(big)]
pools["C_motif_shared_cd8"] = cl[cl.motif.isin(big) & cl.cd8]
pools["C_motif_of_validated"] = cl[cl.motif.isin(val_motifs)]
pools["C_motif_of_validated_new"] = cl[cl.motif.isin(val_motifs) & ~cl.k2.isin(set(v.k2))]
pools["C_motif_of_SARSepitope_binders"] = cl[cl.motif.isin(sc_motifs)]
for k, d in pools.items():
    print("  %-34s N=%7d   cells=%9d   CD8frac=%.2f" % (k, len(d), d.n_cells.sum(), d.cd8.mean() if len(d) else 0))

# intersections
A = set(pools["A_validated_exact"].clono); B = set(pools["B_exp_ge20_cd8"].clono); C = set(pools["C_motif_shared_cd8"].clono)
print("\noverlaps: A&B=%d  A&C=%d  B&C=%d  A|B|C=%d" % (len(A & B), len(A & C), len(B & C), len(A | B | C)))

# recommended primary: CD8 + (expanded>=20 OR in a shared motif cluster), union with validated
prim = cl[cl.cd8 & ((cl.n_cells >= 20) | cl.motif.isin(big) | cl.k2.isin(set(v.k2)))]
print("\nRECOMMENDED PRIMARY (CD8 & (>=20 cells | shared motif | validated)): N=%d" % len(prim))
for t in [20, 30, 50, 75, 100]:
    pp = cl[cl.cd8 & ((cl.n_cells >= t) | cl.motif.isin(big) | cl.k2.isin(set(v.k2)))]
    print("   threshold >=%-3d cells -> N=%d" % (t, len(pp)))

# top-N by clone size, CD8
topn = cl[cl.cd8].sort_values("n_cells", ascending=False)
for N in [250, 400, 500, 800, 1000]:
    s = topn.head(N)
    print("  top-%-5d CD8 COVID clones: min clone size %d, max %d, donors %d" % (N, s.n_cells.min(), s.n_cells.max(), s.n_donor.max()))

# control arm: random CD8 COVID singletons
rng2 = np.random.default_rng(1)
sing = cl[cl.cd8 & (cl.n_cells == 1) & (cl.motif != "nan") & ~cl.motif.isin(big)]
print("\nCONTROL POOL (CD8, 1 cell, singleton motif cluster, not validated): N available =", len(sing))
cl.to_parquet(SP + "covid_clono_full.parquet", index=False)
print("saved covid_clono_full.parquet")
