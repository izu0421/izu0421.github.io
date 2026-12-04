#!/usr/bin/env python3
"""23_reversal_clean_direction.py — Stage-2 reversal ranking against the CLEAN
full-gene MS direction, with genetic-priority integration.

Supersedes the reversal scores in script 18, which used the contaminated
2000-HVG mean-difference direction. Here the disease-direction vector is the
58 clean replicated genes from script 22 (disease_direction_MS_full.parquet,
clean_direction=True), signed by rho_mean.

For each knockdown x context in the perturb DE atlas:
    reversal_score = -Pearson( KD.log_fc[clean_genes], rho_mean[clean_genes] )
  POSITIVE => KD effect OPPOSES the MS shift => candidate MS-reversing (therapeutic).

Then a genetic-priority layer: KDs whose target gene has MS genetic support
(Open Targets L2G, CD4 cis-eQTL) get a priority flag + a combined rank that
multiplies the reversal percentile by a genetic weight.

Inputs : data/perturb_atlas/GWCD4i.DE_stats.h5ad
         results/disease_direction_MS_full.parquet   (clean_direction, rho_mean)
         data/ms_genetic_evidence.tsv                 (L2G, cd4_eqtl per gene)
         id_map.tsv
Output : results/reversal_ranking_MS_clean.parquet
         data/integrated/reversal_ranking_MS_clean_top.tsv
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.stats import pearsonr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT  = os.path.join(REPO, "data", "integrated")
RES  = os.path.join(REPO, "results")
PERT = os.path.join(REPO, "data", "perturb_atlas", "GWCD4i.DE_stats.h5ad")
DIR  = os.path.join(RES, "disease_direction_MS_full.parquet")
GEN  = os.path.join(REPO, "data", "ms_genetic_evidence.tsv")
IDMAP= os.path.join(REPO, "id_map.tsv")
OUT  = os.path.join(RES, "reversal_ranking_MS_clean.parquet")
QC   = os.path.join(INT, "reversal_ranking_MS_clean_top.tsv")

MIN_DE = 10

def main():
    idm = pd.read_csv(IDMAP, sep="\t")
    ens2sym = dict(zip(idm["ensembl"], idm["hgnc_symbol"]))

    # ---- clean MS direction: 58 genes, signed by rho_mean ----
    d = pd.read_parquet(DIR)
    clean = d[d["clean_direction"]].copy()
    dir_vec = pd.Series(clean["rho_mean"].values, index=clean["gene"].values)
    print(f"[23] clean direction: {len(dir_vec)} genes", flush=True)

    # ---- perturb DE ----
    P = ad.read_h5ad(PERT)
    P_sym = np.array([ens2sym.get(e, None) for e in P.var_names])
    # map direction genes to perturb columns
    shared = [g for g in dir_vec.index if g in set(P_sym[P_sym != None])]
    print(f"[23] direction genes present in perturb: {len(shared)}/{len(dir_vec)}", flush=True)
    col_of = {}
    for j, s in enumerate(P_sym):
        if s in dir_vec.index and s not in col_of:
            col_of[s] = j
    shared = [g for g in shared if g in col_of]
    cols = [col_of[g] for g in shared]
    dvec = dir_vec[shared].values.astype(np.float32)

    logfc = P.layers["log_fc"]
    logfc = np.asarray(logfc.todense()) if sp.issparse(logfc) else np.asarray(logfc)
    M = logfc[:, cols]  # KDs x clean_genes

    nDE = pd.to_numeric(P.obs["n_total_de_genes"], errors="coerce").fillna(0).values
    rev = np.full(P.n_obs, np.nan, dtype=np.float32)
    for i in range(P.n_obs):
        if nDE[i] < MIN_DE: continue
        v = M[i]
        if np.all(v == 0) or np.std(v) == 0: continue
        r = np.corrcoef(v, dvec)[0, 1]
        rev[i] = -r  # positive = opposes MS = therapeutic
    n_scored = int(np.isfinite(rev).sum())
    print(f"[23] scored {n_scored} KD signatures", flush=True)

    out = P.obs[["target_contrast_gene_name", "culture_condition", "n_total_de_genes"]].copy()
    out.columns = ["kd_gene", "context", "n_de_genes"]
    out = out.reset_index(drop=True)
    out["reversal_clean"] = rev
    out["reversal_pct"] = out["reversal_clean"].rank(pct=True)  # 0..1, higher=more therapeutic

    # ---- genetic priority layer ----
    gen = pd.read_csv(GEN, sep="\t")
    gmap = gen.set_index("gene")
    out["l2g_max"]  = out["kd_gene"].map(gmap["l2g_max"])
    out["cd4_eqtl"] = out["kd_gene"].map(gmap["cd4_eqtl"]).fillna(False)
    out["ms_genetic_target"] = out["kd_gene"].isin(set(gen["gene"]))
    out["ms_highconf_genetic"] = out["kd_gene"].isin(set(gen[(gen["l2g_max"] > 0.5) & (gen["cd4_eqtl"])]["gene"]))
    # combined score: reversal percentile x genetic weight (1 + 2*L2G if genetic target)
    gw = 1.0 + 2.0 * out["l2g_max"].fillna(0.0) * out["ms_genetic_target"].astype(float)
    out["combined_score"] = out["reversal_pct"] * gw
    out["combined_rank"] = out["combined_score"].rank(ascending=False, method="min")

    os.makedirs(RES, exist_ok=True)
    out.to_parquet(OUT)

    placed = out[out["reversal_clean"].notna()].copy()
    top_rev = placed.sort_values("reversal_clean", ascending=False).head(25)
    top_comb = placed[placed["ms_genetic_target"]].sort_values("combined_score", ascending=False).head(25)
    top_rev.to_csv(QC, sep="\t", index=False)
    print("[23] TOP reversal (any gene):", list(top_rev.head(12)["kd_gene"]), flush=True)
    print("[23] TOP reversal AT genetic targets:",
          list(placed[placed["ms_genetic_target"]].sort_values("reversal_clean", ascending=False).head(12)["kd_gene"]), flush=True)
    print("[23] TOP combined (genetic-weighted):", list(top_comb.head(12)["kd_gene"]), flush=True)
    print(f"[23] genetic-target KDs scored: {int((placed['ms_genetic_target']).sum())}; high-conf: {int(placed['ms_highconf_genetic'].sum())}", flush=True)
    print("[23] DONE")

if __name__ == "__main__":
    main()
