#!/usr/bin/env python3
"""21_perturb_project_integrated.py — project CRISPRi KD signatures onto the
consolidated integrated UMAP (cd4_BC_integrated_10pct.h5ad).

The perturbation atlas we hold is the DE-statistics tier: 33,983 knockdown x context
EFFECT signatures (log_fc over downstream genes), NOT individual perturbed cells (the
raw 22M-cell perturb atlas was skipped). So "projecting perturb cells" = placing each
KD effect-signature on the patient manifold at the location whose expression state its
effect most resembles (cosine of centred log-expression vs the KD's log_fc over shared
genes), then colouring by the MS reversal score (from script 18).

Reuses reversal_score_MS from perturb_reversal_MS.parquet; recomputes ONLY the (umap_x,
umap_y) placement against THIS integrated manifold so KDs and patient cells share one
coordinate system.

Inputs : data/integrated/cd4_BC_integrated_10pct.h5ad   (X counts, X_umap, HGNC var)
         data/perturb_atlas/GWCD4i.DE_stats.h5ad         (log_fc, Ensembl var)
         data/integrated/perturb_reversal_MS.parquet     (reversal scores from script 18)
         id_map.tsv
Output : data/integrated/perturb_projected_integrated.parquet
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT  = os.path.join(REPO, "data", "integrated")
H5   = os.path.join(INT, "cd4_BC_integrated_10pct.h5ad")
PERT = os.path.join(REPO, "data", "perturb_atlas", "GWCD4i.DE_stats.h5ad")
REV  = os.path.join(INT, "perturb_reversal_MS.parquet")
IDMAP= os.path.join(REPO, "id_map.tsv")
OUT  = os.path.join(INT, "perturb_projected_integrated.parquet")

TOP_MATCH = 25      # KD placed at centroid of its top-N aligned cells
MIN_DE    = 10
N_BACKDROP= 60000   # patient cells used for matching (all 188k is fine but this is faster)

def main():
    idm = pd.read_csv(IDMAP, sep="\t")
    ens2sym = dict(zip(idm["ensembl"], idm["hgnc_symbol"]))

    print("[21] loading integrated h5ad", flush=True)
    A = ad.read_h5ad(H5)
    print(f"[21] {A.n_obs:,} cells x {A.n_vars:,} genes; obsm={list(A.obsm)}", flush=True)
    a_genes = pd.Index(A.var_names)

    print("[21] loading perturb DE", flush=True)
    P = ad.read_h5ad(PERT)
    P_sym = np.array([ens2sym.get(e, None) for e in P.var_names])
    shared = a_genes.intersection(pd.Index(P_sym[P_sym != None]).unique())
    print(f"[21] shared genes: {len(shared)}", flush=True)

    # perturb log_fc over shared genes (collapse dup HGNC by mean)
    pv_idx = {g: [] for g in shared}
    for j, s in enumerate(P_sym):
        if s in pv_idx: pv_idx[s].append(j)
    logfc = P.layers["log_fc"]
    logfc = np.asarray(logfc.todense()) if sp.issparse(logfc) else np.asarray(logfc)
    S = np.zeros((P.n_obs, len(shared)), dtype=np.float32)
    for k, g in enumerate(shared):
        cols = pv_idx[g]; S[:, k] = logfc[:, cols].mean(1) if len(cols) > 1 else logfc[:, cols[0]]
    Sc = S - S.mean(1, keepdims=True)
    Sn = Sc / (np.linalg.norm(Sc, axis=1, keepdims=True) + 1e-9)

    # patient backdrop: centred log-norm expression over shared genes
    rng = np.random.default_rng(0)
    idx = np.arange(A.n_obs)
    if A.n_obs > N_BACKDROP: idx = np.sort(rng.choice(idx, N_BACKDROP, replace=False))
    sidx = a_genes.get_indexer(shared)
    Xc = A.X[idx][:, sidx].astype(np.float32)
    lib = np.asarray(Xc.sum(1)).ravel(); lib[lib == 0] = 1
    Xc = Xc.multiply(1e4 / lib[:, None]).tocsr(); Xc.data = np.log1p(Xc.data)
    Xc = np.asarray(Xc.todense()); Xc -= Xc.mean(0, keepdims=True)
    Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
    umc = A.obsm["X_umap"][idx]
    print(f"[21] matching {Sn.shape[0]} KDs to {Xn.shape[0]} cells", flush=True)

    nDE = pd.to_numeric(P.obs["n_total_de_genes"], errors="coerce").fillna(0).values
    place = np.where(nDE >= MIN_DE)[0]
    xy = np.full((P.n_obs, 2), np.nan)
    B = 2000
    for i in range(0, len(place), B):
        chunk = place[i:i+B]
        cos = Sn[chunk] @ Xn.T
        top = np.argpartition(-cos, TOP_MATCH, axis=1)[:, :TOP_MATCH]
        for r, ci in enumerate(chunk):
            xy[ci] = umc[top[r]].mean(0)
    print(f"[21] placed {np.isfinite(xy[:,0]).sum()} KD signatures", flush=True)

    out = P.obs[["target_contrast_gene_name", "culture_condition", "n_total_de_genes"]].copy()
    out.columns = ["kd_gene", "context", "n_de_genes"]
    out["umap_x"], out["umap_y"] = xy[:, 0], xy[:, 1]
    # merge reversal scores from script 18 (match on kd_gene+context)
    rev = pd.read_parquet(REV)[["kd_gene", "context", "reversal_score_MS"]]
    out = out.reset_index(drop=True).merge(rev, on=["kd_gene", "context"], how="left")
    out.to_parquet(OUT)
    print(f"[21] wrote {OUT} ({len(out)} rows, {out.reversal_score_MS.notna().sum()} with reversal)", flush=True)
    print("[21] DONE")

if __name__ == "__main__":
    main()
