#!/usr/bin/env python3
"""16_disease_enrichment.py — per-cell kNN disease-vs-healthy fold enrichment on
the shared scVI manifold (script 15), for EVERY disease, plus the gene-level
disease direction that Stage 2 will try to reverse.

Method (user-provided compute_fold_enrichment, adapted to disease-vs-healthy):
  For a disease D, restrict the comparison to {cells of disease D} vs {healthy
  cells}. In scVI-kNN space, each cell's enrichment =
      log2( local_ratio / global_ratio )
  where ratio = (#disease neighbors + eps) / (#healthy neighbors + eps). A high
  positive score marks neighborhoods enriched for the disease state = the
  "pathogenic" region of the CD4 manifold for D.

We compute this for MS (focus) and every other disease with enough cells, on
ONE shared neighbor graph built on X_scVI (all cells), reading only disease vs
healthy neighbors for each D (other diseases are ignored in that D's ratio).

Gene direction (what Stage 2 reverses):
  For disease D, correlate each gene's log-normalized expression against the
  per-cell enrichment score across (disease + healthy) cells -> Spearman rho
  per gene. Positive rho = up in pathogenic neighborhoods. Done PER ATLAS, then
  replication filter: keep genes with concordant sign in atlas B and atlas C
  (for diseases present in both: MS, SLE; others = single-atlas direction).

Inputs:
  data/integrated/cd4_BC_scvi.h5ad     full object w/ X_scVI, counts, HVG
Outputs:
  data/integrated/disease_enrichment_percell.parquet   cell_id, disease scores
  results/disease_direction_<D>.parquet                per-gene rho per atlas + replicated
  data/integrated/enrichment_summary.tsv
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import rankdata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT  = os.path.join(REPO, "data", "integrated")
RES  = os.path.join(REPO, "results")
os.makedirs(RES, exist_ok=True)
IN   = os.path.join(INT, "cd4_BC_scvi.h5ad")

N_NEIGHBORS = 100      # k for the enrichment graph (user used ~499; 100 is ample and halves graph build)
MIN_DISEASE_CELLS = 500
OFFSET = 1e-10


def fold_enrichment(dists, target_mask, healthy_mask, n_neighbors, offset=OFFSET):
    """Per-cell log2 fold-enrichment of `target` vs `healthy` among kNN.
    Adapted from user's compute_fold_enrichment: ratio uses only disease+healthy
    neighbors (other-disease neighbors excluded from both numerator and denom).
    Enrichment is defined for cells that are themselves target or healthy."""
    tgt = target_mask.astype(bool)
    hlt = healthy_mask.astype(bool)
    n_tgt_global = tgt.sum(); n_hlt_global = hlt.sum()
    global_ratio = (n_tgt_global + offset) / (n_hlt_global + offset)
    n = dists.shape[0]
    enr = np.full(n, np.nan, dtype=np.float64)
    eval_cells = np.where(tgt | hlt)[0]
    indptr, indices = dists.indptr, dists.indices
    for i in eval_cells:
        nn = indices[indptr[i]:indptr[i+1]]
        nt = int(tgt[nn].sum()); nh = int(hlt[nn].sum())
        local_ratio = (nt + offset) / (nh + offset)
        enr[i] = np.log2(local_ratio / global_ratio)
    return enr


def spearman_gene_direction(Xlog, score, cells):
    """Spearman rho between each gene (cols of Xlog) and per-cell `score`,
    over `cells` (rows). Xlog: cells x genes sparse (log-normalized)."""
    sub = Xlog[cells]                       # ncell x ngene sparse
    s = score[cells]
    s_rank = rankdata(s)
    s_rank = (s_rank - s_rank.mean())
    s_norm = s_rank / (np.sqrt((s_rank**2).sum()) + 1e-12)
    # rank each gene column: dense per-column rank is heavy; use average-rank on
    # dense array (ncell modest per disease). Densify sub (ncell x ngene).
    D = np.asarray(sub.todense(), dtype=np.float64)
    # column-wise rank (vectorized: argsort-of-argsort, avg-tie approx via ordinal)
    R = D.argsort(axis=0).argsort(axis=0).astype(np.float64)
    R -= R.mean(axis=0, keepdims=True)
    R /= (np.sqrt((R**2).sum(axis=0, keepdims=True)) + 1e-12)
    rho = R.T @ s_norm                      # ngene
    return rho


def main():
    print(f"[16] loading {os.path.basename(IN)}")
    adata = sc.read_h5ad(IN)
    print(f"[16] {adata.n_obs:,} cells x {adata.n_vars:,} genes; X_scVI={'X_scVI' in adata.obsm}")

    # Build kNN directly with sklearn on the 30-dim scVI space. Bounded threads
    # (NOT one-per-core) so we don't oversubscribe a heavily loaded box; this is
    # exact and predictable, unlike pynndescent's thread explosion under load.
    from sklearn.neighbors import NearestNeighbors
    import scipy.sparse as _sp
    X = np.asarray(adata.obsm["X_scVI"], dtype=np.float32)
    n = X.shape[0]
    print(f"[16] building exact kNN (k={N_NEIGHBORS}) on X_scVI {X.shape} with 16 threads", flush=True)
    nn = NearestNeighbors(n_neighbors=N_NEIGHBORS+1, algorithm="auto", n_jobs=16)
    nn.fit(X)
    knn_dist, knn_idx = nn.kneighbors(X)    # (n, k+1) incl self
    print(f"[16] kNN done; assembling CSR", flush=True)
    # build CSR 'distances' matrix matching the fold_enrichment reader (row i -> its neighbors)
    rows = np.repeat(np.arange(n), N_NEIGHBORS+1)
    cols = knn_idx.ravel()
    data = knn_dist.ravel()
    dists = _sp.csr_matrix((data, (rows, cols)), shape=(n, n))

    disease = adata.obs["disease"].astype(str).values
    healthy_mask = adata.obs["is_healthy"].astype(str).isin(["True","true","1"]).values \
                   if adata.obs["is_healthy"].dtype==object else adata.obs["is_healthy"].values.astype(bool)
    atlas = adata.obs["atlas"].astype(str).values

    diseases = [d for d in pd.unique(disease)
                if d.lower() != "healthy" and (disease==d).sum() >= MIN_DISEASE_CELLS]
    print(f"[16] scoring {len(diseases)} diseases: {diseases}")

    # log-normalized expression for gene-direction correlation
    Xlog = adata.layers["counts"].copy().astype(np.float32)
    Xlog = sp.csr_matrix(Xlog)
    # normalize_total + log1p manually to keep counts layer intact
    lib = np.asarray(Xlog.sum(1)).ravel(); lib[lib==0]=1
    inv = sp.diags(1e4/lib)
    Xlog = inv @ Xlog
    Xlog.data = np.log1p(Xlog.data)
    genes = adata.var_names.to_numpy()

    # ---- Pass 1: per-cell enrichment for every disease (the primary deliverable) ----
    percell = pd.DataFrame(index=adata.obs_names)
    percell["disease"] = disease
    percell["atlas"] = atlas
    enr_store = {}
    summ = []
    for d in diseases:
        tgt = disease == d
        enr = fold_enrichment(dists, tgt, healthy_mask, N_NEIGHBORS)
        percell[f"enr_{d}"] = enr
        enr_store[d] = enr
        summ.append((d, int(tgt.sum()), int(healthy_mask.sum()), int(np.isfinite(enr).sum()),
                     float(np.nanmean(enr[tgt])), float(np.nanmean(enr[healthy_mask]))))
        print(f"[16]   {d}: {tgt.sum()} cells, mean_enr(disease)={np.nanmean(enr[tgt]):.3f} "
              f"mean_enr(healthy)={np.nanmean(enr[healthy_mask]):.3f}", flush=True)
    # write per-cell scores + summary NOW, before the slower gene-direction pass
    percell.to_parquet(os.path.join(INT, "disease_enrichment_percell.parquet"))
    pd.DataFrame(summ, columns=["disease","n_disease_cells","n_healthy_cells","n_cells_scored",
                                "mean_enr_disease","mean_enr_healthy"]).to_csv(
        os.path.join(INT, "enrichment_summary.tsv"), sep="\t", index=False)
    print("[16] per-cell enrichment written for all diseases", flush=True)

    # ---- Pass 2: gene direction (Spearman rho vs enrichment), per atlas + replication ----
    # Subsample healthy to <=40k per (disease,atlas) so the dense correlation is tractable.
    RNG = np.random.default_rng(0)
    MAX_HEALTHY = 40000
    for d in diseases:
        enr = enr_store[d]; tgt = disease == d
        dir_rows = {}
        for atl in ["B", "C"]:
            tsel = np.where((atlas==atl) & tgt & np.isfinite(enr))[0]
            hsel = np.where((atlas==atl) & healthy_mask & np.isfinite(enr))[0]
            if len(tsel) < 50 or len(hsel) < 50:
                continue
            if len(hsel) > MAX_HEALTHY:
                hsel = RNG.choice(hsel, MAX_HEALTHY, replace=False)
            sel = np.concatenate([tsel, hsel])
            dir_rows[atl] = spearman_gene_direction(Xlog, enr, sel)
        gd = pd.DataFrame({"gene": genes})
        for atl, rho in dir_rows.items():
            gd[f"rho_{atl}"] = rho
        if "rho_B" in gd and "rho_C" in gd:
            gd["replicated"] = (np.sign(gd["rho_B"])==np.sign(gd["rho_C"])) & \
                               (gd["rho_B"].abs()>0.05) & (gd["rho_C"].abs()>0.05)
            gd["rho_mean"] = gd[["rho_B","rho_C"]].mean(axis=1)
        else:
            only = [k for k in dir_rows]
            gd["replicated"] = False
            gd["rho_mean"] = gd[f"rho_{only[0]}"] if only else np.nan
        gd = gd.sort_values("rho_mean", ascending=False)
        gd.to_parquet(os.path.join(RES, f"disease_direction_{d}.parquet"))
        print(f"[16]     {d} gene direction: atlases={list(dir_rows)}, "
              f"replicated_genes={int(gd['replicated'].sum())}", flush=True)
    print("[16] DONE")

if __name__ == "__main__":
    main()
