#!/usr/bin/env python3
"""20_build_integrated_h5ad.py — assemble the consolidated analysis-ready integrated h5ad.

Packages, into ONE object, everything computed for the B+C CD4 integration:
  X            : raw integer-like counts (float32), 17,165 shared HGNC genes
  layers[counts]: same raw counts (scVI/DE convention — explicit raw layer)
  obs          : harmonized metadata (atlas, subsource, donor, study, disease,
                 subset_l1/l2, sex, age, is_healthy) + per-cell disease-vs-healthy
                 log2 fold-enrichment columns (enr_<DISEASE> for all 20 diseases)
  obsm[X_scVI] : 30-dim study-batch-corrected scVI latent (the Stage-1 manifold)
  uns          : provenance (source atlases, gene space, methods, this script)

Alignment is by cell barcode (obs_names) across all three inputs — asserted, not
assumed. scANVI latent is NOT merged here: it was trained on a 405k subsample, so
it doesn't cover all 1.88M cells; it lives in cd4_BC_scanvi_latent.npz separately.

Inputs : data/integrated/cd4_BC_singlecell_v2.h5ad
         data/integrated/cd4_BC_scvi_latent.npz
         data/integrated/disease_enrichment_percell.parquet
Output : data/integrated/cd4_BC_integrated.h5ad
"""
import os, sys, json, datetime
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT  = os.path.join(REPO, "data", "integrated")
V2   = os.path.join(INT, "cd4_BC_singlecell_v2.h5ad")
NPZ  = os.path.join(INT, "cd4_BC_scvi_latent.npz")
PC   = os.path.join(INT, "disease_enrichment_percell.parquet")
OUT  = os.path.join(INT, "cd4_BC_integrated_10pct.h5ad")

SUBSAMPLE_FRAC = 0.10   # 10% stratified by (atlas, disease); SEED fixed for reproducibility
SEED = 0

def main():
    print("[20] loading v2 (full, into memory)", flush=True)
    A = ad.read_h5ad(V2)
    print(f"[20] {A.n_obs:,} cells x {A.n_vars:,} genes; X={A.X.dtype}", flush=True)

    # ---- 10% stratified subsample by (atlas, disease) ----
    if SUBSAMPLE_FRAC < 1.0:
        rng = np.random.default_rng(SEED)
        strata = (A.obs["atlas"].astype(str) + "|" + A.obs["disease"].astype(str)).values
        keep = []
        for s in np.unique(strata):
            si = np.where(strata == s)[0]
            take = max(1, int(round(len(si) * SUBSAMPLE_FRAC)))
            keep.append(rng.choice(si, take, replace=False) if take < len(si) else si)
        keep = np.sort(np.concatenate(keep))
        A = A[keep].copy()
        print(f"[20] SUBSAMPLE {SUBSAMPLE_FRAC:.0%}: {A.n_obs:,} cells "
              f"(stratified by atlas x disease)", flush=True)

    # ensure sparse CSR raw counts + explicit counts layer
    if not sp.issparse(A.X):
        A.X = sp.csr_matrix(A.X)
    A.layers["counts"] = A.X.copy()

    # ---- scVI latent, aligned by barcode ----
    d = np.load(NPZ, allow_pickle=True)
    scvi_idx = pd.Index(d["obs_index"].astype(str))
    obs_idx  = pd.Index(A.obs_names.astype(str))
    # scVI npz covers all cells; A may be a subset -> require subset ⊆ scVI, then reindex
    missing = obs_idx.difference(scvi_idx)
    assert len(missing) == 0, f"{len(missing)} cells missing from scVI npz"
    pos = pd.Series(np.arange(len(scvi_idx)), index=scvi_idx).reindex(obs_idx).values
    A.obsm["X_scVI"] = d["X_scVI"].astype(np.float32)[pos]
    print(f"[20] X_scVI merged: {A.obsm['X_scVI'].shape}", flush=True)

    # ---- per-cell enrichment, aligned by barcode ----
    pc = pd.read_parquet(PC)
    assert A.obs_names.isin(pc.index).all(), "some cells missing from enrichment parquet"
    pc = pc.reindex(A.obs_names)            # align to cell order (barcode index)
    enr_cols = [c for c in pc.columns if c.startswith("enr_")]
    assert len(enr_cols) == 20, f"expected 20 enr cols, got {len(enr_cols)}"
    # sanity: the row's own-disease enr should be populated for disease cells
    n_missing_align = pc[enr_cols].notna().any(axis=1).sum()
    for c in enr_cols:
        A.obs[c] = pc[c].values.astype(np.float32)
    print(f"[20] merged {len(enr_cols)} enrichment cols; rows with >=1 enr value: {n_missing_align:,}", flush=True)

    # ---- UMAP on X_scVI (baked into the object + exported for plotting) ----
    import scanpy as sc
    sc.settings.n_jobs = 8
    sc.pp.neighbors(A, use_rep="X_scVI", n_neighbors=15)
    sc.tl.umap(A, min_dist=0.3)
    print(f"[20] UMAP computed: {A.obsm['X_umap'].shape}", flush=True)
    umap_df = pd.DataFrame(A.obsm["X_umap"], columns=["UMAP1", "UMAP2"], index=A.obs_names)
    for col in ["atlas", "disease", "is_healthy", "subset_l1", "subset_l2"]:
        umap_df[col] = A.obs[col].astype(str).values
    umap_df.to_parquet(os.path.join(INT, "umap_integrated_10pct.parquet"))
    print("[20] wrote umap_integrated_10pct.parquet", flush=True)

    # ---- provenance ----
    A.uns["cell2network_integration"] = json.dumps({
        "atlases": {"B": "Inflammation landscape (Nat Med 2025, 10.1038/s41591-025-04126-3)",
                    "C": "Circulating CD4 landscape (Yasumizu, Cell Genom 2024, 10.1016/j.xgen.2023.100473)"},
        "n_cells": int(A.n_obs), "n_genes": int(A.n_vars),
        "gene_space": "shared approved HGNC symbols (dup symbols summed at harmonization)",
        "X": "raw integer-like counts (also in layers['counts'])",
        "obsm_X_scVI": "scVI n_latent=30, batch_key=study (17 study levels), all-disease",
        "obs_enr_cols": "per-cell log2 kNN fold-enrichment (disease-vs-healthy, k=100) for 20 diseases",
        "focus_disease": "MS", "scanvi_latent": "separate file cd4_BC_scanvi_latent.npz (405k subsample)",
        "subsample": f"{SUBSAMPLE_FRAC:.0%} stratified by atlas x disease, seed={SEED}" if SUBSAMPLE_FRAC < 1.0 else "full",
        "built": datetime.datetime.utcnow().isoformat() + "Z",
        "script": "20_build_integrated_h5ad.py",
    })

    # coerce obj obs cols to plain object for clean h5ad write
    for c in A.obs.columns:
        if A.obs[c].dtype == object or str(A.obs[c].dtype).startswith("string"):
            A.obs[c] = np.asarray(A.obs[c].astype(str), dtype=object)
    A.obs.index = pd.Index(np.asarray(A.obs.index.astype(str), dtype=object))

    print("[20] writing", OUT, flush=True)
    A.write_h5ad(OUT, compression="gzip")
    sz = os.path.getsize(OUT)
    print(f"[20] wrote {OUT} ({sz:,} B)", flush=True)
    print(f"[20] final: {A.n_obs:,} cells x {A.n_vars:,} genes | obsm={list(A.obsm)} | layers={list(A.layers)}", flush=True)
    print(f"[20] obs cols: {list(A.obs.columns)}", flush=True)
    print("[20] DONE")

if __name__ == "__main__":
    main()
