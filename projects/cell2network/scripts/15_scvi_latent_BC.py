#!/usr/bin/env python3
"""15_scvi_latent_BC.py — batch-corrected scVI latent space on the integrated
B+C single-cell CD4 atlas (ALL diseases), for downstream disease-vs-healthy
neighborhood enrichment (script 16).

Design choices:
  * Train on the FULL object (all diseases), per user: enrichment will be
    computed for every disease vs healthy on this one shared manifold.
  * batch_key = TECHNICAL batch (studyID for atlas B, 'atlasC' for atlas C),
    NOT donor. Disease status is a donor-level attribute; batching by donor
    would let scVI absorb the disease signal into "batch". Study/cohort batch
    removes platform effects while preserving donor+disease variation.
  * Raw integer counts -> scVI NB likelihood (layer='counts').
  * GPU pinned by caller via CUDA_VISIBLE_DEVICES (use the free H100).

Output:
  data/integrated/cd4_BC_scvi.h5ad     full object + obsm['X_scVI'] (+ HVG subset)
  data/integrated/cd4_BC_scvi_latent.npz  slim: X_scVI + key obs cols (cheap for 16)
  data/integrated/scvi_model/          trained model
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
import scanpy as sc
import scvi

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT  = os.path.join(REPO, "data", "integrated")
IN   = os.path.join(INT, "cd4_BC_singlecell_v2.h5ad")
OUT  = os.path.join(INT, "cd4_BC_scvi.h5ad")
NPZ  = os.path.join(INT, "cd4_BC_scvi_latent.npz")
MODEL= os.path.join(INT, "scvi_model")

N_HVG    = 2000
N_LATENT = 30
MAX_EPOCHS = 100

def main():
    if os.path.exists(NPZ):
        print(f"[15] latent exists ({NPZ}) -> SKIP"); return
    print(f"[15] scvi {scvi.__version__}; loading {os.path.basename(IN)}")
    adata = sc.read_h5ad(IN)
    print(f"[15] loaded {adata.n_obs:,} cells x {adata.n_vars:,} genes")

    # raw counts must be intact for scVI
    if "counts" not in adata.layers:
        adata.layers["counts"] = adata.X.copy()

    # technical batch: study (studyID within atlas B, 'atlasC_yasumizu' for C).
    # Batching by study (not donor) removes platform effects while preserving the
    # donor+disease variation the enrichment depends on. The healthy manifold
    # spans 12 studies in atlas B, so study-level correction is essential here.
    if "study" in adata.obs:
        batch = adata.obs["study"].astype(str)
        batch = batch.where(~batch.isin(["nan", "<NA>", "None", ""]),
                            other="atlas" + adata.obs["atlas"].astype(str))
    else:
        batch = "atlas" + adata.obs["atlas"].astype(str)
    adata.obs["scvi_batch"] = pd.Categorical(batch)
    print(f"[15] scvi_batch levels: {adata.obs['scvi_batch'].nunique()}")
    print(adata.obs["scvi_batch"].value_counts().head(30).to_string())

    # HVG on log-normalized copy of X; select, then subset (counts layer rides along)
    adata.X = adata.layers["counts"].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, batch_key="scvi_batch",
                                flavor="seurat", subset=True)
    print(f"[15] HVG subset -> {adata.n_vars} genes")

    scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="scvi_batch")
    model = scvi.model.SCVI(adata, n_latent=N_LATENT)
    print(f"[15] training scVI n_latent={N_LATENT} max_epochs={MAX_EPOCHS} on GPU "
          f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','?')})")
    model.train(max_epochs=MAX_EPOCHS, early_stopping=True,
                accelerator="gpu", devices=1, batch_size=1024)

    adata.obsm["X_scVI"] = model.get_latent_representation()
    print(f"[15] X_scVI shape {adata.obsm['X_scVI'].shape}")

    # write slim npz for the (CPU) enrichment step
    obs_cols = ["atlas", "subsource", "donor", "disease", "is_healthy",
                "subset_l1", "subset_l2", "scvi_batch"]
    obs_cols = [c for c in obs_cols if c in adata.obs.columns]
    np.savez_compressed(
        NPZ,
        X_scVI=adata.obsm["X_scVI"].astype(np.float32),
        obs_index=np.asarray(adata.obs_names, dtype=object),
        **{c: np.asarray(adata.obs[c].astype(str), dtype=object) for c in obs_cols},
    )
    print(f"[15] wrote {NPZ} ({os.path.getsize(NPZ):,} B)")

    # full object with latent (for later gene-direction step; keeps counts+HVG)
    from anndata import AnnData
    for c in adata.obs.columns:
        if adata.obs[c].dtype == object:
            adata.obs[c] = pd.Index(np.asarray(adata.obs[c], dtype=object))
    adata.write_h5ad(OUT, compression="gzip")
    print(f"[15] wrote {OUT} ({os.path.getsize(OUT):,} B)")
    model.save(MODEL, overwrite=True)
    print(f"[15] saved model -> {MODEL}")
    print("[15] DONE")

if __name__ == "__main__":
    main()
