#!/usr/bin/env python3
"""17_umap_BC.py — UMAP of the integrated B+C CD4 atlas on the scVI latent space.

Colour panels:
  1) atlas (B vs C)                        — integration mix check
  2) disease                               — where each disease sits
  3) Yasumizu cluster_L1 (atlas C only)    — CD4 subset structure (Tnaive/Tcm/Tem/Treg/Temra)
  4) Yasumizu cluster_L2 (atlas C only)    — fine CD4 states (Th0/Th1/Th17/Tfh/Tph/Treg...)

Atlas C (103,153 cells) carries the Yasumizu annotations (subset_l1/subset_l2);
atlas B has its own vocabulary (Level1/Level2). To keep the embedding legible and
fast we take ALL atlas-C cells + a random subsample of atlas B.

Input : data/integrated/cd4_BC_scvi.h5ad  (obsm['X_scVI'])
Output: data/integrated/umap_BC_coords.parquet  (cell, atlas, disease, subset_l1, subset_l2, UMAP1, UMAP2)
        data/integrated/umap_BC.png             (4-panel figure)
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, scanpy as sc

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT  = os.path.join(REPO, "data", "integrated")
IN   = os.path.join(INT, "cd4_BC_scvi.h5ad")
COORDS = os.path.join(INT, "umap_BC_coords.parquet")

B_SUBSAMPLE = 150000
SEED = 0

def main():
    sc.settings.n_jobs = min(32, os.cpu_count() or 8)
    print(f"[17] loading {os.path.basename(IN)}; n_jobs={sc.settings.n_jobs}")
    adata = sc.read_h5ad(IN)
    print(f"[17] {adata.n_obs:,} cells; X_scVI={'X_scVI' in adata.obsm}")

    atlas = adata.obs["atlas"].astype(str).values
    rng = np.random.default_rng(SEED)
    cidx = np.where(atlas == "C")[0]
    bidx = np.where(atlas == "B")[0]
    if len(bidx) > B_SUBSAMPLE:
        bidx = rng.choice(bidx, B_SUBSAMPLE, replace=False)
    keep = np.sort(np.concatenate([cidx, bidx]))
    sub = adata[keep].copy()
    del adata
    print(f"[17] subsampled to {sub.n_obs:,} cells (all C={len(cidx):,} + B={len(bidx):,})")

    sc.pp.neighbors(sub, use_rep="X_scVI", n_neighbors=15)
    sc.tl.umap(sub, min_dist=0.3)
    xy = sub.obsm["X_umap"]
    df = pd.DataFrame({
        "cell": sub.obs_names,
        "atlas": sub.obs["atlas"].astype(str).values,
        "disease": sub.obs["disease"].astype(str).values,
        "subset_l1": sub.obs["subset_l1"].astype(str).values,
        "subset_l2": sub.obs["subset_l2"].astype(str).values,
        "UMAP1": xy[:, 0], "UMAP2": xy[:, 1],
    })
    df.to_parquet(COORDS)
    print(f"[17] wrote {COORDS} ({os.path.getsize(COORDS):,} B), {len(df):,} cells")
    # quick counts for the annotation panels
    c_only = df[df.atlas == "C"]
    print("[17] atlasC cluster_L1:\n", c_only["subset_l1"].value_counts().to_string())
    print("[17] DONE")

if __name__ == "__main__":
    main()
