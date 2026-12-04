#!/usr/bin/env python3
"""19_scanvi_integrate.py — scANVI re-integration of the B+C CD4 atlas.

Motivation: plain scVI (batch_key=study) left residual atlas-C-specific structure.
scANVI adds (a) label supervision from the Yasumizu CD4 annotations (atlas C) to
anchor shared cell states across atlases, and (b) donor + atlas as categorical
covariates for stronger batch removal — per user request.

Guard against over-correction: donor is near-collinear with disease for the small
MS cohorts (B=5 donors, C=4). After training we CHECK that MS-vs-healthy is still
separable in the new latent space via a 3-fold cross-validated logistic-regression
AUC (MS vs healthy, per atlas); if it collapses we would back off donor. That check
is written to scanvi_validity.tsv.

Labels: subset_l1 (Yasumizu cluster_L1) on atlas C; "Unknown" on atlas B ->
scANVI transfers them onto B (obs['pred_subset_l1']).

batch_key = study (technical batch, as before)
categorical_covariate_keys = [donor, atlas]
Raw counts required -> stashed in layers['counts'].

Input : data/integrated/cd4_BC_singlecell_v2.h5ad   (raw counts, HGNC var)
Output: data/integrated/cd4_BC_scanvi.h5ad          (obsm X_scVI2 + X_scANVI, pred labels)
        data/integrated/cd4_BC_scanvi_latent.npz     (slim latent + obs)
        data/integrated/scanvi_validity.tsv          (MS-signal survival check)
        scanvi_model/
"""
import os, sys, json
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")   # freest H100
import numpy as np, pandas as pd, scanpy as sc, scvi, anndata as ad

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT  = os.path.join(REPO, "data", "integrated")
IN   = os.path.join(INT, "cd4_BC_singlecell_v2.h5ad")
OUT_H5 = os.path.join(INT, "cd4_BC_scanvi.h5ad")
OUT_NPZ= os.path.join(INT, "cd4_BC_scanvi_latent.npz")
VALID  = os.path.join(INT, "scanvi_validity.tsv")
MODELD = os.path.join(REPO, "scanvi_model")

N_LATENT = 30
N_HVG = 2000
SCVI_EPOCHS = 20      # subsample run: far fewer cells, so more epochs are cheap; early-stopping trips as ELBO plateaus
SCANVI_EPOCHS = 15

def main():
    scvi.settings.seed = 0
    print(f"[19] loading {os.path.basename(IN)}", flush=True)
    adata = sc.read_h5ad(IN)
    print(f"[19] {adata.n_obs:,} cells x {adata.n_vars:,} genes", flush=True)

    # ---- stratified subsample for a fast look: all atlas C + balanced atlas B ----
    N_B_SUB = 300000
    rng0 = np.random.default_rng(0)
    at = adata.obs["atlas"].astype(str).values
    cidx = np.where(at == "C")[0]
    bidx = np.where(at == "B")[0]
    # stratify B draw by disease so MS/healthy/etc. stay represented
    bdis = adata.obs["disease"].astype(str).values[bidx]
    keepB = []
    for d in np.unique(bdis):
        di = bidx[bdis == d]
        take = min(len(di), max(2000, int(round(N_B_SUB * len(di) / len(bidx)))))
        keepB.append(rng0.choice(di, take, replace=False) if len(di) > take else di)
    keepB = np.concatenate(keepB)
    keep = np.sort(np.concatenate([cidx, keepB]))
    adata = adata[keep].copy()
    print(f"[19] SUBSAMPLE: {adata.n_obs:,} cells (all C={len(cidx):,} + B={len(keepB):,})", flush=True)

    adata.layers["counts"] = adata.X.copy()   # raw counts preserved

    # labels: Yasumizu cluster_L1 on C, Unknown on B
    lab = adata.obs["subset_l1"].astype(str).values.copy()
    lab[adata.obs["atlas"].values == "B"] = "Unknown"
    lab[pd.isna(adata.obs["subset_l1"])] = "Unknown"
    lab[np.isin(lab, ["nan", "None", "<NA>"])] = "Unknown"
    adata.obs["scanvi_labels"] = pd.Categorical(lab)
    print(f"[19] label counts:\n{adata.obs['scanvi_labels'].value_counts().to_string()}", flush=True)

    # donor covariate must be string, no NaN
    adata.obs["donor"] = adata.obs["donor"].astype(str).fillna("NA")
    adata.obs["atlas"] = adata.obs["atlas"].astype(str)
    adata.obs["study"] = adata.obs["study"].astype(str)

    # HVG on lognorm (for gene selection only); model uses raw counts layer
    adata.layers["_lognorm"] = adata.X.copy()
    sc.pp.normalize_total(adata, layer="_lognorm", target_sum=1e4)
    tmp = ad.AnnData(adata.layers["_lognorm"], obs=adata.obs, var=adata.var)
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, n_top_genes=N_HVG, batch_key="study")
    hvg = tmp.var_names[tmp.var["highly_variable"]].tolist()
    del tmp, adata.layers["_lognorm"]
    adata = adata[:, hvg].copy()
    print(f"[19] HVG subset: {adata.n_vars} genes", flush=True)

    # ---- scVI with donor + atlas covariates ----
    scvi.model.SCVI.setup_anndata(
        adata, layer="counts", batch_key="study",
        categorical_covariate_keys=["donor", "atlas"],
    )
    print("[19] training scVI (donor+atlas covariates)", flush=True)
    m = scvi.model.SCVI(adata, n_latent=N_LATENT)
    m.train(max_epochs=SCVI_EPOCHS, early_stopping=True, early_stopping_patience=5,
            accelerator="gpu", devices=1, datasplitter_kwargs={"drop_last": True})
    adata.obsm["X_scVI2"] = m.get_latent_representation()

    # ---- scANVI: label transfer + supervised integration ----
    print("[19] training scANVI", flush=True)
    lvae = scvi.model.SCANVI.from_scvi_model(m, labels_key="scanvi_labels",
                                             unlabeled_category="Unknown")
    # drop_last avoids a size-1 final minibatch crashing batchnorm
    # ("Expected more than 1 value per channel ... input size [1, 128]")
    lvae.train(max_epochs=SCANVI_EPOCHS, n_samples_per_label=100,
               accelerator="gpu", devices=1,
               datasplitter_kwargs={"drop_last": True})
    adata.obsm["X_scANVI"] = lvae.get_latent_representation()
    adata.obs["pred_subset_l1"] = lvae.predict()
    lvae.save(MODELD, overwrite=True)

    # ---- validity check: does MS-vs-healthy survive in X_scANVI? ----
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    rows = []
    for rep in ["X_scANVI", "X_scVI2"]:
        Z = adata.obsm[rep]
        for atl in ["B", "C"]:
            m_ms = (adata.obs["atlas"].values == atl) & (adata.obs["disease"].values == "MS")
            m_hc = (adata.obs["atlas"].values == atl) & (adata.obs["is_healthy"].values == True)
            idx = np.where(m_ms | m_hc)[0]
            if m_ms.sum() < 50 or m_hc.sum() < 50:
                continue
            rng = np.random.default_rng(0)
            if len(idx) > 30000:
                idx = rng.choice(idx, 30000, replace=False)
            y = m_ms[idx].astype(int)
            auc = cross_val_score(LogisticRegression(max_iter=500), Z[idx], y,
                                  cv=3, scoring="roc_auc").mean()
            rows.append((rep, atl, int(m_ms.sum()), int(m_hc.sum()), round(float(auc), 4)))
            print(f"[19] MS-vs-HC AUC [{rep}, atlas {atl}]: {auc:.4f}", flush=True)
    vdf = pd.DataFrame(rows, columns=["latent", "atlas", "n_MS", "n_HC", "ms_vs_hc_auc"])
    vdf.to_csv(VALID, sep="\t", index=False)

    # ---- UMAP on both latent spaces for the comparison figure ----
    for rep, key in [("X_scANVI", "umap_scanvi"), ("X_scVI2", "umap_scvi2")]:
        sc.pp.neighbors(adata, use_rep=rep, n_neighbors=15, key_added=key)
        sc.tl.umap(adata, neighbors_key=key)
        adata.obsm[key] = adata.obsm["X_umap"].copy()
    print("[19] UMAPs computed on X_scANVI and X_scVI2", flush=True)

    # ---- save ---- (coerce any pyarrow-backed obj cols to plain object for h5ad)
    for c_ in adata.obs.columns:
        if adata.obs[c_].dtype == object or str(adata.obs[c_].dtype).startswith("string"):
            adata.obs[c_] = np.asarray(adata.obs[c_].astype(str), dtype=object)
    adata.obs.index = pd.Index(np.asarray(adata.obs.index.astype(str), dtype=object))
    adata.write_h5ad(OUT_H5)
    np.savez_compressed(
        OUT_NPZ,
        X_scANVI=adata.obsm["X_scANVI"].astype(np.float32),
        X_scVI2=adata.obsm["X_scVI2"].astype(np.float32),
        umap_scanvi=adata.obsm["umap_scanvi"].astype(np.float32),
        umap_scvi2=adata.obsm["umap_scvi2"].astype(np.float32),
        cell=adata.obs_names.values.astype(str),
        atlas=adata.obs["atlas"].values.astype(str),
        disease=adata.obs["disease"].values.astype(str),
        pred_subset_l1=adata.obs["pred_subset_l1"].values.astype(str),
        subset_l1=adata.obs["subset_l1"].astype(str).values,
    )
    print(f"[19] wrote {OUT_H5} and {OUT_NPZ}", flush=True)
    print("[19] validity:\n", vdf.to_string(index=False), flush=True)
    print("[19] DONE")

if __name__ == "__main__":
    main()
