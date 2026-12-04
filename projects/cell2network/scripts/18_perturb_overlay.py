#!/usr/bin/env python3
"""18_perturb_overlay.py — overlay CRISPRi knockdowns onto the patient CD4 manifold.

Semantics (important): patient cells are expression STATES; knockdowns are effect
DIRECTIONS (log_fc). We do NOT co-embed them as equal points. Instead:

  1) MS disease direction d_MS[g]  = replicated (mean_MS - mean_healthy) over shared
     genes, computed per atlas (B, C) on normalised log-expression, kept where the
     sign is concordant across atlases (the same replication logic as Stage 1).
     [This is a fast mean-difference direction; the kNN fold-enrichment refines it.]

  2) reversal_score(KD, context) = -pearson( log_fc[KD,context, G], d_MS[G] ).
     Positive => the knockdown's transcriptional effect OPPOSES the MS shift
     (a candidate MS-reversing perturbation).

  3) Overlay placement: each KD-context signature is placed on the existing patient
     UMAP at the location its effect most resembles — the centroid of the TOP_MATCH
     patient cells whose centred expression best cosine-aligns with the KD's log_fc
     over shared genes. So a KD sits where cells already look like its effect.

Colour each KD by its MS reversal score; patient cells are grey background.

Inputs : data/integrated/cd4_BC_singlecell_v2.h5ad   (raw counts, HGNC var, all genes)
         data/perturb_atlas/GWCD4i.DE_stats.h5ad      (log_fc, Ensembl var)
         data/integrated/umap_BC_coords.parquet       (cell -> UMAP1/2)
         id_map.tsv                                    (hgnc_symbol, ensembl, uniprot)
Outputs: data/integrated/perturb_reversal_MS.parquet  (KD, context, reversal_score, umap x/y, meta)
         data/integrated/perturb_overlay_MS.png        (overlay figure)
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
import scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT  = os.path.join(REPO, "data", "integrated")
V2   = os.path.join(INT, "cd4_BC_singlecell_v2.h5ad")
PERT = os.path.join(REPO, "data", "perturb_atlas", "GWCD4i.DE_stats.h5ad")
UMAP = os.path.join(INT, "umap_BC_coords.parquet")
IDMAP= os.path.join(REPO, "id_map.tsv")
OUT_TSV = os.path.join(INT, "perturb_reversal_MS.parquet")

N_HEALTHY_DIR = 40000    # healthy cells per atlas for the direction
N_MATCH_CELLS = 15000    # patient cells used as the placement backdrop
TOP_MATCH     = 25        # KD placed at centroid of its top-N aligned cells
MIN_DE        = 10        # only overlay KDs with >= this many DE genes (real effect)

def lognorm_mean(adata_sub, genes_idx):
    """mean over cells of normalised log1p expression, restricted to genes_idx.
    Library size uses the FULL transcriptome, then we subset to genes_idx."""
    Xfull = adata_sub.X.astype(np.float32)
    lib = np.asarray(Xfull.sum(1)).ravel(); lib[lib == 0] = 1.0
    Xn = Xfull.multiply(1e4 / lib[:, None]).tocsr()
    Xn.data = np.log1p(Xn.data)
    return np.asarray(Xn[:, genes_idx].mean(0)).ravel()

def main():
    sc.settings.n_jobs = 16
    print("[18] loading id_map", flush=True)
    idm = pd.read_csv(IDMAP, sep="\t")
    ens2sym = dict(zip(idm["ensembl"], idm["hgnc_symbol"]))

    print("[18] loading perturb DE (backed)", flush=True)
    P = ad.read_h5ad(PERT)  # full load: log_fc layer needed
    P_sym = np.array([ens2sym.get(e, None) for e in P.var_names])
    keep_v = P_sym != None
    print(f"[18] perturb genes mapped to HGNC: {keep_v.sum()}/{P.n_vars}", flush=True)

    print("[18] loading integrated expression v2 (backed)", flush=True)
    A = ad.read_h5ad(V2, backed="r")
    a_genes = pd.Index(A.var_names)

    # shared genes between perturb downstream and patient expression
    p_syms = pd.Index(P_sym[keep_v])
    shared = a_genes.intersection(p_syms.unique())
    print(f"[18] shared genes: {len(shared)}", flush=True)

    # perturb log_fc matrix over shared genes (collapse dup HGNC by mean)
    pv_idx = {g: [] for g in shared}
    for j, s in enumerate(P_sym):
        if s in pv_idx:
            pv_idx[s].append(j)
    logfc = P.layers["log_fc"]
    logfc = np.asarray(logfc.todense()) if sp.issparse(logfc) else np.asarray(logfc)
    S = np.zeros((P.n_obs, len(shared)), dtype=np.float32)
    for k, g in enumerate(shared):
        cols = pv_idx[g]
        S[:, k] = logfc[:, cols].mean(1) if len(cols) > 1 else logfc[:, cols[0]]
    print(f"[18] perturb signature matrix S={S.shape}", flush=True)

    # ---- MS direction: replicated mean(MS)-mean(healthy) per atlas ----
    obs = A.obs
    a_shared_idx = a_genes.get_indexer(shared)
    rng = np.random.default_rng(0)
    dirs = {}
    for atl in ["B", "C"]:
        mMS = np.where((obs["atlas"].values == atl) & (obs["disease"].values == "MS"))[0]
        mHC = np.where((obs["atlas"].values == atl) & (obs["is_healthy"].values == True))[0]
        if len(mMS) < 50 or len(mHC) < 50:
            print(f"[18]   atlas {atl}: MS={len(mMS)} HC={len(mHC)} -> skip"); continue
        if len(mHC) > N_HEALTHY_DIR:
            mHC = rng.choice(mHC, N_HEALTHY_DIR, replace=False)
        muMS = lognorm_mean(A[np.sort(mMS)].to_memory(), a_shared_idx)
        muHC = lognorm_mean(A[np.sort(mHC)].to_memory(), a_shared_idx)
        dirs[atl] = muMS - muHC
        print(f"[18]   atlas {atl}: MS={len(mMS)} HC={len(mHC)} direction computed", flush=True)

    if "B" in dirs and "C" in dirs:
        dB, dC = dirs["B"], dirs["C"]
        concord = np.sign(dB) == np.sign(dC)
        d_MS = np.where(concord, (dB + dC) / 2.0, 0.0)  # zero-out non-replicated genes
        print(f"[18] MS direction replicated genes: {int(concord.sum())}/{len(shared)}", flush=True)
    else:
        only = list(dirs)[0]; d_MS = dirs[only]
        print(f"[18] MS direction from atlas {only} only", flush=True)

    # ---- reversal score per KD-context ----
    d = d_MS.astype(np.float32)
    dn = d - d.mean()
    dstd = dn.std() + 1e-9
    Sc = S - S.mean(1, keepdims=True)
    Sstd = Sc.std(1) + 1e-9
    rev = -(Sc @ dn) / (Sstd * dstd * len(d))   # -pearson
    P.obs["reversal_score_MS"] = rev

    # ---- placement: match KDs to patient cells over shared genes ----
    um = pd.read_parquet(UMAP)
    um = um.set_index("cell")
    # take up to N_MATCH_CELLS umap cells, load their expression over shared genes
    cells = um.index.values
    if len(cells) > N_MATCH_CELLS:
        sub = rng.choice(len(cells), N_MATCH_CELLS, replace=False)
        cells = cells[sub]
    aidx = A.obs_names.get_indexer(cells)
    ok = aidx >= 0
    cells, aidx = cells[ok], aidx[ok]
    Acells = A[np.sort(aidx)].to_memory()
    order = np.argsort(aidx)
    cell_names = A.obs_names[np.sort(aidx)].values
    Xc = Acells[:, a_shared_idx].X.astype(np.float32)
    lib = np.asarray(Xc.sum(1)).ravel(); lib[lib == 0] = 1
    Xc = Xc.multiply(1e4 / lib[:, None]).tocsr(); Xc.data = np.log1p(Xc.data)
    Xc = np.asarray(Xc.todense())
    Xc -= Xc.mean(0, keepdims=True)            # centre per gene
    Xc_n = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
    Sn = Sc / (np.linalg.norm(Sc, axis=1, keepdims=True) + 1e-9)
    print(f"[18] matching {Sn.shape[0]} KDs to {Xc_n.shape[0]} cells", flush=True)

    # only place KDs with a real effect
    nDE = pd.to_numeric(P.obs["n_total_de_genes"], errors="coerce").fillna(0).values
    place = np.where(nDE >= MIN_DE)[0]
    umc = um.loc[cell_names, ["UMAP1", "UMAP2"]].values
    xy = np.full((P.n_obs, 2), np.nan)
    B = 2000
    for i in range(0, len(place), B):
        chunk = place[i:i+B]
        cos = Sn[chunk] @ Xc_n.T                # (b, ncells)
        top = np.argpartition(-cos, TOP_MATCH, axis=1)[:, :TOP_MATCH]
        for r, ci in enumerate(chunk):
            xy[ci] = umc[top[r]].mean(0)
    P.obs["umap_x"], P.obs["umap_y"] = xy[:, 0], xy[:, 1]
    print(f"[18] placed {np.isfinite(xy[:,0]).sum()} KD-context signatures", flush=True)

    out = P.obs[["target_contrast_gene_name", "culture_condition", "reversal_score_MS",
                 "n_total_de_genes", "ontarget_significant", "umap_x", "umap_y"]].copy()
    out.columns = ["kd_gene", "context", "reversal_score_MS", "n_de_genes",
                   "ontarget_sig", "umap_x", "umap_y"]
    out.to_parquet(OUT_TSV)
    print(f"[18] wrote {OUT_TSV} ({len(out)} rows)", flush=True)
    top = out.dropna(subset=["umap_x"]).sort_values("reversal_score_MS", ascending=False).head(15)
    print("[18] top reversing KDs:\n", top[["kd_gene","context","reversal_score_MS","n_de_genes"]].to_string(index=False))
    print("[18] DONE")

if __name__ == "__main__":
    main()
