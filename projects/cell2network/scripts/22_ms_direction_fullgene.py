#!/usr/bin/env python3
"""22_ms_direction_fullgene.py — recompute the MS gene-direction over the FULL
17,165-gene space with a curated contamination filter.

Why: the earlier direction (disease_direction_MS.parquet) ran over the 2000-HVG
scVI subset, which over-selects high-variance ambient/contamination genes. Its top
loadings were hemoglobin (HBB/HBA2), platelet (PPBP/PF4), immunoglobulin (IGKC/IGHA1)
and XIST — cohort-composition/ambient artifacts, not CD4 biology. This poisons the
Stage-2 reversal ranking. Here we:
  1) score EVERY gene: Spearman rho of log-norm expression vs per-cell enr_MS,
     computed PER ATLAS (B, C) over MS + healthy cells;
  2) replication filter: concordant sign across B & C, |rho| > RHO_MIN in both;
  3) contamination filter: drop hemoglobin, platelet, mito (MT-), ribosomal
     (RPL/RPS), immunoglobulin (IGH/IGK/IGL), and sex genes (XIST + Y-linked).

Per-cell enr_MS is read from the enrichment parquet (already computed, kNN k=100).
Healthy cells are subsampled (MAX_HEALTHY per atlas) for tractable ranking.

Inputs : data/integrated/cd4_BC_singlecell_v2.h5ad
         data/integrated/disease_enrichment_percell.parquet   (enr_MS column)
Output : results/disease_direction_MS_full.parquet
         data/integrated/ms_direction_fullgene_top.tsv        (top up/down for QC)
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT  = os.path.join(REPO, "data", "integrated")
V2   = os.path.join(INT, "cd4_BC_singlecell_v2.h5ad")
PC   = os.path.join(INT, "disease_enrichment_percell.parquet")
RES  = os.path.join(REPO, "results")
OUT  = os.path.join(RES, "disease_direction_MS_full.parquet")
QC   = os.path.join(INT, "ms_direction_fullgene_top.tsv")

RHO_MIN = 0.05
MAX_HEALTHY = 40000
SEED = 0

def is_contamination(g):
    g = str(g)
    if g in ("XIST",): return True
    if g in ("RPS4Y1","RPS4Y2","DDX3Y","EIF1AY","UTY","KDM5D","USP9Y","NLGN4Y","TXLNGY","ZFY","PRKY","TMSB4Y","UTX"): return True
    if g.startswith(("HBA","HBB","HBD","HBG","HBM","HBQ")): return True      # hemoglobin
    if g in ("PPBP","PF4","PPBP","GP9","ITGA2B","TUBB1","CLU","NRGN","GNG11","CAVIN2","PF4V1"): return True  # platelet
    if g.startswith("MT-"): return True                                     # mitochondrial
    if g.startswith(("RPL","RPS")) and not g.startswith("RPSA"): return True # ribosomal (keep RPSA=laminin R)
    if g.startswith(("IGH","IGK","IGL")) and g not in ("IGF1R",): return True # immunoglobulin
    if g.startswith("MTRNR"): return True                                   # mito rRNA pseudogenes (MTRNR2L*)
    return False

def spearman_vs_score(X, score, gene_names):
    """Spearman rho of each gene (cols of X) vs score. X: cells x genes (sparse ok)."""
    # rank score once
    s_rank = pd.Series(score).rank().values
    s_rank = s_rank - s_rank.mean()
    s_den = np.sqrt((s_rank**2).sum())
    Xd = np.asarray(X.todense()) if sp.issparse(X) else np.asarray(X)
    # rank each gene column (average ranks); vectorized via argsort twice would tie-break wrong,
    # so use pandas rank per column in chunks for correctness on ties
    rho = np.zeros(Xd.shape[1], dtype=np.float32)
    CH = 2000
    for i in range(0, Xd.shape[1], CH):
        block = pd.DataFrame(Xd[:, i:i+CH]).rank().values  # average-rank ties
        block = block - block.mean(0, keepdims=True)
        num = (block * s_rank[:, None]).sum(0)
        den = np.sqrt((block**2).sum(0)) * s_den + 1e-12
        rho[i:i+CH] = num / den
    return pd.Series(rho, index=gene_names)

def main():
    rng = np.random.default_rng(SEED)
    print("[22] loading enrichment parquet (enr_MS)", flush=True)
    pc = pd.read_parquet(PC, columns=["disease", "atlas", "enr_MS"])
    print("[22] loading v2 (backed)", flush=True)
    A = ad.read_h5ad(V2, backed="r")
    genes = pd.Index(A.var_names)
    obs = A.obs
    # align enr_MS to A cell order
    pc = pc.reindex(A.obs_names)

    rhos = {}
    for atl in ["B", "C"]:
        mMS = np.where((obs["atlas"].values == atl) & (obs["disease"].values == "MS"))[0]
        mHC = np.where((obs["atlas"].values == atl) & (obs["is_healthy"].values == True))[0]
        if len(mMS) < 50 or len(mHC) < 50:
            print(f"[22]   atlas {atl}: MS={len(mMS)} HC={len(mHC)} -> skip", flush=True); continue
        if len(mHC) > MAX_HEALTHY:
            mHC = rng.choice(mHC, MAX_HEALTHY, replace=False)
        idx = np.sort(np.concatenate([mMS, mHC]))
        sub = A[idx].to_memory()
        X = sub.X.astype(np.float32)
        # library-size normalise (full transcriptome) then log1p
        lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1.0
        Xn = X.multiply(1e4 / lib[:, None]).tocsr(); Xn.data = np.log1p(Xn.data)
        score = pc["enr_MS"].values[idx].astype(np.float32)
        ok = np.isfinite(score)
        rho = spearman_vs_score(Xn[ok], score[ok], genes)
        rhos[atl] = rho
        print(f"[22]   atlas {atl}: MS={len(mMS)} HC={len(mHC)} scored {len(rho)} genes", flush=True)

    df = pd.DataFrame({f"rho_{a}": rhos[a] for a in rhos})
    if "rho_B" in df and "rho_C" in df:
        concord = np.sign(df["rho_B"]) == np.sign(df["rho_C"])
        strong  = (df["rho_B"].abs() > RHO_MIN) & (df["rho_C"].abs() > RHO_MIN)
        df["replicated"] = concord & strong
        df["rho_mean"] = df[["rho_B", "rho_C"]].mean(1)
    else:
        only = [c for c in df.columns if c.startswith("rho_")][0]
        df["replicated"] = df[only].abs() > RHO_MIN
        df["rho_mean"] = df[only]
    df["gene"] = df.index
    df["is_contamination"] = df["gene"].map(is_contamination)
    # clean = replicated AND not contamination
    df["clean_direction"] = df["replicated"] & ~df["is_contamination"]
    df = df[["gene", "rho_B", "rho_C", "rho_mean", "replicated", "is_contamination", "clean_direction"]] \
         if "rho_C" in [c for c in df.columns] else df

    os.makedirs(RES, exist_ok=True)
    df.to_parquet(OUT)
    n_rep = int(df["replicated"].sum()); n_clean = int(df["clean_direction"].sum())
    n_contam_dropped = int((df["replicated"] & df["is_contamination"]).sum())
    print(f"[22] replicated={n_rep}, contamination_dropped={n_contam_dropped}, clean={n_clean}", flush=True)

    clean = df[df["clean_direction"]].sort_values("rho_mean", ascending=False)
    top = pd.concat([clean.head(30).assign(dir="UP"), clean.tail(30).assign(dir="DOWN")])
    top.to_csv(QC, sep="\t", index=False)
    print("[22] TOP UP (clean):", list(clean.head(15)["gene"]), flush=True)
    print("[22] TOP DOWN (clean):", list(clean.tail(15)["gene"]), flush=True)
    print("[22] DONE")

if __name__ == "__main__":
    main()
