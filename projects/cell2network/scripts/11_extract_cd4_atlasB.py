#!/usr/bin/env python3
"""11_extract_cd4_atlasB.py — extract CD4 T cells from atlas B at SINGLE-CELL
resolution (no pseudobulk).

Atlas B = Inflammation PBMC landscape (Nat Med 2025). The main atlas is
4,918,140 cells x 22,838 genes; the validation cohort is 849,922 x 22,838.
Both carry a curated `Level1` annotation where CD4 T cells are two clean
categories:
    T_CD4_Naive      (naive CD4)
    T_CD4_NonNaive   (memory/effector: T_CD4_CM, _CM_ribo, _EM, _EMRA, _eff,
                      Th0, Th1, Th2, Tregs, Tregs_activated  -> Level2)

We keep every CD4 cell as its own row (single-cell), preserving:
  - raw integer counts in X (the h5ad X is int16 raw counts)
  - Level1 / Level2 subset labels
  - disease / donor / timepoint metadata joined from the sample metadata CSV
    (join key = sampleID; the CSV has disease, diseaseStatus, patientID,
     timepoint_replicate, treatmentStatus, therapyResponse, sex, age, ...)
  - genes harmonized to HGNC symbols via the h5ad's own var['symbol']
    (Ensembl -> symbol), cross-checked against id_map.tsv

Output (single-cell, NOT pseudobulk):
  data/atlases/atlasB_natmed/cd4/atlasB_<cohort>_CD4.h5ad
with obs columns: sampleID, patientID, disease, diseaseStatus, timepoint,
treatmentStatus, therapyResponse, sex, age, Level1, Level2, cohort.

Memory: subset is done in backed mode then loaded; ~1.5M CD4 cells x 22,838
genes sparse is a few GB — fine on this box (3 TB RAM). We still convert X to
CSR float32 sparse to keep it compact.
"""
import sys, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BDIR = os.path.join(REPO, "data", "atlases", "atlasB_natmed")
OUT  = os.path.join(BDIR, "cd4")
os.makedirs(OUT, exist_ok=True)
ID_MAP = os.path.join(REPO, "id_map.tsv")

CD4_LEVEL1 = {"T_CD4_Naive", "T_CD4_NonNaive"}

COHORTS = {
    "main":       "INFLAMMATION_ATLAS_main_afterQC.h5ad",
    "validation": "INFLAMMATION_ATLAS_validation_afterQC.h5ad",
}
META_CSV = os.path.join(BDIR, "INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv")

def load_meta():
    m = pd.read_csv(META_CSV, index_col=0)
    # index the metadata by sampleID for a fast join
    key = "sampleID" if "sampleID" in m.columns else m.columns[0]
    m = m.set_index(key)
    return m

def harmonize_var(a):
    """Return a var frame with an 'hgnc_symbol' column and a boolean mask of
    genes that map to an approved HGNC symbol present in id_map.tsv."""
    idmap = pd.read_csv(ID_MAP, sep="\t")
    approved = set(idmap["hgnc_symbol"].astype(str))
    sym = a.var["symbol"].astype(str) if "symbol" in a.var.columns else pd.Series(a.var_names, index=a.var_names)
    a.var["hgnc_symbol"] = sym.values
    a.var["approved"] = sym.isin(approved).values
    return a

def process(cohort, fname, meta):
    opath = os.path.join(OUT, f"atlasB_{cohort}_CD4.h5ad")
    if os.path.exists(opath) and os.path.getsize(opath) > 0:
        print(f"[11] {cohort}: output exists ({os.path.getsize(opath):,} B) -> SKIP")
        return opath, None, None
    path = os.path.join(BDIR, fname)
    print(f"[11] {cohort}: opening {fname} (backed)")
    a = ad.read_h5ad(path, backed="r")
    # main cohort uses Level1/Level2; validation cohort uses Level1pred/Level2pred
    l1col = "Level1" if "Level1" in a.obs.columns else "Level1pred"
    l2col = "Level2" if "Level2" in a.obs.columns else "Level2pred"
    lvl1 = a.obs[l1col].astype(str)
    mask = lvl1.isin(CD4_LEVEL1).values
    n_cd4 = int(mask.sum())
    print(f"[11] {cohort}: {a.n_obs:,} cells total -> {n_cd4:,} CD4 cells "
          f"({100*n_cd4/a.n_obs:.1f}%)")
    # materialize just the CD4 subset into memory
    sub = a[mask].to_memory()
    a.file.close()

    # X -> CSR float32 (keep raw counts)
    X = sub.X
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    X = X.astype(np.float32).tocsr()
    assert X.min() >= 0, "negative counts?!"

    # harmonize genes
    sub = harmonize_var(sub)

    # join disease/donor metadata by sampleID
    sid = sub.obs["sampleID"].astype(str)
    joined = meta.reindex(sid.values)
    keep_cols = [c for c in ["patientID","disease","diseaseStatus","timepoint_replicate",
                             "treatmentStatus","therapyResponse","sex","age",
                             "diseaseGroup","studyID","tissue","technology"]
                 if c in meta.columns]
    obs = pd.DataFrame(index=sub.obs_names)
    obs["sampleID"] = sid.values
    for c in keep_cols:
        obs[c] = joined[c].values
    obs["Level1"] = sub.obs[l1col].astype(str).values
    obs["Level2"] = sub.obs[l2col].astype(str).values if l2col in sub.obs.columns else "NA"
    obs["cohort"] = cohort

    out = ad.AnnData(X=X, obs=obs, var=sub.var.copy())
    out.layers["counts"] = X.copy()  # explicit raw-count layer

    opath = os.path.join(OUT, f"atlasB_{cohort}_CD4.h5ad")
    out.write_h5ad(opath, compression="gzip")
    print(f"[11] {cohort}: wrote {opath}  shape={out.shape}")

    # quick composition report
    dz = obs["disease"].value_counts()
    print(f"[11] {cohort}: diseases -> {dict(dz.head(20))}")
    print(f"[11] {cohort}: n_samples={obs['sampleID'].nunique()} "
          f"n_patients={obs['patientID'].nunique() if 'patientID' in obs else 'NA'} "
          f"approved_genes={int(sub.var['approved'].sum())}/{sub.n_vars}")
    return opath, out.shape, dict(dz)

def main():
    meta = load_meta()
    print(f"[11] metadata: {meta.shape[0]} samples, cols={list(meta.columns)}")
    results = {}
    for cohort, fname in COHORTS.items():
        results[cohort] = process(cohort, fname, meta)
    print("[11] DONE")

if __name__ == "__main__":
    main()
