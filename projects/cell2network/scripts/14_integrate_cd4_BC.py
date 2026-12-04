#!/usr/bin/env python3
"""14_integrate_cd4_BC.py — one single-cell CD4 object from atlas B + atlas C.

NO PSEUDOBULK (per user): full single-cell resolution is preserved. This just
harmonizes gene space and concatenates, keeping raw counts.

Inputs (raw counts in layers['counts']):
  data/atlases/atlasB_natmed/cd4/atlasB_main_CD4.h5ad     1,505,203 cells x 22,838 (Ensembl)
  data/atlases/atlasB_natmed/cd4/atlasB_validation_CD4.h5ad 275,861 cells x 22,838 (Ensembl)
  data/atlases/atlasC_yasumizu/cd4/atlasC_CD4.h5ad          103,153 cells x 36,601 (HGNC)

Gene harmonization: map each object's var to approved HGNC symbol, collapse
duplicate symbols by SUMMING counts (correct gene-level aggregation), then
inner-join on the shared symbol set.

obs harmonized to a common schema:
  atlas        : 'B' (Nat Med inflammation) | 'C' (Yasumizu circulating CD4)
  subsource    : 'B_main' | 'B_val' | 'C'
  donor        : patientID (B) | donor_id (C)
  disease      : disease label, harmonized (HC -> healthy)
  is_healthy   : bool
  subset_l1    : Level1 (B) | cluster_L1 (C)   (kept verbatim, vocab differs)
  subset_l2    : Level2 (B) | cluster_L2 (C)
  sex, age     : where available
Original cohort/study columns are kept where present.

Output: data/integrated/cd4_BC_singlecell.h5ad  (X = raw counts, layers['counts'])
The two atlases share SLE and MS -> those get a real replication pair for Stage 1.
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATL = os.path.join(REPO, "data", "atlases")
OUT = os.path.join(REPO, "data", "integrated")
os.makedirs(OUT, exist_ok=True)
ID_MAP = os.path.join(REPO, "id_map.tsv")

B_MAIN = os.path.join(ATL, "atlasB_natmed", "cd4", "atlasB_main_CD4.h5ad")
B_VAL  = os.path.join(ATL, "atlasB_natmed", "cd4", "atlasB_validation_CD4.h5ad")
C_H5   = os.path.join(ATL, "atlasC_yasumizu", "cd4", "atlasC_CD4.h5ad")

DISEASE_MAP = {"HC": "healthy", "Healthy": "healthy", "Control": "healthy"}


def to_hgnc(adata, symbol_source, approved):
    """Return a new AnnData whose var_names are unique approved HGNC symbols,
    with raw counts summed across duplicate-symbol columns. symbol_source is
    either 'index' (var_names already symbols) or a var column name."""
    X = adata.layers["counts"] if "counts" in adata.layers else adata.X
    X = sp.csr_matrix(X)
    if symbol_source == "index":
        syms = pd.Index(adata.var_names.astype(str))
    else:
        syms = pd.Index(adata.var[symbol_source].astype(str))
    keep = syms.isin(approved)            # ndarray from pd.Index.isin
    X = X[:, keep]
    syms = syms[keep]
    # collapse duplicate symbols by summing columns: build n_in x n_uniq indicator
    uniq = pd.Index(pd.unique(syms))
    col_of = {s: i for i, s in enumerate(uniq)}
    rows = np.arange(len(syms))
    cols = np.array([col_of[s] for s in syms])
    M = sp.csr_matrix((np.ones(len(syms), dtype=np.float32), (rows, cols)),
                      shape=(len(syms), len(uniq)))
    Xg = (X @ M).tocsr().astype(np.float32)   # cells x uniq_symbols
    out = ad.AnnData(X=Xg, obs=adata.obs.copy(),
                     var=pd.DataFrame(index=uniq))
    out.layers["counts"] = Xg.copy()
    return out


def harmonize_obs(obs, atlas, subsource):
    o = pd.DataFrame(index=obs.index)
    o["atlas"] = atlas
    o["subsource"] = subsource
    if atlas == "B":
        o["donor"] = obs.get("patientID", pd.NA).astype(str).values
        o["study"] = obs.get("studyID", pd.NA).astype(str).values   # technical batch within B
        o["disease"] = obs["disease"].astype(str).values
        o["subset_l1"] = obs.get("Level1", pd.NA).astype(str).values
        o["subset_l2"] = obs.get("Level2", pd.NA).astype(str).values
        o["sex"] = obs.get("sex", pd.NA).astype(str).values
        o["age"] = obs.get("age", pd.NA).values
        for extra in ["studyID", "diseaseStatus", "treatmentStatus", "sampleID"]:
            if extra in obs:
                o[extra] = obs[extra].astype(str).values
    else:  # C
        o["donor"] = obs.get("donor_id", pd.NA).astype(str).values
        o["study"] = "atlasC_yasumizu"                              # single study
        o["disease"] = obs["disease"].astype(str).values
        o["subset_l1"] = obs.get("cluster_L1", pd.NA).astype(str).values
        o["subset_l2"] = obs.get("cluster_L2", pd.NA).astype(str).values
        o["sex"] = obs.get("Gender", pd.NA).astype(str).values
        o["age"] = obs.get("Age", pd.NA).values
        o["sample"] = obs.get("sample", pd.NA).astype(str).values
    o["disease"] = o["disease"].replace(DISEASE_MAP)
    o["is_healthy"] = o["disease"].str.lower().eq("healthy")
    return o


def main():
    opath = os.path.join(OUT, "cd4_BC_singlecell_v2.h5ad")  # v2: adds obs['study'] for batch-aware scVI
    if os.path.exists(opath) and os.path.getsize(opath) > 0:
        print(f"[14] output exists ({os.path.getsize(opath):,} B) -> SKIP")
        return

    idmap = pd.read_csv(ID_MAP, sep="\t")
    approved = set(idmap["hgnc_symbol"].astype(str))
    print(f"[14] approved HGNC symbols: {len(approved):,}")

    pieces = []
    for path, atlas, sub, symsrc in [
        (B_MAIN, "B", "B_main", "hgnc_symbol"),
        (B_VAL,  "B", "B_val",  "hgnc_symbol"),
        (C_H5,   "C", "C",      "index"),
    ]:
        print(f"[14] loading {sub}: {os.path.basename(path)}")
        a = ad.read_h5ad(path)
        a.obs = harmonize_obs(a.obs, atlas, sub)
        g = to_hgnc(a, symsrc, approved)
        del a
        print(f"[14]   {sub}: {g.n_obs:,} cells x {g.n_vars:,} HGNC genes")
        pieces.append(g)

    print("[14] concatenating (inner join on shared genes)")
    merged = ad.concat(pieces, join="inner", axis=0, merge="same",
                       label="_piece", index_unique="-")
    del pieces
    merged.layers["counts"] = sp.csr_matrix(merged.X).copy()
    print(f"[14] merged: {merged.n_obs:,} cells x {merged.n_vars:,} genes")

    # disease x atlas coverage (where the replication pairs are)
    ct = pd.crosstab(merged.obs["disease"], merged.obs["atlas"])
    print("[14] disease x atlas (cells):\n", ct.to_string())

    merged.write_h5ad(opath, compression="gzip")
    print(f"[14] wrote {opath}  ({os.path.getsize(opath):,} B)")
    # dump coverage table
    ct.to_csv(os.path.join(OUT, "cd4_BC_disease_atlas_cells.tsv"), sep="\t")
    # donor-level counts too
    dct = merged.obs.groupby(["disease", "atlas"])["donor"].nunique().unstack(fill_value=0)
    dct.to_csv(os.path.join(OUT, "cd4_BC_disease_atlas_donors.tsv"), sep="\t")
    print("[14] disease x atlas (donors):\n", dct.to_string())
    print("[14] DONE")


if __name__ == "__main__":
    main()
