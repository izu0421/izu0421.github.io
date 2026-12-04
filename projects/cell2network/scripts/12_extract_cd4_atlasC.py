#!/usr/bin/env python3
"""12_extract_cd4_atlasC.py — harmonize atlas C (Yasumizu in-house CD4/TCR data).

IMPORTANT scope note: the SCP1963 download is NOT the 1.8M-cell meta-analysis
atlas from the paper (that is assembled from public GSEs already on our
avoid-list). It is Yasumizu et al.'s OWN newly generated circulating-CD4 dataset
with paired TCR:
    103,153 cells x 36,601 genes, 13 donors, 4 groups:
    MS (28,340), MG myasthenia gravis (28,229), SLE (26,148), HC (20,436).

Every cell is already a CD4 T cell (cluster_L1 in Tnaive/Tcm/Tem/Treg/Temra;
cluster_L2 = 18 CD4 subtypes: Th0/Th1/Th17/Tfh/Th2/Tph, Treg naive/eff/act, ...).
So there is no CD4 gating step — this is a harmonization, keeping single-cell
resolution (NO pseudobulk).

The h5ad X is log-normalized (max ~5.9), so raw counts are taken from
expression/raw.tsv.gz (genes x cells, raw UMI counts as floats). We align raw
counts to the h5ad obs by barcode, keep the useful obs columns, harmonize genes
to HGNC symbols via id_map.tsv, and write a single-cell CD4 h5ad with raw counts
in X and layers['counts'].

Output: data/atlases/atlasC_yasumizu/cd4/atlasC_CD4.h5ad
obs: sample, donor_id(ID), disease(Disease), Age, Gender, cluster_L1, cluster_L2,
     clonal_expansion, clone_id, cohort='atlasC_yasumizu_inhouse'
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CDIR = os.path.join(REPO, "data", "atlases", "atlasC_yasumizu", "SCP1963")
OUT  = os.path.join(REPO, "data", "atlases", "atlasC_yasumizu", "cd4")
os.makedirs(OUT, exist_ok=True)
ID_MAP = os.path.join(REPO, "id_map.tsv")
H5   = os.path.join(CDIR, "anndata", "res.cxg.h5ad")
RAW  = os.path.join(CDIR, "expression", "raw.tsv.gz")

OBS_KEEP = ["sample", "ID", "Disease", "Age", "Gender",
            "cluster_L1", "cluster_L2", "clonal_expansion", "clone_id",
            "leiden", "phase"]

def main():
    opath = os.path.join(OUT, "atlasC_CD4.h5ad")
    if os.path.exists(opath) and os.path.getsize(opath) > 0:
        print(f"[12] output exists ({os.path.getsize(opath):,} B) -> SKIP")
        return

    # 1) obs annotations from the h5ad (has Disease, cluster_L1/L2, sample, TCR)
    print("[12] reading h5ad obs (backed)")
    a = ad.read_h5ad(H5, backed="r")
    obs_all = a.obs.copy()
    h5_barcodes = list(a.obs_names)
    a.file.close()
    print(f"[12] h5ad obs: {len(h5_barcodes):,} cells; Disease counts: "
          f"{dict(obs_all['Disease'].value_counts())}")

    # 2) raw counts (genes x cells) via pyarrow's multithreaded C++ CSV reader.
    #    The file is genes(rows) x cells(cols) with ~103k columns — pandas' Python
    #    parser is pathologically slow on this shape (killed / stalled at 10k
    #    genes). pyarrow reads the whole table fast; we then build a sparse
    #    cells x genes matrix column-by-column (each arrow column = one cell) so
    #    peak memory stays bounded.
    import pyarrow as pa
    import pyarrow.csv as pacsv
    print("[12] reading raw.tsv.gz with pyarrow (genes x cells)")
    ropts = pacsv.ReadOptions(use_threads=True, block_size=256 << 20)
    popts = pacsv.ParseOptions(delimiter="\t")
    tbl = pacsv.read_csv(RAW, read_options=ropts, parse_options=popts)
    # first column is the gene index (empty header name)
    gene_col_name = tbl.column_names[0]
    genes = pd.Index(tbl.column(0).to_pylist()).astype(str)
    cell_names = [c for c in tbl.column_names[1:]]
    print(f"[12] pyarrow table: {tbl.num_rows} genes x {len(cell_names)} cells")

    cell_pos = {c: i for i, c in enumerate(cell_names)}
    common = [c for c in h5_barcodes if c in cell_pos]
    print(f"[12] barcode overlap: {len(common):,} / {len(h5_barcodes):,} h5ad cells")
    assert len(common) > 0.9 * len(h5_barcodes), "barcode mismatch — check suffixes"

    # fill a dense cells x genes array once (box has ~2 TB free; 103k x 36.6k
    # float32 ~= 15 GB), then a single sparse conversion. Each arrow column is
    # one cell's gene vector.
    n_cells, n_genes = len(common), len(genes)
    print(f"[12] allocating dense {n_cells} x {n_genes} float32 "
          f"(~{n_cells*n_genes*4/1e9:.1f} GB)")
    dense = np.empty((n_cells, n_genes), dtype=np.float32)
    for j, cname in enumerate(common):
        dense[j, :] = tbl.column(cname).to_numpy(zero_copy_only=False)
        if (j + 1) % 20000 == 0:
            print(f"[12]   {j+1}/{n_cells} cells filled")
    del tbl
    X = sp.csr_matrix(dense)                  # cells x genes
    del dense
    print(f"[12] raw matrix assembled: {X.shape[0]} cells x {X.shape[1]} genes")
    assert X.min() >= 0
    samp = X[:200].toarray()
    print(f"[12] raw X int-like: {bool(np.allclose(samp, np.round(samp)))} "
          f"min/max {float(samp.min())}/{float(samp.max())}")

    # 4) obs subset in the same order
    obs = obs_all.loc[common, [c for c in OBS_KEEP if c in obs_all.columns]].copy()
    obs = obs.rename(columns={"ID": "donor_id", "Disease": "disease"})
    obs["cohort"] = "atlasC_yasumizu_inhouse"

    # 5) harmonize genes to HGNC
    idmap = pd.read_csv(ID_MAP, sep="\t")
    approved = set(idmap["hgnc_symbol"].astype(str))
    var = pd.DataFrame(index=genes)
    var["hgnc_symbol"] = np.asarray(genes)
    var["approved"] = genes.isin(approved)

    out = ad.AnnData(X=X, obs=obs, var=var)
    out.layers["counts"] = X.copy()
    out.write_h5ad(opath, compression="gzip")
    print(f"[12] wrote {opath}  shape={out.shape}")
    print(f"[12] disease: {dict(obs['disease'].value_counts())}")
    print(f"[12] n_samples={obs['sample'].nunique()} "
          f"approved_genes={int(var['approved'].sum())}/{out.n_vars}")
    print(f"[12] cluster_L1: {dict(obs['cluster_L1'].value_counts())}")
    print("[12] DONE")

if __name__ == "__main__":
    main()
