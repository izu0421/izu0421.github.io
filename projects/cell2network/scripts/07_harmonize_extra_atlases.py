#!/usr/bin/env python
"""
07_harmonize_extra_atlases.py — Stage-1 INPUT prep for the extra atlases.

Loads the non-overlapping PBMC/blood scRNA-seq datasets downloaded by
scripts/06_download_extra_atlases.sh, subsets each to CD4 T cells, builds a
per-donor pseudobulk (summed raw counts), and harmonizes gene symbols to the
shared id_map.tsv (approved HGNC symbols).

Output (data/extra_atlases/harmonized/):
  <GSE>_cd4_pseudobulk.parquet   genes (rows, HGNC) x samples (cols); raw summed counts
  extra_cd4_donor_meta.tsv       one row per pseudobulk column: dataset, sample_id,
                                 donor, disease, condition, tissue, n_cd4_cells, note
  harmonize_summary.tsv          per-dataset QC (n_cells_in, n_cd4, n_donors, n_genes)

These pseudobulk matrices are the INPUT to Stage 1 (01_disease_signatures.py),
which computes healthy-vs-disease DE per donor and writes disease_signatures.parquet.
This script does NOT compute DE — it prepares the CD4 pseudobulk + donor metadata.

Datasets handled (CD4-capable, non-overlapping — see data/OVERLAP_CHECK.md):
  GSE245403  RA   CD4 already FACS-sorted (per-cell CSVs) -> trust the sort
  GSE261334  UC   whole-PBMC 10x .h5 -> CD4 marker gate
  GSE125527  UC   COO sparse UMI, T cells labelled -> CD4 marker gate (PBMC only)

Not handled here (documented, needs extra input):
  GSE243270  T1D  gene x library matrix; needs GSM->donor/condition sample sheet
  GSE255108  RA   series-level edgeR DEG tables only (per-cell data is in SRA)
  GSE150672  psoriasis  SKIN, not PBMC (tissue comparator only)

CD4 gate (coarse, transparent, reproducible): a cell is CD4 T if
  (CD3D>0 or CD3E>0) and CD4>0 and CD8A==0 and CD8B==0
on raw counts. This is deliberately simple; refine with a proper classifier
(e.g. celltypist / Azimuth) if a hit hinges on borderline cells.

Run in the pertpy micromamba env on teichlab-1:
    micromamba run -n pertpy python scripts/07_harmonize_extra_atlases.py
"""
from __future__ import annotations
import os, glob, gzip, json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE = os.path.join(REPO, "data", "extra_atlases")
OUT = os.path.join(BASE, "harmonized")
ID_MAP = os.path.join(REPO, "id_map.tsv")

CD4_MARKERS = ["CD3D", "CD3E", "CD4", "CD8A", "CD8B"]


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #
def load_approved_symbols() -> set[str]:
    idm = pd.read_csv(ID_MAP, sep="\t", dtype=str)
    return set(idm["hgnc_symbol"].dropna())


def cd4_mask_from_counts(X, var_names) -> np.ndarray:
    """Boolean cell mask for CD4 T cells given a cells x genes count matrix."""
    vn = pd.Index(var_names)
    def col(g):
        if g not in vn:
            return np.zeros(X.shape[0])
        j = vn.get_loc(g)
        c = X[:, j]
        return np.asarray(c.todense()).ravel() if sp.issparse(c) else np.asarray(c).ravel()
    cd3 = (col("CD3D") > 0) | (col("CD3E") > 0)
    cd4 = col("CD4") > 0
    cd8 = (col("CD8A") > 0) | (col("CD8B") > 0)
    return cd3 & cd4 & (~cd8)


def to_symbol_pseudobulk(counts_by_sample: dict[str, pd.Series], approved: set[str]) -> pd.DataFrame:
    """dict{sample -> Series(index=gene, counts)} -> genes x samples, approved symbols only."""
    df = pd.DataFrame(counts_by_sample)              # genes x samples (union index)
    df = df[df.index.isin(approved)]                 # keep approved HGNC symbols
    df = df.groupby(level=0).sum()                   # collapse duplicate symbols
    df = df.fillna(0).astype("float64")
    df = df.loc[df.sum(axis=1) > 0]                  # drop all-zero genes
    return df


# --------------------------------------------------------------------------- #
# GSE245403 — RA, CD4 pre-sorted (genes x cells CSVs)                          #
# --------------------------------------------------------------------------- #
def load_GSE245403(approved):
    """BD Rhapsody TARGETED assay: each sample ships an mRNA panel (`_rna_`,
    ~421 genes) AND an AbSeq protein panel (`_abseq_`, ~34 `.pAbO` tags). We use
    the RNA panel only. NOTE: this is a targeted immune panel, not whole
    transcriptome — its pseudobulk covers ~400 genes, so it informs Stage 1 only
    for panel genes (flag downstream when intersecting signatures)."""
    d = os.path.join(BASE, "GSE245403")
    files = sorted(glob.glob(os.path.join(d, "*_rna_*_CD4.csv.gz")))  # RNA modality only
    pb, meta = {}, []
    for f in files:
        # GSM..._rna_<patient>_<timepoint>_CD4.csv.gz
        parts = os.path.basename(f).replace(".csv.gz", "").split("_")
        patient = parts[2]; timepoint = parts[3]
        sample = f"GSE245403|{patient}_{timepoint}"
        mat = pd.read_csv(f, index_col=0)            # genes x cells
        mat.index = mat.index.astype(str).str.strip('"')
        n_cells = mat.shape[1]
        pb[sample] = mat.sum(axis=1)                 # sum across sorted CD4 cells
        meta.append(dict(dataset="GSE245403", sample_id=sample, donor=patient,
                         disease="RA", condition=timepoint, tissue="blood",
                         n_cd4_cells=int(n_cells),
                         note="CD4 FACS-sorted; BD Rhapsody TARGETED panel, 378 genes measured "
                              "after HGNC harmonization; condition=timepoint code (B=baseline; "
                              "second visit F or S) - verify B/F/S semantics in GSE245403 series "
                              "metadata before contrast design"))
    return to_symbol_pseudobulk(pb, approved), pd.DataFrame(meta)


# --------------------------------------------------------------------------- #
# GSE261334 — UC, whole-PBMC 10x .h5 -> CD4 gate                               #
# --------------------------------------------------------------------------- #
def load_GSE261334(approved):
    """Whole-PBMC 10x. 5 HC donors (1 file each) + 10 IBD donors with two
    technical replicates each (`_1`/`_2`). Replicates of the SAME donor are
    aggregated (CD4 counts summed) into ONE per-donor pseudobulk column."""
    import re
    d = os.path.join(BASE, "GSE261334")
    files = sorted(glob.glob(os.path.join(d, "*PBMC_filtered_counts.h5")))
    pb_accum: dict[str, pd.Series] = {}
    cells_accum: dict[str, int] = {}
    for f in files:
        # GSM..._<donor>[_<rep>]_PBMC_filtered_counts.h5  -> donor tag, strip _<digit> replicate
        stem = os.path.basename(f).split("_", 1)[1].replace("_PBMC_filtered_counts.h5", "")
        donor = re.sub(r"_\d+$", "", stem)               # IBD-1_1 -> IBD-1 ; HC-1 -> HC-1
        a = sc.read_10x_h5(f)
        a.var_names_make_unique()
        m = cd4_mask_from_counts(a.X, a.var_names)
        n_cd4 = int(m.sum())
        if n_cd4 == 0:
            continue
        summed = pd.Series(np.asarray(a.X[m].sum(axis=0)).ravel(),
                           index=pd.Index(a.var_names).astype(str))
        if donor in pb_accum:
            pb_accum[donor] = pb_accum[donor].add(summed, fill_value=0)
            cells_accum[donor] += n_cd4
        else:
            pb_accum[donor] = summed
            cells_accum[donor] = n_cd4
    pb, meta = {}, []
    for donor, ser in pb_accum.items():
        grp = "HC" if donor.startswith("HC") else "UC"
        sample = f"GSE261334|{donor}"
        pb[sample] = ser
        meta.append(dict(dataset="GSE261334", sample_id=sample, donor=donor,
                         disease="UC", condition=grp, tissue="PBMC",
                         n_cd4_cells=cells_accum[donor],
                         note="whole-PBMC 10x; CD4 marker-gated; replicates summed per donor"))
    return to_symbol_pseudobulk(pb, approved), pd.DataFrame(meta)


# --------------------------------------------------------------------------- #
# GSE125527 — UC, COO sparse UMI (T cells labelled) -> CD4 gate, PBMC only     #
# --------------------------------------------------------------------------- #
def load_GSE125527(approved):
    d = os.path.join(BASE, "GSE125527")
    with gzip.open(os.path.join(d, "GSE125527_gene_id_rownames.csv.gz"), "rt") as fh:
        genes = np.array([ln.strip().strip('"') for ln in fh if ln.strip()])
    with gzip.open(os.path.join(d, "GSE125527_cell_id_colnames.csv.gz"), "rt") as fh:
        cells = np.array([ln.strip().strip('"') for ln in fh if ln.strip()])
    coo = pd.read_csv(os.path.join(d, "GSE125527_UMI_cell_table_sparse.csv.gz"))
    # 1-based row=gene, col=cell
    X = sp.csr_matrix(
        (coo["value"].values, (coo["col"].values - 1, coo["row"].values - 1)),
        shape=(len(cells), len(genes)),
    )  # cells x genes
    meta_all = pd.read_csv(os.path.join(d, "GSE125527_cell_metadata.csv.gz"))
    meta_all = meta_all.set_index("cell_id").reindex(cells)
    # PBMC circulating T cells only
    keep = (meta_all["tissue_assignment"].values == "PBMC") & (meta_all["celltype"].values == "T")
    Xk = X[keep]; mk = meta_all[keep].copy()
    cd4 = cd4_mask_from_counts(Xk, genes)
    Xk = Xk[cd4]; mk = mk[cd4]
    pb, meta = {}, []
    dis_map = {"healthy": "HC", "diseased": "UC"}
    for patient, idx in mk.groupby("patient_assignment").indices.items():
        summed = np.asarray(Xk[idx].sum(axis=0)).ravel()
        grp = dis_map.get(mk["disease_assignment"].iloc[idx[0]], mk["disease_assignment"].iloc[idx[0]])
        sample = f"GSE125527|{patient}"
        pb[sample] = pd.Series(summed, index=pd.Index(genes))
        meta.append(dict(dataset="GSE125527", sample_id=sample, donor=str(patient),
                         disease="UC", condition=grp, tissue="PBMC",
                         n_cd4_cells=int(len(idx)),
                         note="PBMC T cells, CD4 marker-gated (rectum compartment excluded)"))
    return to_symbol_pseudobulk(pb, approved), pd.DataFrame(meta)


# --------------------------------------------------------------------------- #
def main():
    os.makedirs(OUT, exist_ok=True)
    approved = load_approved_symbols()
    print(f"[07] approved HGNC symbols: {len(approved):,}")

    loaders = {
        "GSE245403": load_GSE245403,
        "GSE261334": load_GSE261334,
        "GSE125527": load_GSE125527,
    }
    all_meta, summary = [], []
    for gse, fn in loaders.items():
        print(f"[07] {gse} ...", flush=True)
        pbdf, meta = fn(approved)
        pbpath = os.path.join(OUT, f"{gse}_cd4_pseudobulk.parquet")
        pbdf.to_parquet(pbpath)
        all_meta.append(meta)
        summary.append(dict(dataset=gse, n_samples=pbdf.shape[1], n_genes=pbdf.shape[0],
                            total_cd4_cells=int(meta["n_cd4_cells"].sum())))
        print(f"[07]   -> {pbpath}  genes={pbdf.shape[0]} samples={pbdf.shape[1]} "
              f"CD4_cells={int(meta['n_cd4_cells'].sum())}")

    meta_df = pd.concat(all_meta, ignore_index=True)
    meta_df.to_csv(os.path.join(OUT, "extra_cd4_donor_meta.tsv"), sep="\t", index=False)
    pd.DataFrame(summary).to_csv(os.path.join(OUT, "harmonize_summary.tsv"), sep="\t", index=False)
    print("[07] donor meta:")
    print(meta_df.to_string(index=False))
    print("\n[07] summary:")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\n[07] done. Outputs in {OUT}")


if __name__ == "__main__":
    main()
