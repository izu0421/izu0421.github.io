#!/usr/bin/env python
"""
08_build_integrated_cd4.py — assemble ONE integration-ready CD4 pseudobulk object.

Combines the per-dataset CD4 pseudobulk matrices from 07 into a single AnnData:
    obs  = 54 pseudobulk samples (one row per donor/timepoint)
    var  = union gene space (HGNC symbols), with a `measured_in_all` flag
    X            = library-size-normalized log1p CPM (for visualization/integration)
    layers["counts"]   = raw summed counts (structural zeros where a gene was not
                         measured on a dataset's platform)
    layers["measured"] = 1.0 if the gene was in that dataset's feature space, else 0.0
                         -> lets downstream distinguish "off-panel" from "true zero"

Why the mask matters: GSE245403 is a BD Rhapsody TARGETED ~378-gene panel; the two
UC datasets are whole-transcriptome. On the union space, a gene absent from the RA
panel must NOT be read as "zero expression in RA" — `measured` encodes that.

Outputs (data/extra_atlases/integrated/):
    integrated_cd4_pseudobulk.h5ad        the combined object
    integrated_cd4_sample_meta.tsv        obs table (flat, for quick inspection)
    integrated_cd4_summary.tsv            per-dataset x disease x condition counts

Run in pertpy on teichlab-1:
    micromamba run -n pertpy python scripts/08_build_integrated_cd4.py
"""
from __future__ import annotations
import os, glob
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HARM = os.path.join(REPO, "data", "extra_atlases", "harmonized")
OUT = os.path.join(REPO, "data", "extra_atlases", "integrated")

ASSAY = {                      # provenance for each dataset's feature space
    "GSE245403": "targeted_panel",       # BD Rhapsody ~378-gene immune panel
    "GSE261334": "whole_transcriptome",  # 10x 3'
    "GSE125527": "whole_transcriptome",  # 10x (rectum excluded; PBMC only)
}


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_csv(os.path.join(HARM, "extra_cd4_donor_meta.tsv"), sep="\t").set_index("sample_id")

    # load each dataset's pseudobulk (genes x samples) -> build union
    mats = {}
    for f in sorted(glob.glob(os.path.join(HARM, "*_cd4_pseudobulk.parquet"))):
        gse = os.path.basename(f).split("_")[0]
        mats[gse] = pd.read_parquet(f)
    genes = sorted(set().union(*[set(m.index) for m in mats.values()]))
    samples = [s for m in mats.values() for s in m.columns]
    assert len(samples) == len(set(samples)), "duplicate sample ids across datasets"
    assert set(samples) == set(meta.index), "sample/meta mismatch"

    n_s, n_g = len(samples), len(genes)
    counts = np.zeros((n_s, n_g), dtype="float32")
    measured = np.zeros((n_s, n_g), dtype="float32")
    gidx = {g: j for j, g in enumerate(genes)}

    row = 0
    sample_order = []
    for gse, m in mats.items():
        feat = [gidx[g] for g in m.index]           # this dataset's measured genes
        for s in m.columns:
            col = m[s].values
            counts[row, feat] = col
            measured[row, feat] = 1.0               # everything on this platform is "measured"
            sample_order.append(s)
            row += 1

    obs = meta.loc[sample_order].copy()
    obs["assay_type"] = obs["dataset"].map(ASSAY)
    var = pd.DataFrame(index=pd.Index(genes, name="hgnc_symbol"))
    var["measured_in_all"] = (measured.sum(axis=0) == n_s)

    A = ad.AnnData(X=counts.copy(), obs=obs, var=var)
    A.layers["counts"] = counts
    A.layers["measured"] = measured

    # normalized log1p CPM on X (per sample), zeros stay zeros
    lib = counts.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    A.X = np.log1p(counts / lib * 1e6).astype("float32")

    A.uns["build"] = dict(
        script="08_build_integrated_cd4.py",
        note="CD4 pseudobulk; X=log1p CPM; layers.counts=raw; layers.measured=platform mask. "
             "GSE245403 is a ~378-gene targeted panel — use var.measured_in_all or "
             "layers.measured to avoid treating off-panel genes as biological zeros.",
        n_genes_measured_in_all=int(var["measured_in_all"].sum()),
    )

    h5 = os.path.join(OUT, "integrated_cd4_pseudobulk.h5ad")
    A.write_h5ad(h5)
    obs.reset_index().to_csv(os.path.join(OUT, "integrated_cd4_sample_meta.tsv"), sep="\t", index=False)
    summ = obs.groupby(["dataset", "assay_type", "disease", "condition"]).size().rename("n_samples").reset_index()
    summ.to_csv(os.path.join(OUT, "integrated_cd4_summary.tsv"), sep="\t", index=False)

    print(f"[08] AnnData: {A.shape[0]} samples x {A.shape[1]} genes -> {h5}")
    print(f"[08] genes measured in ALL datasets: {int(var['measured_in_all'].sum())}")
    print("[08] composition:")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
