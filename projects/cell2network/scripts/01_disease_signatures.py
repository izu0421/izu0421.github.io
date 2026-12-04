#!/usr/bin/env python
"""
01_disease_signatures.py — Stage 1: replication-filtered UC CD4 disease direction.

Defines the pathogenic CD4 transcriptional direction for UC using the TWO
independent, non-overlapping UC cohorts we integrated in 08:
    GSE125527  (PBMC CD4 T, marker-gated)      8 HC / 7 UC
    GSE261334  (whole-PBMC 10x, CD4-gated)     5 HC / 10 UC
These play the cross-cohort REPLICATION role that the frozen contract assigns to
"atlas B and C". We keep the disease_signatures.parquet schema byte-identical but
write to a distinctly named output so we are not overstating provenance:
    results/disease_signatures_UC_extra.parquet

Method
------
1. Per cohort, on the shared whole-transcriptome gene space (~9,488 genes):
   DESeq2 (pydeseq2) on raw pseudobulk counts, design ~condition (HC vs UC),
   contrast UC-vs-HC so logFC>0 = up in disease.
2. Replication filter: gene is `replicated=True` iff padj<PADJ in BOTH cohorts
   AND logFC sign agrees. Combined logFC = mean of the two cohort logFCs;
   padj = max of the two (conservative).
3. `source`: 'both' if significant in both (regardless of sign concordance),
   else the single cohort it was significant in.

Schema (matches results/disease_signatures.parquet contract):
    disease, gene, logFC, padj, replicated(bool), cd4_program(null), source

cd4_program is left null here (no sub-program assignment at pseudobulk level).

Run in pertpy on teichlab-1:
    micromamba run -n pertpy python scripts/01_disease_signatures.py
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import anndata as ad

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
H5AD = os.path.join(REPO, "data", "extra_atlases", "integrated", "integrated_cd4_pseudobulk.h5ad")
OUT = os.path.join(REPO, "results", "disease_signatures_UC_extra.parquet")

DISEASE = "UC"
UC_COHORTS = ["GSE125527", "GSE261334"]
PADJ = 0.05
MIN_COUNT = 10          # gene must have >=10 summed counts in a cohort to be tested


def deseq2_hc_vs_uc(counts: pd.DataFrame, cond: pd.Series) -> pd.DataFrame:
    """counts: samples x genes (raw, int). cond: 'HC'/'UC' per sample.
    Returns per-gene logFC (UC vs HC) + padj."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    meta = pd.DataFrame({"condition": pd.Categorical(cond.values, categories=["HC", "UC"])},
                        index=counts.index)
    dds = DeseqDataSet(counts=counts.round().astype(int), metadata=meta,
                       design_factors="condition", ref_level=["condition", "HC"],
                       quiet=True)
    dds.deseq2()
    st = DeseqStats(dds, contrast=["condition", "UC", "HC"], quiet=True)
    st.summary()
    res = st.results_df[["log2FoldChange", "padj"]].rename(
        columns={"log2FoldChange": "logFC"})
    return res


def main():
    A = ad.read_h5ad(H5AD)
    uc = A[A.obs["dataset"].isin(UC_COHORTS)].copy()
    print(f"[01] UC samples: {uc.n_obs}  ({uc.obs.dataset.value_counts().to_dict()})")

    per = {}
    for ds in UC_COHORTS:
        sub = uc[uc.obs["dataset"] == ds]
        m = sub.layers["measured"].sum(0) == sub.n_obs           # measured in all samples of cohort
        counts = pd.DataFrame(sub.layers["counts"][:, m],
                              index=sub.obs_names, columns=sub.var_names[m])
        counts = counts.loc[:, counts.sum(0) >= MIN_COUNT]        # expressed-enough genes
        cond = sub.obs["condition"].replace({"HC": "HC"}).where(
            sub.obs["condition"] == "HC", "UC")                   # HC stays HC, else UC
        res = deseq2_hc_vs_uc(counts, cond)
        per[ds] = res.dropna(subset=["padj"])
        print(f"[01] {ds}: tested {len(res)} genes, {len(per[ds])} with padj; "
              f"sig(padj<{PADJ})={(per[ds].padj < PADJ).sum()}")

    a, b = per[UC_COHORTS[0]], per[UC_COHORTS[1]]
    genes = sorted(set(a.index) | set(b.index))
    rows = []
    for g in genes:
        ga = a.loc[g] if g in a.index else None
        gb = b.loc[g] if g in b.index else None
        siga = ga is not None and ga.padj < PADJ
        sigb = gb is not None and gb.padj < PADJ
        lfcs = [x.logFC for x in (ga, gb) if x is not None]
        combined_lfc = float(np.mean(lfcs)) if lfcs else np.nan
        # replicated: sig in both AND sign concordant
        replicated = bool(siga and sigb and np.sign(ga.logFC) == np.sign(gb.logFC))
        padj_report = float(max([x.padj for x in (ga, gb) if x is not None]))
        source = "both" if (siga and sigb) else (UC_COHORTS[0] if siga else
                 (UC_COHORTS[1] if sigb else "none"))
        if source == "none":
            continue                                              # not significant anywhere
        rows.append(dict(disease=DISEASE, gene=g, logFC=combined_lfc, padj=padj_report,
                         replicated=replicated, cd4_program=None, source=source))

    sig = pd.DataFrame(rows).astype(
        {"disease": "string", "gene": "string", "logFC": "float64", "padj": "float64",
         "replicated": "bool", "cd4_program": "object", "source": "string"})
    sig = sig.sort_values(["replicated", "padj"], ascending=[False, True]).reset_index(drop=True)
    sig.to_parquet(OUT, index=False)

    print(f"\n[01] wrote {OUT}")
    print(f"[01] total significant genes: {len(sig)}")
    print(f"[01] REPLICATED (both cohorts, concordant sign): {int(sig.replicated.sum())}")
    print(f"[01] source breakdown: {sig.source.value_counts().to_dict()}")
    print("\n[01] top replicated by padj:")
    print(sig[sig.replicated].head(15)[["gene", "logFC", "padj", "source"]].to_string(index=False))


if __name__ == "__main__":
    main()
