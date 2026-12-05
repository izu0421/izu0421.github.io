#!/usr/bin/env python3
"""
Build a TCRdock input TSV that crosses the 117 atlas TCRs against a PEPTIDE
background on their own HLA, replacing the TCR-background design of
2_5_atlas_case_vs_background.ipynb.

Why this design
---------------
2_5 compared 117 TCRdist-near TCRs against 500 *other* TCRs. That contrast was
confounded twice over: TCRdist < 35 forces the cases to share germline V genes and
CDR3 length with their binder (plddt alone separated the sets at AUC 0.976), and on
the YLQ arm the cases came mostly from the EBV_VZV cohort while the background was
pure COVID.

Holding the TCR fixed and varying the PEPTIDE removes both. Every TCR appears in
both the case and the background condition, so germline, CDR3 length, cohort,
clonal abundance and motif membership are all controlled by construction. The
question becomes: does a TCR score higher against its cognate epitope than against
other strong-binding peptides presented on the same HLA?

Design
------
TTD arm: 80 TCRs x 326 A*01:01 peptides  = 26,080
YLQ arm: 37 TCRs x 234 A*02:01 peptides  =  8,658

The pools are every peptide netMHCpan-4.1 called a STRONG binder on that HLA
(%Rank_EL < 0.5) in the atlas screen. An earlier version added an absolute
Aff_nM < 50 cutoff on top; that was dropped because absolute affinity is not
allele-normalised the way %Rank is, so the cutoff bit very unevenly - it threw
away 86% of the A*01:01 pool (326 -> 44) but only 39% of A*02:01 (234 -> 142),
starving the background of exactly the arm (TTD) whose COVID enrichment is
clean. Aff_nM is kept as a column so the <50 nM subset stays recoverable.

The cognate epitope is itself in each pool (TTDPSFLGRY 5.77 nM, YLQPRTFLL 4.30 nM),
so it is folded here too rather than joined in from the earlier run - one output
directory, one collated file, no cross-run joins.

usage: python prepare_atlas_peptide_background.py
output: dt/atlas_peptide_background_tcrdock_input.tsv
"""
from pathlib import Path

import pandas as pd

from combine_immrep_tcrvdb import DT, REQUIRED, clean_mhc

BEAM = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison")
TCR_TSV = DT / "atlas_tcrdist_matches_tcrdock_input.tsv"
RANKS = BEAM / "dt_out/sars_cov2_analysis/netmhcpan41_sarscov2_ranks.tsv"
OUT_TSV = DT / "atlas_peptide_background_tcrdock_input.tsv"

AFF_MAX = None   # None = no absolute-affinity filter; %Rank_EL < 0.5 already applied
ARMS = {"TTDPSFLGRY": "A*01:01", "YLQPRTFLL": "A*02:01"}


def main():
    # the 117 TCRs, with gene names ALREADY resolved against TCRdock's germline db
    # by the earlier run - reuse them rather than re-resolving
    tcr = pd.read_csv(TCR_TSV, sep="\t")
    assert len(tcr) == 117, len(tcr)
    tcr["cognate"] = tcr["peptide"]
    print(f"TCRs: {len(tcr)}  ->", tcr.cognate.value_counts().to_dict())

    nm = pd.read_csv(RANKS, sep="\t")
    pools = {}
    for pep, hla in ARMS.items():
        p = nm[nm.HLA == hla]
        if AFF_MAX is not None:
            p = p[p.Aff_nM < AFF_MAX]
        p = p.copy()
        assert pep in set(p.Peptide), f"{pep} missing from its own pool"
        assert p.Peptide.is_unique, f"duplicate peptides in the {hla} pool"
        pools[pep] = p
        cut = "no Aff_nM cutoff" if AFF_MAX is None else f"Aff_nM < {AFF_MAX} nM"
        print(f"{pep} arm ({hla}): {len(p)} peptides ({cut})")

    frames = []
    for pep, hla in ARMS.items():
        t = tcr[tcr.cognate == pep]
        p = pools[pep]
        x = t.merge(p.assign(k=1), how="cross") if False else t.assign(k=1).merge(
            p.assign(k=1), on="k").drop(columns="k")
        # the folded pMHC is the BACKGROUND peptide on that arm's HLA
        x["peptide"] = x["Peptide"]
        x["mhc"] = clean_mhc(hla)
        x["is_cognate"] = x["Peptide"] == pep
        x["arm"] = pep
        frames.append(x)
        print(f"  {pep}: {len(t)} TCRs x {len(p)} peptides = {len(x)} complexes "
              f"({int(x.is_cognate.sum())} cognate)")

    df = pd.concat(frames, ignore_index=True)
    df["organism"] = "human"
    df["mhc_class"] = 1
    df["tcr_name"] = df["complex_name"]
    df["complex_name"] = df["tcr_name"] + "__" + df["Peptide"]
    assert df["complex_name"].is_unique, "complex_name must be unique per job"
    assert df["complex_name"].str.len().max() <= 150, "name too long for safe_name()"

    cols = (["complex_name"] + REQUIRED
            + ["tcr_name", "arm", "is_cognate", "cognate",
               "Rank_EL", "Rank_BA", "Aff_nM", "Identity",
               "tcrdist_min", "nearest_tcr_id", "n_cells", "n_donors", "in_covid",
               "va_allele_fallback", "ja_allele_fallback",
               "vb_allele_fallback", "jb_allele_fallback"])
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(OUT_TSV, sep="\t", index=False)

    print(f"\nwrote {len(df)} complexes -> {OUT_TSV}")
    print(df.groupby(["arm", "mhc"]).agg(
        complexes=("complex_name", "size"),
        tcrs=("tcr_name", "nunique"),
        peptides=("peptide", "nunique"),
        cognate=("is_cognate", "sum")).to_string())
    print(f"\nAff_nM of the folded peptides: "
          f"{df.Aff_nM.min():.1f}-{df.Aff_nM.max():.1f} nM")
    print(f"peptide lengths: {sorted(set(df.peptide.str.len()))}")


if __name__ == "__main__":
    main()
