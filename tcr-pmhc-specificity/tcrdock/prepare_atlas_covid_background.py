#!/usr/bin/env python3
"""
Build a TCRdock input TSV for a COVID-enriched BACKGROUND set of atlas TCRs, to
sit alongside the 117 TCRdist matches from 2_4_atlas_sarscov2_prediction.ipynb.

Design
------
cases      : 117 atlas TCRs with paired TCRdist < 35 to a screen-positive
             SARS-CoV-2 binder (already folded, dt_out/atlas_tcrdist_matches).
background : 500 atlas TCRs that are ALSO COVID-enriched, but are FAR from any
             known binder. Selection:
               paired TCRdist >= 100 from all 328 screen-positive binders
               seen in >= 2 distinct COVID-19 donors
               >= 80% of the clonotype's cells come from COVID-19 donors
             1,809 candidates pass; 500 are sampled at random (seed 0) rather
             than taking the most-expanded tail, so the background represents
             COVID-enriched TCRs generally.

Each TCR is paired with its NEAREST screened epitope, the same rule used for the
117. The 500 are stratified to match the cases' epitope split (80:37 -> 342 TTD,
158 YLQ), because per-epitope score offsets in this model are large and an
unmatched split would confound the case/background contrast.

Abundance is deliberately NOT matched: the model's features are AF2 structural
confidence metrics, which do not depend on how many cells a clonotype was seen in.

usage: python prepare_atlas_covid_background.py
output: dt/atlas_covid_background_tcrdock_input.tsv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from combine_immrep_tcrvdb import (
    DT, REQUIRED, clean_mhc, load_valid_human_genes, resolve_gene_allele,
)

BEAM = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison")
SC = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/"
          "-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/"
          "0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
OUT_TSV = DT / "atlas_covid_background_tcrdock_input.tsv"

N_BACKGROUND = 500
MIN_TCRDIST = 100       # the cases are < 35
MIN_COVID_DONORS = 2
MIN_COVID_CELL_FRAC = 0.8
SEED = 0

KEY = ["v_a_gene", "j_a_gene", "cdr3_a_aa", "v_b_gene", "j_b_gene", "cdr3_b_aa"]
ABBREV = {"TTDPSFLGRY": "TTD", "YLQPRTFLL": "YLQ"}


def main():
    # ---- epitope -> HLA, from table.tsv (authoritative) ----------------------
    panel = pd.read_csv(BEAM / "table.tsv", sep="\t")
    panel["hla"] = panel["HLA"].map(clean_mhc)
    hla = dict(zip(panel["Epitope"], panel["hla"]))
    organism = dict(zip(panel["Epitope"], panel["Organism"]))
    print("panel:", {k: hla[k] for k in ABBREV})

    # ---- candidate pool -----------------------------------------------------
    # pre-filtered in the cell2tcr env (this env has no parquet engine); the
    # filter applied there is exactly the three constants below
    pool = pd.read_csv(SC / "bg_candidate_pool.tsv", sep="\t")
    assert (pool.tcrdist_min >= MIN_TCRDIST).all()
    assert (pool.covid_donors >= MIN_COVID_DONORS).all()
    assert (pool.frac_covid_cells >= MIN_COVID_CELL_FRAC).all()
    print(f"candidate background pool: {len(pool):,} "
          f"(tcrdist>={MIN_TCRDIST}, covid_donors>={MIN_COVID_DONORS}, "
          f"covid cell frac>={MIN_COVID_CELL_FRAC})")

    # ---- stratify to the cases' epitope split -------------------------------
    cases = pd.read_csv(BEAM / "dt_out/atlas_sarscov2/"
                        "atlas_tcrdist_matches_lt35_folded_scored.tsv", sep="\t")
    want = (cases.nearest_epitope.value_counts(normalize=True) * N_BACKGROUND).round().astype(int)
    want.iloc[0] += N_BACKGROUND - want.sum()        # fix any rounding drift
    print(f"cases: {len(cases)} ->", cases.nearest_epitope.value_counts().to_dict())
    print(f"background target:", want.to_dict())

    rng = np.random.default_rng(SEED)
    picks = []
    for ep, n in want.items():
        sub = pool[pool.nearest_epitope == ep]
        assert len(sub) >= n, f"{ep}: pool has {len(sub)}, need {n}"
        picks.append(sub.iloc[rng.choice(len(sub), n, replace=False)])
    bg = pd.concat(picks, ignore_index=True)
    assert len(bg) == N_BACKGROUND and not bg.duplicated(KEY).any()

    # ---- shape into TCRdock input ------------------------------------------
    bg = bg.rename(columns={"v_a_gene": "va", "j_a_gene": "ja", "cdr3_a_aa": "cdr3a",
                            "v_b_gene": "vb", "j_b_gene": "jb", "cdr3_b_aa": "cdr3b",
                            "nearest_epitope": "peptide"})
    bg["mhc"] = bg["peptide"].map(hla)
    bg["epitope_abbrev"] = bg["peptide"].map(ABBREV)
    bg["epitope_organism"] = bg["peptide"].map(organism)
    bg["organism"] = "human"
    bg["mhc_class"] = 1
    assert bg["mhc"].notna().all()

    for col in ["peptide", "mhc", "va", "ja", "cdr3a", "vb", "jb", "cdr3b"]:
        bg[col] = bg[col].astype(str).str.strip()

    # allele fallback, same handling as the other preprocessors
    valid = load_valid_human_genes()
    unresolved_genes = set()
    for col in ["va", "ja", "vb", "jb"]:
        out, fb_flags = [], []
        for gene in bg[col]:
            g, fb = resolve_gene_allele(gene, valid[col])
            if g is None:
                unresolved_genes.add(gene)
            out.append(g)
            fb_flags.append(bool(fb))
        bg[col] = out
        bg[f"{col}_allele_fallback"] = fb_flags
        print(f"  {col}: {sum(fb_flags)} rows fell back to *01")

    bad = bg[["va", "ja", "vb", "jb"]].isna().any(axis=1)
    if bad.any():
        print(f"dropping {bad.sum()} rows with unmodelled genes: {sorted(unresolved_genes)}")
        bg = bg[~bad].copy()

    bg = bg.sort_values(["epitope_abbrev", "tcrdist_min"]).reset_index(drop=True)
    bg.insert(0, "complex_name",
              bg["epitope_abbrev"] + "_bg_" + bg.groupby("epitope_abbrev").cumcount().astype(str))
    assert bg["complex_name"].is_unique

    cols = (["complex_name"] + REQUIRED
            + ["epitope_abbrev", "epitope_organism", "tcrdist_min", "nearest_tcr_id",
               "n_cells", "n_donors", "covid_donors", "frac_covid_cells",
               "va_allele_fallback", "ja_allele_fallback",
               "vb_allele_fallback", "jb_allele_fallback"])
    bg = bg[[c for c in cols if c in bg.columns]]
    bg.to_csv(OUT_TSV, sep="\t", index=False)
    print(f"\nwrote {len(bg)} complexes -> {OUT_TSV}")
    print(bg.groupby(["epitope_abbrev", "mhc"]).size().to_string())
    print("\ntcrdist to nearest binder:",
          bg.tcrdist_min.describe()[["min", "50%", "max"]].round(0).to_dict())
    print("covid donors per clonotype:",
          bg.covid_donors.describe()[["min", "50%", "max"]].round(1).to_dict())
    print("cells per clonotype:",
          bg.n_cells.describe()[["min", "50%", "max"]].round(1).to_dict())


if __name__ == "__main__":
    main()
