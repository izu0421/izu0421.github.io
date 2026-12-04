#!/usr/bin/env python
"""
00_setup.py — hour-1 shared setup for cell2network.

Produces, all under the repo root:
  1. id_map.tsv                          HGNC symbol <-> Ensembl gene <-> UniProt
  2. results/disease_signatures.parquet  empty, typed (Stage 1 contract)
  3. results/reversal_ranking.parquet    empty, typed (Stage 2 contract)
  4. results/drug_candidates.parquet     empty, typed (Stage 4 contract)
  5. results/validation_report.parquet   empty, typed (Stage 5 contract)
  6. results/mock_reversal_ranking.parquet  3 toy targets so Track Tool can start
  7. results/mock_kd_degs.parquet           toy KD DEG lists for the same targets

The empty contracts carry the exact column names and dtypes from
results/README_contracts.md so every downstream stage can read them and see the
schema before real data lands. Idempotent: safe to re-run.

Run inside the pertpy micromamba env:
    micromamba run -n pertpy python scripts/00_setup.py
"""
from __future__ import annotations
import os
import sys
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(REPO_ROOT, "data")
RESULTS = os.path.join(REPO_ROOT, "results")
HGNC_TSV = os.path.join(DATA, "hgnc_complete_set.txt")


# --------------------------------------------------------------------------- #
# 1. id_map.tsv from HGNC complete set                                        #
# --------------------------------------------------------------------------- #
def build_id_map() -> pd.DataFrame:
    if not os.path.exists(HGNC_TSV):
        sys.exit(
            f"[00_setup] missing {HGNC_TSV}\n"
            "           run scripts/00_download.sh first."
        )
    # HGNC complete set is a big tab file; we only need 4 columns.
    usecols = ["symbol", "ensembl_gene_id", "uniprot_ids", "status"]
    hg = pd.read_csv(
        HGNC_TSV, sep="\t", dtype=str, low_memory=False, usecols=lambda c: c in usecols
    )
    # keep only approved symbols
    if "status" in hg.columns:
        hg = hg[hg["status"] == "Approved"].copy()
    # uniprot_ids can be pipe-separated; keep the first as the canonical mapping
    hg["uniprot"] = (
        hg.get("uniprot_ids", pd.Series(dtype=str))
        .fillna("")
        .str.split("|")
        .str[0]
        .replace("", pd.NA)
    )
    id_map = (
        hg.rename(columns={"symbol": "hgnc_symbol", "ensembl_gene_id": "ensembl"})
        [["hgnc_symbol", "ensembl", "uniprot"]]
        .dropna(subset=["hgnc_symbol"])
        .drop_duplicates("hgnc_symbol")
        .sort_values("hgnc_symbol")
        .reset_index(drop=True)
    )
    out = os.path.join(REPO_ROOT, "id_map.tsv")
    id_map.to_csv(out, sep="\t", index=False)
    print(f"[00_setup] id_map.tsv: {len(id_map):,} approved symbols -> {out}")
    return id_map


# --------------------------------------------------------------------------- #
# 2-5. Frozen, empty, TYPED contract parquets                                 #
# --------------------------------------------------------------------------- #
# schema = ordered list of (column, pandas dtype string)
CONTRACTS: dict[str, list[tuple[str, str]]] = {
    "disease_signatures.parquet": [
        ("disease", "string"),
        ("gene", "string"),
        ("logFC", "float64"),
        ("padj", "float64"),
        ("replicated", "boolean"),
        ("cd4_program", "string"),
        ("source", "string"),
    ],
    "reversal_ranking.parquet": [
        ("disease", "string"),
        ("target_gene", "string"),
        ("context", "string"),
        ("reversal_score", "float64"),
        ("emp_p", "float64"),
        ("direction", "string"),
        ("rank", "Int64"),
    ],
    "drug_candidates.parquet": [
        ("disease", "string"),
        ("node_gene", "string"),
        ("chembl_id", "string"),
        ("drug_name", "string"),
        ("moa", "string"),
        ("max_phase", "Int64"),
        ("pchembl", "float64"),
        ("direction_ok", "boolean"),
    ],
    "validation_report.parquet": [
        ("disease", "string"),
        ("drug_name", "string"),
        ("self_consistency_score", "float64"),
        ("tahoe_reversal_score", "float64"),
        ("caveat", "string"),
    ],
}


def empty_typed_frame(schema: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame({col: pd.Series([], dtype=dt) for col, dt in schema})


def freeze_contracts() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    for fname, schema in CONTRACTS.items():
        path = os.path.join(RESULTS, fname)
        if os.path.exists(path):
            # don't clobber real data if a track already wrote it
            existing = pd.read_parquet(path)
            if len(existing) > 0:
                print(f"[00_setup] {fname}: has {len(existing)} rows, leaving as-is")
                continue
        empty_typed_frame(schema).to_parquet(path, index=False)
        print(f"[00_setup] froze empty contract: results/{fname}")


# --------------------------------------------------------------------------- #
# 6-7. Mock inputs for Track Tool (Stage 3) — 3 well-known targets            #
# --------------------------------------------------------------------------- #
# PTPN2, PTPN22, IL2RA: canonical autoimmune CD4 regulators. The mock ranking
# lets cell2network + ChEMBL run end-to-end before the real Stage 2 file exists.
MOCK_TARGETS = [
    # (disease, target, context, reversal_score, emp_p, direction, rank)
    ("RA", "PTPN2",  "stim48", 0.71, 0.002, "reverses", 1),
    ("RA", "PTPN22", "stim8",  0.63, 0.006, "reverses", 2),
    ("RA", "IL2RA",  "rest",  -0.58, 0.010, "worsens",  3),
    ("UC", "PTPN2",  "stim48", 0.66, 0.004, "reverses", 1),
    ("UC", "PTPN22", "stim8",  0.55, 0.012, "reverses", 2),
    ("UC", "IL2RA",  "rest",  -0.49, 0.021, "worsens",  3),
]

# Toy KD DEG lists (the perturb-atlas KD signature for each target). Signs are
# illustrative but biologically plausible: PTPN2/PTPN22 are phosphatases that
# restrain TCR/JAK-STAT signalling, so their KD *raises* activation/IFN genes.
MOCK_DEGS = {
    "PTPN2": [
        ("STAT1", 1.8, 1e-12), ("IFNG", 1.5, 1e-9), ("TBX21", 1.1, 1e-7),
        ("IL2RA", 0.9, 1e-6), ("CXCL10", 1.3, 1e-8), ("SOCS1", 0.7, 1e-5),
        ("FOXP3", -0.6, 1e-4), ("IL7R", -0.5, 1e-3),
    ],
    "PTPN22": [
        ("LCK", 1.2, 1e-8), ("ZAP70", 0.9, 1e-6), ("NFATC1", 1.0, 1e-6),
        ("IL2", 1.4, 1e-9), ("CD69", 1.1, 1e-7), ("TNF", 0.8, 1e-5),
        ("CTLA4", -0.7, 1e-4),
    ],
    "IL2RA": [
        ("FOXP3", -1.6, 1e-10), ("STAT5A", -1.2, 1e-8), ("IL2", -0.9, 1e-6),
        ("IKZF2", -0.8, 1e-5), ("CTLA4", -0.7, 1e-4), ("IFNG", 0.6, 1e-4),
        ("IL17A", 0.9, 1e-6),
    ],
}


def write_mock_inputs() -> None:
    ranking = pd.DataFrame(
        MOCK_TARGETS,
        columns=["disease", "target_gene", "context", "reversal_score",
                 "emp_p", "direction", "rank"],
    ).astype({
        "disease": "string", "target_gene": "string", "context": "string",
        "reversal_score": "float64", "emp_p": "float64",
        "direction": "string", "rank": "Int64",
    })
    rpath = os.path.join(RESULTS, "mock_reversal_ranking.parquet")
    ranking.to_parquet(rpath, index=False)
    print(f"[00_setup] mock ranking: {len(ranking)} rows -> results/{os.path.basename(rpath)}")

    deg_rows = []
    for target, degs in MOCK_DEGS.items():
        for gene, logfc, padj in degs:
            deg_rows.append((target, gene, logfc, padj))
    degs_df = pd.DataFrame(
        deg_rows, columns=["target_gene", "gene", "logFC", "padj"]
    ).astype({
        "target_gene": "string", "gene": "string",
        "logFC": "float64", "padj": "float64",
    })
    dpath = os.path.join(RESULTS, "mock_kd_degs.parquet")
    degs_df.to_parquet(dpath, index=False)
    print(f"[00_setup] mock KD DEGs: {len(degs_df)} rows -> results/{os.path.basename(dpath)}")


def main() -> None:
    print(f"[00_setup] repo root: {REPO_ROOT}")
    build_id_map()
    freeze_contracts()
    write_mock_inputs()
    print("[00_setup] done.")


if __name__ == "__main__":
    main()
