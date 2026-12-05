#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


FEATURES = [
    "pmhc_tcr_pae",
    "model_2_ptm_ft4_plddt",
    "model_2_ptm_ft4_pae",
    "model_2_ptm_ft4_plddt_0",
    "model_2_ptm_ft4_pae_0_0",
    "model_2_ptm_ft4_pae_0_1",
    "model_2_ptm_ft4_pae_0_2",
    "model_2_ptm_ft4_pae_0_3",
    "model_2_ptm_ft4_plddt_1",
    "model_2_ptm_ft4_pae_1_0",
    "model_2_ptm_ft4_pae_1_1",
    "model_2_ptm_ft4_pae_1_2",
    "model_2_ptm_ft4_pae_1_3",
    "model_2_ptm_ft4_plddt_2",
    "model_2_ptm_ft4_pae_2_0",
    "model_2_ptm_ft4_pae_2_1",
    "model_2_ptm_ft4_pae_2_2",
    "model_2_ptm_ft4_pae_2_3",
    "model_2_ptm_ft4_plddt_3",
    "model_2_ptm_ft4_pae_3_0",
    "model_2_ptm_ft4_pae_3_1",
    "model_2_ptm_ft4_pae_3_2",
    "model_2_ptm_ft4_pae_3_3",
]


def load_rf_ensemble(prefix: Path):
    models = joblib.load(prefix.with_suffix(".joblib"))
    meta = json.loads(prefix.with_suffix(".meta.json").read_text())
    features = meta.get("features", FEATURES)
    return models, features


def predict_with_ensemble(models, df: pd.DataFrame, features, threshold: float):
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    x_new = df[features]
    probas = np.vstack([m.predict_proba(x_new)[:, 1] for m in models])
    p = probas.mean(axis=0)
    yhat = (p >= threshold).astype(int)
    return p, yhat


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Run EBV/flu restricted motif predictions from "
            "4_3_deploy_models_on_EBV_flu_restricted_motifs.ipynb"
        )
    )
    ap.add_argument(
        "--input-tsv",
        default="BEAM_comparison/dt/restricted_motifs_results_combined_w_pae.tsv",
        help="Input TSV with AF2/tcrdock-derived features.",
    )
    ap.add_argument(
        "--model-prefix",
        default="BEAM_comparison/dt_out/res_af2_v2_lowFNR",
        help="Prefix to model artifacts (*.joblib, *.meta.json).",
    )
    ap.add_argument(
        "--output-csv",
        default=(
            "BEAM_comparison/dt_out/predictions/"
            "EBV_CMV_flue_restricted_motifs_results_combined_w_pae_wPredictions.csv"
        ),
        help="Output CSV for predictions and merged metadata.",
    )
    ap.add_argument(
        "--metadata-sampled",
        default=(
            "BEAM_comparison/dt/"
            "tcr_pMHC_CMV_EBV_flu_restricted_motifs_sampled_2_nonBEAM_TCRs_per_motif.csv"
        ),
        help="Optional metadata table used in the notebook.",
    )
    ap.add_argument(
        "--metadata-assignment",
        default="BEAM_comparison/dt/tcr_pMHC_CMV_EBV_flu_restricted_motifs_assignment.csv",
        help="Optional motif assignment table used to compute in_beam.",
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for binary label.",
    )
    ap.add_argument(
        "--neg-id-start",
        type=int,
        default=36389,
        help="Start ID (inclusive) of negative controls used for c2t_binder flag.",
    )
    ap.add_argument(
        "--neg-id-end",
        type=int,
        default=36496,
        help="End ID (inclusive) of negative controls used for c2t_binder flag.",
    )
    args = ap.parse_args()

    input_tsv = Path(args.input_tsv)
    model_prefix = Path(args.model_prefix)
    output_csv = Path(args.output_csv)
    metadata_sampled = Path(args.metadata_sampled)
    metadata_assignment = Path(args.metadata_assignment)

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    models, model_features = load_rf_ensemble(model_prefix)
    df = pd.read_csv(input_tsv, sep="\t")

    if "sample_id" not in df.columns:
        raise ValueError("Input must include a 'sample_id' column.")

    df["id"] = df["sample_id"].astype(str).str.split("_").str[0]
    id_values = pd.to_numeric(df["id"], errors="coerce")
    negative_ids = set(range(args.neg_id_start, args.neg_id_end + 1))
    df["c2t_binder"] = ~id_values.isin(negative_ids)

    p, yhat = predict_with_ensemble(models=models, df=df, features=model_features, threshold=args.threshold)
    df["prediction"] = p
    df["prediction_yhat"] = yhat

    # Notebook merge 1: sampled metadata.
    if metadata_sampled.exists():
        df_meta = pd.read_csv(metadata_sampled)
        if "sampled_2_nonBEAM_TCRs_per_motif" in df_meta.columns:
            df_meta = df_meta[df_meta["sampled_2_nonBEAM_TCRs_per_motif"] == True]

        sampled_cols = {"vj_aa", "vdj_aa", "Peptide"}
        if sampled_cols.issubset(df_meta.columns) and {"cdr3a", "cdr3b", "peptide"}.issubset(df.columns):
            df_meta["tpm_id"] = (
                df_meta["vj_aa"].astype(str)
                + "_"
                + df_meta["vdj_aa"].astype(str)
                + "_"
                + df_meta["Peptide"].astype(str)
            )
            df["tpm_id"] = (
                df["cdr3a"].astype(str)
                + "_"
                + df["cdr3b"].astype(str)
                + "_"
                + df["peptide"].astype(str)
            )
            df = df.merge(df_meta, on="tpm_id", how="outer")

    # Notebook merge 2: assignment metadata + in_beam flag.
    if metadata_assignment.exists() and {"motif", "peptide"}.issubset(df.columns):
        df_assign = pd.read_csv(metadata_assignment)
        if {"motif", "majority_beam_epitope"}.issubset(df_assign.columns):
            df_assign["motif_epitope"] = (
                df_assign["motif"].astype(str)
                + "_"
                + df_assign["majority_beam_epitope"].astype(str)
            )
            df["motif_epitope"] = (
                df["motif"].fillna(0).astype(int).astype(str)
                + "_"
                + df["peptide"].astype(str)
            )
            df["in_beam"] = df["motif_epitope"].isin(df_assign["motif_epitope"])

    df.to_csv(output_csv, index=False)
    print(f"Wrote predictions to: {output_csv}")
    print(f"Rows: {len(df)}")


if __name__ == "__main__":
    main()
