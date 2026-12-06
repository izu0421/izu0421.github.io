#!/usr/bin/env python3
"""
cell2specificity_structure pipeline
====================================
Single entry-point that chains:
  1.  Per-row TCRdock structure prediction
        setup_for_alphafold.py  →  run_prediction.py   (run inside this container)
  2.  Gather per-row *_final.tsv files into one flat TSV
  3.  Add pmhc_tcr_pae scores  (add_pmhc_tcr_pae_to_tsvfile.py from TCRdock repo)
  4.  RF ensemble prediction   (extracted from 4_3_deploy_models_on_EBV_flu_restricted_motifs.ipynb)

Usage
-----
python run_pipeline.py \\
    --input-tsv    /data/tcrdock/dt/my_targets.tsv \\
    --out-root     /data/tcrdock/dt_out/my_run \\
    --data-dir     /data/tcrdock_repo/params \\
    --model-params /data/tcrdock_repo/params/tcrpmhc_run4_af_mhc_params_891.pkl \\
    --model-prefix /data/BEAM_comparison/dt_out/res_af2_v4_allimmrep \\
    --output-csv   /data/BEAM_comparison/dt_out/predictions/my_predictions.csv \\
    [--tcrdock-dir /opt/tcrdock]              # default; override only if needed \\
    [--metadata-sampled  /data/BEAM_comparison/dt/tcr_pMHC_..._sampled.csv] \\
    [--metadata-assignment /data/BEAM_comparison/dt/tcr_pMHC_..._assignment.csv] \\
    [--model-name model_2_ptm_ft4] \\
    [--num-runs 1] \\
    [--threshold 0.5] \\
    [--neg-id-start 36389] \\
    [--neg-id-end 36496] \\
    [--workers 1]        # parallel prediction jobs
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Defaults matching create_tcrdock_slurms.py
# ---------------------------------------------------------------------------
DEFAULT_MODEL_NAME = "model_2_ptm_ft4"
DEFAULT_NUM_RUNS = 1
DEFAULT_THRESHOLD = 0.5

RF_FEATURES = [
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return s[:150]


def is_already_done(job_dir: Path, job_name: str) -> bool:
    return len(list(job_dir.glob(f"pred_{job_name}*"))) > 0


def run_cmd(cmd: List[str], label: str) -> None:
    print(f"[{label}] Running: {' '.join(str(c) for c in cmd)}", flush=True)
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        print(f"[{label}] FAILED (exit {result.returncode})", file=sys.stderr)
        raise SystemExit(result.returncode)


# ---------------------------------------------------------------------------
# Step 1 – run TCRdock structure prediction for a single row
# ---------------------------------------------------------------------------

def predict_one_row(
    *,
    row: dict,
    header: List[str],
    out_root: Path,
    tcrdock_dir: Path,
    data_dir: Path,
    model_params_pkl: Path,
    model_name: str,
    num_runs: int,
    force: bool,
) -> Path:
    # Use complex_name if present, otherwise fall back to sample_id or id
    raw_name = row.get("complex_name") or row.get("sample_id") or row.get("id") or "row"
    name = safe_name(raw_name)
    job_dir = out_root / name

    if job_dir.exists() and is_already_done(job_dir, name) and not force:
        print(f"[tcrdock] Skipping {name}: results already exist", flush=True)
        return job_dir

    job_dir.mkdir(parents=True, exist_ok=True)
    setup_dir = job_dir / "setup"
    setup_dir.mkdir(exist_ok=True)

    # Write single-row target TSV
    target_tsv = job_dir / "target.tsv"
    with open(target_tsv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, delimiter="\t")
        writer.writeheader()
        writer.writerow(row)

    pred_out_prefix = job_dir / f"pred_{name}"
    gen_targets = setup_dir / "targets.tsv"

    run_cmd(
        [
            sys.executable,
            str(tcrdock_dir / "setup_for_alphafold.py"),
            "--num_runs", str(num_runs),
            "--targets_tsvfile", str(target_tsv),
            "--output_dir", str(setup_dir),
        ],
        label=f"setup {name}",
    )

    run_cmd(
        [
            sys.executable,
            str(tcrdock_dir / "run_prediction.py"),
            "--verbose",
            "--targets", str(gen_targets),
            "--outfile_prefix", str(pred_out_prefix),
            "--model_names", model_name,
            "--data_dir", str(data_dir),
            "--model_params_files", str(model_params_pkl),
        ],
        label=f"predict {name}",
    )

    return job_dir


# ---------------------------------------------------------------------------
# Step 2 – gather *_final.tsv files from all job subdirectories
# ---------------------------------------------------------------------------

def gather_results(out_root: Path) -> pd.DataFrame:
    dfs = []
    for sub in sorted(out_root.iterdir()):
        if not sub.is_dir() or sub.name == "log":
            continue
        for f in sub.glob("*_final.tsv"):
            dfs.append(pd.read_csv(f, sep="\t", index_col=0))
    if not dfs:
        raise ValueError(f"No *_final.tsv files found under {out_root}")
    return pd.concat(dfs, ignore_index=True)


# ---------------------------------------------------------------------------
# Step 3 – add pmhc_tcr_pae scores via TCRdock helper script
# ---------------------------------------------------------------------------

def add_pae_scores(df: pd.DataFrame, tcrdock_dir: Path, tmp_path: Path) -> pd.DataFrame:
    pae_script = tcrdock_dir / "add_pmhc_tcr_pae_to_tsvfile.py"
    if not pae_script.exists():
        print(
            f"[pae] WARNING: {pae_script} not found – skipping PAE annotation. "
            "pmhc_tcr_pae column will be absent.",
            file=sys.stderr,
        )
        return df

    in_tsv = tmp_path / "gathered.tsv"
    out_tsv = tmp_path / "gathered_w_pae.tsv"
    df.to_csv(in_tsv, sep="\t", index=False)

    run_cmd(
        [
            sys.executable,
            str(pae_script),
            "--infile", str(in_tsv),
            "--outfile", str(out_tsv),
            "--clobber",
        ],
        label="add_pae",
    )

    return pd.read_csv(out_tsv, sep="\t")


# ---------------------------------------------------------------------------
# Step 4 – RF ensemble prediction
# ---------------------------------------------------------------------------

def load_rf_ensemble(prefix: Path):
    models = joblib.load(prefix.with_suffix(".joblib"))
    meta_path = prefix.with_suffix(".meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        features = meta.get("features", RF_FEATURES)
    else:
        print(f"[rf] No meta.json found at {meta_path}, using default features.", flush=True)
        features = RF_FEATURES
    return models, features


def predict_with_ensemble(models, features, df: pd.DataFrame, threshold: float):
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    x = df[features]
    probas = np.vstack([m.predict_proba(x)[:, 1] for m in models])
    p = probas.mean(axis=0)
    return p, (p >= threshold).astype(int)


def run_rf_prediction(
    *,
    df: pd.DataFrame,
    model_prefix: Path,
    output_csv: Path,
    threshold: float,
) -> None:
    models, features = load_rf_ensemble(model_prefix)

    if "sample_id" not in df.columns:
        raise ValueError("Gathered data must include a 'sample_id' column.")

    p, yhat = predict_with_ensemble(models=models, features=features, df=df, threshold=threshold)
    df["prediction"] = p
    df["prediction_yhat"] = yhat

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"[predict] Wrote {len(df)} rows → {output_csv}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="End-to-end TCRdock → RF prediction pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # TCRdock structure prediction
    ap.add_argument("--input-tsv", required=True, help="Master TSV of target TCR-pMHC complexes.")
    ap.add_argument("--out-root", required=True, help="Directory to write per-row prediction results.")
    ap.add_argument("--tcrdock-dir", default="/opt/tcrdock", help="Path to TCRdock repo (baked into the container at /opt/tcrdock; override only if needed).")
    ap.add_argument("--data-dir", required=True, help="AlphaFold params directory.")
    ap.add_argument("--model-params", required=True, help="Path to tcrpmhc model params .pkl file.")
    ap.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    ap.add_argument("--workers", type=int, default=1, help="Parallel prediction jobs (use 1 on GPU nodes).")
    ap.add_argument("--force", action="store_true", help="Re-run even if results already exist.")

    # RF prediction
    ap.add_argument("--model-prefix", required=True, help="Prefix for RF ensemble files (*.joblib, *.meta.json).")
    ap.add_argument("--output-csv", required=True, help="Output CSV for final predictions.")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)

    # Skip flags
    ap.add_argument("--skip-structure", action="store_true", help="Skip structure prediction (use existing out-root results).")
    ap.add_argument("--skip-predict", action="store_true", help="Skip RF prediction step.")

    return ap.parse_args()


def main():
    args = parse_args()


    input_tsv = Path(args.input_tsv)
    out_root = Path(args.out_root)
    data_dir = Path(args.data_dir)
    model_params_pkl = Path(args.model_params)
    tcrdock_dir = Path(args.tcrdock_dir)
    model_prefix = Path(args.model_prefix)
    output_csv = Path(args.output_csv)

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "log").mkdir(exist_ok=True)

    # Step 1: structure prediction
    if not args.skip_structure:
        with open(input_tsv, newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            header = reader.fieldnames
            rows = list(reader)

        def _predict(row):
            return predict_one_row(
                row=row,
                header=header,
                out_root=out_root,
                tcrdock_dir=tcrdock_dir,
                data_dir=data_dir,
                model_params_pkl=model_params_pkl,
                model_name=args.model_name,
                num_runs=args.num_runs,
                force=args.force,
            )

        if args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(_predict, r): r for r in rows}
                for fut in as_completed(futures):
                    fut.result()
        else:
            for row in rows:
                _predict(row)

    # Step 2: gather results
    if args.skip_predict:
        print("[pipeline] Skipping RF prediction step.")
        return

    print("[gather] Collecting *_final.tsv files …", flush=True)
    df = gather_results(out_root)
    print(f"[gather] {len(df)} rows collected.", flush=True)

    # Merge sample_id from input TSV if not already present
    if "sample_id" not in df.columns:
        df_input = pd.read_csv(input_tsv, sep="\t")
        if "sample_id" in df_input.columns:
            merge_cols = [c for c in df_input.columns if c in df.columns and c != "sample_id"]
            df = df.merge(df_input[merge_cols + ["sample_id"]], on=merge_cols, how="left")
        else:
            # Fall back: use targetid as sample_id
            df["sample_id"] = df["targetid"]

    # Step 3: add PAE scores
    df = add_pae_scores(df, tcrdock_dir=tcrdock_dir, tmp_path=out_root)

    # Step 4: RF prediction
    run_rf_prediction(
        df=df,
        model_prefix=model_prefix,
        output_csv=output_csv,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
