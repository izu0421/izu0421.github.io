#!/usr/bin/env python3
import argparse
import csv
import math
import re
from pathlib import Path
from typing import List

'''
Batched version of create_tcrdock_slurms.py: instead of 1 SLURM job per
complex, groups --batch_size complexes into one job requesting a single GPU,
and runs up to --parallel of them concurrently on that GPU (each capped to a
safe share of GPU memory via XLA_PYTHON_CLIENT_MEM_FRACTION/PREALLOCATE=false
-- these TCR:pMHC complexes are small, ~a few hundred residues, so a handful
of concurrent AlphaFold processes comfortably fits on one A100).

usage:
python create_tcrdock_batch_slurms.py --input_tsv dt/combined_immrep22_immrep23.tsv \
  --out_root dt_out/immrep22_immrep23_batched --slurm_dir immrep22_immrep23_batched \
  --batch_size 20 --parallel 4

to submit: for file in immrep22_immrep23_batched/batch_*.slurm; do sbatch $file; done
'''


def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return s[:150]


def is_already_done(job_dir: Path, job_name: str) -> bool:
    return len(list(job_dir.glob(f"pred_{job_name}*"))) > 0


def write_batch_slurm(
    slurm_path: Path,
    batch_dir: Path,
    entries: List[tuple],  # (job_dir, name)
    tcrdock_dir: Path,
    conda_env: str,
    data_dir: Path,
    model_params_pkl: Path,
    model_name: str,
    modules: List[str],
    parallel: int,
    time_limit: str,
):
    batch_name = batch_dir.name
    log_dir = batch_dir.parent / "log"
    log_dir.mkdir(exist_ok=True)

    module_lines = "\n".join([f"module load {m}" for m in modules])
    # leave headroom below an even 1/parallel split so processes that
    # transiently need a bit more (e.g. a longer peptide) don't OOM each other
    mem_fraction = round(0.9 / parallel, 3)

    targets_block_lines = []
    for job_dir, name in entries:
        targets_block_lines.append(f'"{job_dir}|{name}"')
    targets_block = "\n  ".join(targets_block_lines)

    slurm_text = f"""#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -p ampere
#SBATCH -A TEICHLAB-SL2-GPU
#SBATCH --ntasks-per-node={min(parallel * 2, 32)}
#SBATCH -t {time_limit}
#SBATCH -J {batch_name}
#SBATCH -e {log_dir}/%x.e%A_AF.err
#SBATCH -o {log_dir}/%x.o%A_AF.out

date

# --- Environment ---
. /etc/profile.d/modules.sh
module purge
{module_lines}

source ~/.bashrc
micromamba activate {conda_env}

TCRDOCK_DIR="{tcrdock_dir}"
DATA_DIR="{data_dir}"
MODEL_PARAMS_PKL="{model_params_pkl}"
MODEL_NAME="{model_name}"

# cap each concurrent process to a safe share of this GPU's memory instead of
# letting JAX preallocate ~90% of it on first process launch (which would
# starve every other concurrent process on the same GPU)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION={mem_fraction}

run_one() {{
  local job_dir="$1"
  local name="$2"
  if ls "$job_dir"/pred_"$name"* >/dev/null 2>&1; then
    echo "skipping $name, already done"
    return 0
  fi
  mkdir -p "$job_dir/setup"
  python "$TCRDOCK_DIR/setup_for_alphafold.py" --num_runs 1 \\
    --targets_tsvfile "$job_dir/target.tsv" \\
    --output_dir "$job_dir/setup" \\
    > "$job_dir/setup.log" 2>&1
  python "$TCRDOCK_DIR/run_prediction.py" --verbose \\
    --targets "$job_dir/setup/targets.tsv" \\
    --outfile_prefix "$job_dir/pred_$name" \\
    --model_names "$MODEL_NAME" \\
    --data_dir "$DATA_DIR" \\
    --model_params_files "$MODEL_PARAMS_PKL" \\
    > "$job_dir/predict.log" 2>&1
  echo "=== done $name (exit $?) ==="
}}
export -f run_one

ENTRIES=(
  {targets_block}
)

PARALLEL={parallel}
for entry in "${{ENTRIES[@]}}"; do
  job_dir="${{entry%%|*}}"
  name="${{entry##*|}}"
  run_one "$job_dir" "$name" &
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do
    wait -n
  done
done
wait

echo "=== batch {batch_name} done ==="
date
"""
    slurm_path.write_text(slurm_text)


def main():
    ap = argparse.ArgumentParser(description="Generate batched SLURM jobs for TCRdock (N complexes per GPU job, run concurrently).")
    ap.add_argument("--input_tsv", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--slurm_dir", default="slurms_batched")
    ap.add_argument("--batch_size", type=int, default=20)
    ap.add_argument("--parallel", type=int, default=4, help="concurrent processes sharing the single GPU per job")
    ap.add_argument("--time", default="02:00:00", help="SLURM wall time per batch job")
    ap.add_argument("--tcrdock_dir", default="/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock/")
    ap.add_argument("--data_dir", default="/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock/params")
    ap.add_argument("--model_params_pkl", default="/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock/params/tcrpmhc_run4_af_mhc_params_891.pkl")
    ap.add_argument("--conda_env", default="tcrdock")
    ap.add_argument("--model_name", default="model_2_ptm_ft4")
    ap.add_argument("--modules", nargs="*", default=["cuda/11.8", "cudnn/8.9_cuda-11.8"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    slurm_dir = Path(args.slurm_dir).resolve()
    slurm_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "log").mkdir(exist_ok=True)

    with open(args.input_tsv, 'r') as f:
        reader = csv.DictReader(f, delimiter='\t')
        header = reader.fieldnames
        rows = list(reader)

    pending = []
    for i, row in enumerate(rows):
        raw_name = row.get('complex_name', f"row_{i}")
        name = safe_name(raw_name)
        job_dir = out_root / name
        if job_dir.exists() and is_already_done(job_dir, name) and not args.force:
            continue
        job_dir.mkdir(parents=True, exist_ok=True)
        target_tsv = job_dir / "target.tsv"
        with open(target_tsv, 'w') as out_f:
            writer = csv.DictWriter(out_f, fieldnames=header, delimiter='\t')
            writer.writeheader()
            writer.writerow(row)
        pending.append((job_dir.resolve(), name))

    print(f"{len(pending)} / {len(rows)} complexes need modeling")

    n_batches = math.ceil(len(pending) / args.batch_size)
    for b in range(n_batches):
        entries = pending[b * args.batch_size:(b + 1) * args.batch_size]
        batch_name = f"batch_{b:04d}"
        batch_dir = out_root / batch_name
        batch_dir.mkdir(exist_ok=True)
        slurm_path = slurm_dir / f"{batch_name}.slurm"
        write_batch_slurm(
            slurm_path=slurm_path,
            batch_dir=batch_dir,
            entries=entries,
            tcrdock_dir=Path(args.tcrdock_dir).resolve(),
            conda_env=args.conda_env,
            data_dir=Path(args.data_dir).resolve(),
            model_params_pkl=Path(args.model_params_pkl).resolve(),
            model_name=args.model_name,
            modules=args.modules,
            parallel=args.parallel,
            time_limit=args.time,
        )

    print(f"wrote {n_batches} batch .slurm files to {slurm_dir}")


if __name__ == "__main__":
    main()
