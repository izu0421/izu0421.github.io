#!/usr/bin/env python3
import argparse
from pathlib import Path
import re
import subprocess
import csv
from typing import List


'''
usage: 

python create_tcrdock_slurms.py --input_tsv dt/outstanding_runs/SARS_CoV_2_enriched_4001_4500.tsv --out_root dt_out --slurm_dir slurms

python create_tcrdock_slurms.py --input_tsv dt/SARS_CoV_2_enriched_4001_5500_2376_4752.tsv --out_root dt_out/SARS_CoV_2_enriched_4001_5500_2376_4752 --slurm_dir slurms_lorenz

to submit: for file in slurms/row_*.slurm; do sbatch $file; done

queues: 
TEICHMANN-SL3-GPU
TEICHLAB-SL2-GPU
POLONIUS-TEICHMANN-SL3-GPU
'''
def safe_name(name: str) -> str:
    """Make a filesystem/job-safe name."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return s[:150]

def is_already_done(job_dir: Path, job_name: str) -> bool:
    """Check if the prediction already exists by looking for the output prefix."""
    prediction_files = list(job_dir.glob(f"pred_{job_name}*"))
    return len(prediction_files) > 0

def write_slurm(
    slurm_path: Path,
    tcrdock_dir: Path,
    target_tsv: Path, 
    job_dir: Path,    
    conda_env: str,
    data_dir: Path,
    model_params_pkl: Path,
    model_name: str,
    modules: List[str],
):
    job_name = job_dir.name
    setup_dir = job_dir / "setup"
    pred_out_prefix = job_dir / f"pred_{job_name}"
    gen_targets = setup_dir / "targets.tsv"
    
    # Create the log directory inside out_root if it doesn't exist
    log_dir = job_dir.parent / "log"
    log_dir.mkdir(exist_ok=True)

    module_lines = "\n".join([f"module load {m}" for m in modules])

    slurm_text = f"""#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -p ampere
#SBATCH -A TEICHLAB-SL2-GPU
#SBATCH --ntasks-per-node=2
#SBATCH -t 00:08:00
#SBATCH -J {job_name}
#SBATCH -e {log_dir}/%x.e%A_AF.err
#SBATCH -o {log_dir}/%x.o%A_AF.out

date

# --- Environment ---
. /etc/profile.d/modules.sh
module purge
{module_lines}
# export PATH="/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/bin:$PATH"
# eval "$(micromamba shell hook -s bash)"

source ~/.bashrc

micromamba activate {conda_env}

set -eo pipefail

# --- Workspace ---
TCRDOCK_DIR="{tcrdock_dir}"
TARGET_TSV="{target_tsv}"
SETUP_DIR="{setup_dir}"

mkdir -p "$SETUP_DIR"

echo "=== Running setup_for_alphafold.py ==="
python ${{TCRDOCK_DIR}}/setup_for_alphafold.py --num_runs 1 \\
  --targets_tsvfile "$TARGET_TSV" \\
  --output_dir "$SETUP_DIR"

echo "=== Running run_prediction.py ==="
python ${{TCRDOCK_DIR}}/run_prediction.py --verbose \\
  --targets "{gen_targets}" \\
  --outfile_prefix "{pred_out_prefix}" \\
  --model_names "{model_name}" \\
  --data_dir "{data_dir}" \\
  --model_params_files "{model_params_pkl}"

echo "=== Done ==="

date
"""
    slurm_path.write_text(slurm_text)

def main():
    ap = argparse.ArgumentParser(description="Generate specialized SLURM jobs for TCRdock.")
    ap.add_argument("--input_tsv", required=True, help="The master TSV file.")
    ap.add_argument("--out_root", required=True, help="Where to dump results.")
    
    # Updated defaults based on your environment
    ap.add_argument("--tcrdock_dir", default="/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock/", help="TCRdock repo path.")
    ap.add_argument("--data_dir", default="/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock/params", help="AlphaFold params directory.")
    ap.add_argument("--model_params_pkl", default="/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock/params/tcrpmhc_run4_af_mhc_params_891.pkl", help="Path to the model params pkl.")
    
    ap.add_argument("--slurm_dir", default="slurms", help="Folder to save .slurm scripts.")
    ap.add_argument("--conda_env", default="tcrdock")
    ap.add_argument("--model_name", default="model_2_ptm_ft4")
    ap.add_argument("--modules", nargs="*", default=["cuda/11.8", "cudnn/8.9_cuda-11.8"])
    ap.add_argument("--submit", action="store_true", help="Submit jobs immediately.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing results.")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    slurm_dir = Path(args.slurm_dir).resolve()
    slurm_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    # Ensure the log folder for SBATCH exists in the output root
    (out_root / "log").mkdir(exist_ok=True)

    with open(args.input_tsv, 'r') as f:
        reader = csv.DictReader(f, delimiter='\t')
        header = reader.fieldnames
        
        for i, row in enumerate(reader):
            raw_name = row.get('complex_name', f"row_{i}")
            name = safe_name(raw_name)
            job_dir = out_root / name
            
            # --- Resume Logic ---
            if job_dir.exists() and is_already_done(job_dir, name) and not args.force:
                print(f"⏭️  Skipping {name}: Results found in {job_dir}")
                continue

            job_dir.mkdir(parents=True, exist_ok=True)
            target_tsv = job_dir / "target.tsv"
            with open(target_tsv, 'w') as out_f:
                writer = csv.DictWriter(out_f, fieldnames=header, delimiter='\t')
                writer.writeheader()
                writer.writerow(row)

            slurm_path = slurm_dir / f"{name}.slurm"
            write_slurm(
                slurm_path=slurm_path,
                tcrdock_dir=Path(args.tcrdock_dir).resolve(),
                target_tsv=target_tsv.resolve(),
                job_dir=job_dir.resolve(),
                conda_env=args.conda_env,
                data_dir=Path(args.data_dir).resolve(),
                model_params_pkl=Path(args.model_params_pkl).resolve(),
                model_name=args.model_name,
                modules=args.modules,
            )

#             print(f"📂 Prepared: {name}")
            
            if args.submit:
                subprocess.run(["sbatch", str(slurm_path)], check=True)

if __name__ == "__main__":
    main()