#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEF_FILE="$ROOT_DIR/container/cell2specificity_structure.def"
SIF_FILE="$ROOT_DIR/container/cell2specificity_structure.sif"
TCRDOCK_REPO="$ROOT_DIR/container/tcrdock_repo"
print_usage() {
  cat <<'EOF'
Simple container helper for cell2specificity_structure

Usage:
  ./container/build_and_run_container.sh build [--force]
  ./container/build_and_run_container.sh run [--cpu] -- <run_pipeline.py args>
  ./container/build_and_run_container.sh help

Examples:
  ./container/build_and_run_container.sh build

  ./container/build_and_run_container.sh run -- \
    --input-tsv /home/yzy21/yy/structure/tcrdock/dt/my_targets.tsv \
    --out-root /home/yzy21/yy/structure/tcrdock/dt_out/my_run \
    --data-dir /opt/tcrdock/params \
    --model-params /opt/tcrdock/params/tcrpmhc_run4_af_mhc_params_891.pkl \
    --model-prefix /opt/models/res_af2_v4_allimmrep \
    --output-csv /home/yzy21/yy/structure/tcrdock/dt_out/predictions/my_predictions.csv

Notes:
  - All models are now embedded in container (fully self-contained!)
  - run uses GPU by default (apptainer/singularity --nv). Add --cpu to disable.
  - Host paths for input/output are preserved inside the container.
EOF
}

detect_engine() {
  if command -v singularity >/dev/null 2>&1; then
    echo "singularity"
  elif command -v apptainer >/dev/null 2>&1; then
    echo "apptainer"
  else
    echo ""
  fi
}

prebuild_check() {
  if [[ ! -f "$TCRDOCK_REPO/setup_for_alphafold.py" || ! -d "$TCRDOCK_REPO/tcrdock" || ! -d "$TCRDOCK_REPO/alphafold" ]]; then
    echo "ERROR: $TCRDOCK_REPO is missing required files." >&2
    echo "       It must contain setup_for_alphafold.py, tcrdock/, and alphafold/." >&2
    exit 1
  fi
}

build_image() {
  local force_build="${1:-0}"
  local engine

  prebuild_check

  if [[ -f "$SIF_FILE" && "$force_build" != "1" ]]; then
    echo "Image already exists: $SIF_FILE"
    echo "Use build --force to rebuild."
    return
  fi

  engine="$(detect_engine)"
  if [[ -z "$engine" ]]; then
    echo "Neither apptainer nor singularity found in PATH." >&2
    exit 1
  fi

  echo "Building container with $engine from: $DEF_FILE"
  cd "$ROOT_DIR/container"

  # Create temp directory on RDS filesystem (has more space than /tmp)
  # xattr warnings during OCI extraction are harmless and can be ignored
  local BUILD_TMPDIR="$ROOT_DIR/container/.build_tmp"
  mkdir -p "$BUILD_TMPDIR"
  export SINGULARITY_TMPDIR="$BUILD_TMPDIR"
  export APPTAINER_TMPDIR="$BUILD_TMPDIR"

  "$engine" build "$SIF_FILE" "$DEF_FILE"
  
  # Clean up temp directory
  rm -rf "$BUILD_TMPDIR"

  echo "Build complete: $SIF_FILE"
}

run_pipeline_in_container() {
  local use_gpu=1
  local engine
  local run_args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --cpu)
        use_gpu=0
        shift
        ;;
      --)
        shift
        run_args=("$@")
        break
        ;;
      *)
        echo "Unknown run option: $1" >&2
        echo "Use -- before pipeline arguments." >&2
        exit 1
        ;;
    esac
  done

  if [[ ${#run_args[@]} -eq 0 ]]; then
    echo "No pipeline arguments provided." >&2
    print_usage
    exit 1
  fi

  engine="$(detect_engine)"
  if [[ -z "$engine" ]]; then
    echo "Neither apptainer nor singularity found in PATH." >&2
    exit 1
  fi

  if [[ ! -f "$SIF_FILE" ]]; then
    echo "Container image not found. Building it first..."
    build_image 0
  fi

  local engine_args=(run --bind "$ROOT_DIR:$ROOT_DIR")
  if [[ "$use_gpu" == "1" ]]; then
    engine_args+=(--nv)
  fi
  engine_args+=("$SIF_FILE")

  echo "Launching pipeline inside container..."
  echo "Command: $engine ${engine_args[*]} ${run_args[*]}"
  "$engine" "${engine_args[@]}" "${run_args[@]}"
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  build)
    force=0
    if [[ "${1:-}" == "--force" ]]; then
      force=1
      shift
    fi
    if [[ $# -gt 0 ]]; then
      echo "Unknown build option(s): $*" >&2
      exit 1
    fi
    build_image "$force"
    ;;
  run)
    run_pipeline_in_container "$@"
    ;;
  help|-h|--help)
    print_usage
    ;;
  *)
    echo "Unknown command: $cmd" >&2
    print_usage
    exit 1
    ;;
esac
