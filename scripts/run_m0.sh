#!/usr/bin/env bash
# M0 helper: run environment checks or the one-run timing in the WSL2 Python 3.13 venv.
# Usage:
#   bash scripts/run_m0.sh env
#   bash scripts/run_m0.sh timing
# Override the venv location with P215_VENV=/path/to/venv if needed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV="${P215_VENV:-$HOME/p215-venv313}"

if [ ! -f "$VENV/bin/activate" ]; then
  echo "Python venv not found at $VENV (set P215_VENV)" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$VENV/bin/activate"
SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"
NVIDIA_LIB_PATH="$(find "$SITE_PACKAGES/nvidia" -maxdepth 2 -type d -name lib | paste -sd:)"
export LD_LIBRARY_PATH="${NVIDIA_LIB_PATH}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"

MODE="${1:-env}"
shift || true
case "$MODE" in
  env)
    mkdir -p "$REPO_ROOT/results/env"
    pip freeze > "$REPO_ROOT/results/env/freeze_local.txt"
    nvidia-smi > "$REPO_ROOT/results/env/nvidia_smi_wsl.txt" 2>&1 || true
    python "$REPO_ROOT/scripts/m0_environment.py" | tee "$REPO_ROOT/results/env/gpu_check_wsl.txt"
    ;;
  timing)
    python "$REPO_ROOT/scripts/m0_timing.py" "$@"
    ;;
  *)
    echo "Usage: bash scripts/run_m0.sh [env|timing] [timing options]" >&2
    exit 2
    ;;
esac
