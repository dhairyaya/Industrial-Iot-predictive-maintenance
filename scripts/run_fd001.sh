#!/usr/bin/env bash
# M3 resumable FD001 five-seed driver (WSL2 GPU venv).
# Seeds 42-46 x nine M2 arms; verified M2 seed-42 rows are reused.
# Each completed (arm, seed) row is checkpointed immediately under
# results/v2/m3_checkpoints/ and skipped on resume.
#
# Usage:
#   bash scripts/run_fd001.sh                  # run/resume all 45 runs
#   bash scripts/run_fd001.sh --assemble-only  # rebuild JSON from checkpoints
#   bash scripts/run_fd001.sh --seeds 42       # debug/resume subset
# Any arguments are forwarded to scripts/run_m3_fd001.py.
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
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export PYTHONUNBUFFERED=1

cd "$REPO_ROOT"
exec python scripts/run_m3_fd001.py "$@"
