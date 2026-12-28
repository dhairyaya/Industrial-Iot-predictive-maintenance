#!/usr/bin/env bash
# M1 helper: run channel manifest, parity check, FD001 GPU check or tests in WSL2.
# Usage:
#   bash scripts/run_m1.sh channels
#   bash scripts/run_m1.sh parity
#   bash scripts/run_m1.sh fd001
#   bash scripts/run_m1.sh tests tests/test_cmapss.py tests/test_nasa_score.py tests/test_reproduce_seed42.py -q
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
cd "$REPO_ROOT"

MODE="${1:-}"
shift || true
case "$MODE" in
  channels)
    python scripts/build_channels.py
    ;;
  parity)
    python scripts/check_m1_parity.py
    ;;
  fd001)
    python scripts/run_m1_fd001.py "$@"
    ;;
  tests)
    python -m pytest "$@"
    ;;
  *)
    echo "Usage: bash scripts/run_m1.sh [channels|parity|fd001|tests ...]" >&2
    exit 2
    ;;
esac
