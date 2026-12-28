#!/usr/bin/env bash
# M2 helper for WSL2: set up the Python 3.13 venv + CUDA library path and run
# the diagnostic, the M2 FD001 seed-42 runner, or pytest.
# Usage:
#   bash scripts/run_m2.sh ranges
#   bash scripts/run_m2.sh fd001 [--force] [--arms arm1,arm2]
#   bash scripts/run_m2.sh tests -q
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
  ranges)
    python scripts/check_regime_ranges.py
    ;;
  fd001)
    python scripts/run_m2_fd001.py "$@"
    ;;
  tests)
    python -m pytest "$@"
    ;;
  *)
    echo "Usage: bash scripts/run_m2.sh [ranges|fd001 ...|tests ...]" >&2
    exit 2
    ;;
esac
