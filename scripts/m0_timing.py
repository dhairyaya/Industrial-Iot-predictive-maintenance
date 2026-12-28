"""M0 timing: run one BiLSTM training run (seed 42) and write a JSON record.

The wrapper ``bash scripts/run_m0.sh timing`` activates the Python 3.13 venv
and exposes the pip-installed NVIDIA CUDA/cuDNN libraries to TensorFlow. The
timed call is the existing training procedure, unmodified:
``train_model.train_and_evaluate(seed=42, epochs=40, architecture='bilstm')``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import train_model as tm  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Time one seed-42 BiLSTM training run.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=tm.EPOCHS)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow timing on CPU when no GPU is visible (do not use for M0 acceptance).",
    )
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not args.allow_cpu:
        raise SystemExit(
            "No TensorFlow GPU is visible; M0 requires the RTX 4050 under WSL2. "
            "Fix the CUDA/cuDNN library path before timing."
        )

    gpu_details = []
    for gpu in gpus:
        try:
            gpu_details.append(tf.config.experimental.get_device_details(gpu))
        except Exception as exc:  # pragma: no cover - diagnostic only
            gpu_details.append({"error": repr(exc)})

    expected_metrics = json.loads(
        (REPO_ROOT / "model_metrics.json").read_text(encoding="utf-8")
    )

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    model, scaler, produced, history = tm.train_and_evaluate(
        seed=args.seed,
        epochs=args.epochs,
        architecture="bilstm",
    )
    wall_clock_seconds = time.perf_counter() - t0
    finished_at = datetime.now(timezone.utc).isoformat()

    weight_devices: list[str] = []
    for variable in getattr(model, "weights", []):
        try:
            weight_devices.append(str(variable.device))
        except Exception:
            try:
                weight_devices.append(str(variable.value.device))
            except Exception:
                pass

    record = {
        "milestone": "M0",
        "description": "One BiLSTM training run for seed 42 using the existing training procedure",
        "seed": args.seed,
        "architecture": "bilstm",
        "max_epochs": args.epochs,
        "timed_call": "train_model.train_and_evaluate(seed=42, epochs=40, architecture='bilstm')",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "wall_clock_seconds": round(wall_clock_seconds, 3),
        "device_used": "GPU:0" if gpus else "CPU",
        "gpu_devices": [device.name for device in gpus],
        "gpu_details": gpu_details,
        "weight_devices": sorted(set(weight_devices)),
        "tensorflow_version": tf.__version__,
        "python_version": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "best_epochs": produced["best_epochs"],
        "train_window_rmse": produced["train_window_rmse"],
        "validation_window_rmse": produced["validation_window_rmse"],
        "metrics_capped": produced["metrics_capped"],
        "metrics_uncapped": produced["metrics_uncapped"],
        "model_metrics_seed42_capped": expected_metrics["metrics_capped"],
        "model_metrics_seed42_uncapped": expected_metrics["metrics_uncapped"],
        "matches_committed_capped": produced["metrics_capped"] == expected_metrics["metrics_capped"],
        "matches_committed_uncapped": produced["metrics_uncapped"] == expected_metrics["metrics_uncapped"],
        "history_epochs_run": len(history.get("loss", [])),
    }

    env_dir = REPO_ROOT / "results" / "env"
    v2_dir = REPO_ROOT / "results" / "v2"
    env_dir.mkdir(parents=True, exist_ok=True)
    v2_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, indent=2) + "\n"
    (env_dir / "m0_timing_seed42.json").write_text(payload, encoding="utf-8")
    (v2_dir / "m0_timing_seed42.json").write_text(payload, encoding="utf-8")

    print("=== M0 BiLSTM timing (seed 42) ===")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
