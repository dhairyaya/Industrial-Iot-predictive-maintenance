"""M1 FD001 acceptance run: refactored training on GPU, seed 42.

Records per-epoch wall-clock time, op-determinism status, cuDNN diagnostic,
WSL2 memory/CPU, and compares the result with the M0 GPU timing run.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import evaluate  # noqa: E402
import train_model as tm  # noqa: E402

V2_DIR = REPO_ROOT / "results" / "v2"
M0_TIMING_PATH = REPO_ROOT / "results" / "env" / "m0_timing_seed42.json"


def _summarize_epochs(times: list[float]) -> dict:
    values = [float(value) for value in times]
    array = np.asarray(values, dtype=float)
    return {
        "n_epochs": len(values),
        "total_seconds": round(float(array.sum()), 3) if len(values) else 0.0,
        "mean_seconds": round(float(array.mean()), 4) if len(values) else None,
        "median_seconds": round(float(np.median(array)), 4) if len(values) else None,
        "min_seconds": round(float(array.min()), 4) if len(values) else None,
        "max_seconds": round(float(array.max()), 4) if len(values) else None,
        "per_epoch_seconds": [round(value, 4) for value in values],
    }


def _capture_command(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=15, check=False
        )
    except Exception:
        return None
    return (completed.stdout or completed.stderr).rstrip()


def _lstm_layer_diagnostics(model) -> list[dict]:
    diagnostics = []
    for index, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.layers.Bidirectional):
            inner = layer.forward_layer
            layer_type = "Bidirectional"
        elif isinstance(layer, tf.keras.layers.LSTM):
            inner = layer
            layer_type = "LSTM"
        else:
            continue
        activation = getattr(inner, "activation", None)
        rec_activation = getattr(inner, "recurrent_activation", None)
        diagnostics.append(
            {
                "layer_index": index,
                "layer_type": layer_type,
                "inner_class": type(inner).__name__,
                "units": int(inner.units),
                "return_sequences": bool(inner.return_sequences),
                "recurrent_dropout": float(inner.recurrent_dropout),
                "dropout": float(inner.dropout),
                "unroll": bool(inner.unroll),
                "use_cudnn": inner.use_cudnn,
                "activation": getattr(activation, "__name__", str(activation)),
                "recurrent_activation": getattr(
                    rec_activation, "__name__", str(rec_activation)
                ),
            }
        )
    return diagnostics


def main() -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise SystemExit(
            "No TensorFlow GPU is visible; run M1 FD001 check with scripts/run_m1.sh fd001"
        )
    gpu_details = []
    for gpu in gpus:
        try:
            gpu_details.append(tf.config.experimental.get_device_details(gpu))
        except Exception as exc:  # pragma: no cover - diagnostic only
            gpu_details.append({"error": repr(exc)})

    # Diagnostic only: count calls into Keras' cuDNN LSTM path during tracing.
    import keras.src.backend.tensorflow.rnn as keras_tf_rnn

    cudnn_calls = {"count": 0}
    original_cudnn_lstm = keras_tf_rnn._cudnn_lstm

    def counted_cudnn_lstm(*args, **kwargs):
        cudnn_calls["count"] += 1
        return original_cudnn_lstm(*args, **kwargs)

    keras_tf_rnn._cudnn_lstm = counted_cudnn_lstm

    free_h = _capture_command(["free", "-h"])
    nproc_raw = _capture_command(["nproc"])
    try:
        nproc = int((nproc_raw or "").strip())
    except ValueError:
        nproc = None
    wsl_system_lines = [
        "$ free -h",
        free_h or "<unavailable>",
        "$ nproc",
        nproc_raw or "<unavailable>",
    ]
    (V2_DIR / "m1_wsl_system.txt").write_text(
        "\n".join(wsl_system_lines) + "\n", encoding="utf-8"
    )

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    # Same call as M0, now routed through cmapss + protocol.
    model, _scaler, produced, _history = tm.train_and_evaluate(
        seed=42,
        epochs=40,
        architecture="bilstm",
        subset="FD001",
        rul_cap=125,
        sequence_length=30,
        # M1 used one scaler fitted on all training engines before the split.
        fold_only_preprocessing=False,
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

    m0 = json.loads(M0_TIMING_PATH.read_text(encoding="utf-8"))
    metric_keys = ("rmse", "mae", "r2_score", "nasa_score")
    comparison = {
        "m0_run_file": "results/env/m0_timing_seed42.json",
        "m0_best_epochs": m0["best_epochs"],
        "m1_best_epochs": produced["best_epochs"],
        "best_epochs_match": m0["best_epochs"] == produced["best_epochs"],
        "m0_metrics_capped": m0["metrics_capped"],
        "m1_metrics_capped": produced["metrics_capped"],
        "metrics_capped_match": m0["metrics_capped"] == produced["metrics_capped"],
        "m0_metrics_uncapped": m0["metrics_uncapped"],
        "m1_metrics_uncapped": produced["metrics_uncapped"],
        "metrics_uncapped_match": m0["metrics_uncapped"] == produced["metrics_uncapped"],
        "metric_abs_diffs": {
            key: {
                "capped": round(
                    abs(produced["metrics_capped"][key] - m0["metrics_capped"][key]), 4
                ),
                "uncapped": round(
                    abs(produced["metrics_uncapped"][key] - m0["metrics_uncapped"][key]),
                    4,
                ),
            }
            for key in metric_keys
        },
        "m0_train_window_rmse": m0["train_window_rmse"],
        "m1_train_window_rmse": produced["train_window_rmse"],
        "train_window_rmse_match": m0["train_window_rmse"] == produced["train_window_rmse"],
        "m0_validation_window_rmse": m0["validation_window_rmse"],
        "m1_validation_window_rmse": produced["validation_window_rmse"],
        "validation_window_rmse_match": (
            m0["validation_window_rmse"] == produced["validation_window_rmse"]
        ),
        "m0_history_epochs_run": m0["history_epochs_run"],
        "m1_history_epochs_run": produced["history_epochs_run"],
        "history_epochs_run_match": (
            m0["history_epochs_run"] == produced["history_epochs_run"]
        ),
    }
    comparison["headline_match"] = bool(
        comparison["best_epochs_match"]
        and produced["metrics_capped"]["rmse"] == m0["metrics_capped"]["rmse"]
        and produced["metrics_uncapped"]["rmse"] == m0["metrics_uncapped"]["rmse"]
    )
    comparison["full_match"] = bool(
        comparison["best_epochs_match"]
        and comparison["metrics_capped_match"]
        and comparison["metrics_uncapped_match"]
        and comparison["train_window_rmse_match"]
        and comparison["validation_window_rmse_match"]
        and comparison["history_epochs_run_match"]
    )

    fit_info = produced.get("op_determinism") or {}
    refit_info = produced.get("refit_op_determinism") or {}
    cudnn_layers = _lstm_layer_diagnostics(model)
    cudnn_used = cudnn_calls["count"] > 0
    cudnn_diagnostic = {
        "cudnn_lstm_calls_during_tracing": cudnn_calls["count"],
        "cudnn_used": cudnn_used,
        "conclusion": (
            "cuDNN LSTM kernel used (Keras backend _cudnn_lstm called during graph tracing)"
            if cudnn_used
            else "fallback LSTM path used (Keras backend _cudnn_lstm was not called)"
        ),
        "lstm_layers": cudnn_layers,
    }

    fit_epoch_times = [float(value) for value in produced.get("epoch_seconds", [])]
    refit_epoch_times = [
        float(value) for value in produced.get("refit_epoch_seconds", [])
    ]

    record = {
        "milestone": "M1",
        "description": "Refactored FD001 BiLSTM GPU seed-42 acceptance run",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "wall_clock_seconds": round(wall_clock_seconds, 3),
        "seed": 42,
        "subset": "FD001",
        "architecture": "bilstm",
        "max_epochs": 40,
        "rul_cap": 125,
        "window_length": 30,
        "batch_size": tm.BATCH_SIZE,
        "device_used": "GPU:0" if gpus else "CPU",
        "gpu_devices": [gpu.name for gpu in gpus],
        "gpu_details": gpu_details,
        "weight_devices": sorted(set(weight_devices)),
        "tensorflow_version": tf.__version__,
        "python_version": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "op_determinism": {
            "cuda_op_determinism_enabled": bool(
                fit_info.get("op_determinism_enabled", False)
            ),
            "enabled_via": "tf.config.experimental.enable_op_determinism()",
            "fit_phase_seed_info": fit_info,
            "refit_phase_seed_info": refit_info,
            "env_TF_DETERMINISTIC_OPS": os.environ.get("TF_DETERMINISTIC_OPS"),
            "env_TF_CUDNN_DETERMINISTIC": os.environ.get("TF_CUDNN_DETERMINISTIC"),
            "note": (
                "CUDA op determinism is enabled by set_seed() in both fit and refit phases; "
                "TF_DETERMINISTIC_OPS/TF_CUDNN_DETERMINISTIC environment variables are unset."
            ),
        },
        "cudnn_diagnostic": cudnn_diagnostic,
        "per_epoch_seconds": {
            "early_stopping_phase": _summarize_epochs(fit_epoch_times),
            "refit_phase": _summarize_epochs(refit_epoch_times),
            "wall_clock_note": (
                "Per-epoch values cover the full Keras fit epoch (training + validation "
                "in the early-stopping phase; training only in the refit phase)."
            ),
        },
        "best_epochs": produced["best_epochs"],
        "history_epochs_run": produced["history_epochs_run"],
        "train_window_rmse": produced["train_window_rmse"],
        "validation_window_rmse": produced["validation_window_rmse"],
        "metrics_capped": produced["metrics_capped"],
        "metrics_uncapped": produced["metrics_uncapped"],
        "early_late": produced["early_late"],
        "regime_count": produced["regime_count"],
        "dropped_channels": produced["dropped_channels"],
        "validation_engines": produced["validation_engines"],
        "train_engines": produced["train_engines"],
        "m0_gpu_comparison": comparison,
        "wsl_system": {
            "free_h": (free_h or "").splitlines(),
            "nproc": nproc,
            "raw_file": "results/v2/m1_wsl_system.txt",
        },
        "acceptance_pass": bool(comparison["headline_match"]),
    }

    out = V2_DIR / "m1_fd001_gpu_seed42.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    predictions_path = V2_DIR / "m1_fd001_gpu_seed42_predictions.json"
    evaluate.write_per_engine_predictions(predictions_path, produced["per_engine"])

    print("=== M1 FD001 GPU seed-42 refactored run ===")
    print(f"wall_clock_seconds={record['wall_clock_seconds']}")
    print(f"device={record['device_used']} weight_devices={record['weight_devices']}")
    print(f"cudnn_used={cudnn_used} calls={cudnn_calls['count']}")
    print(f"op_determinism_enabled={record['op_determinism']['cuda_op_determinism_enabled']}")
    print(
        "best_epochs M0/M1:",
        m0["best_epochs"],
        "/",
        produced["best_epochs"],
        "history_epochs M0/M1:",
        m0["history_epochs_run"],
        "/",
        produced["history_epochs_run"],
    )
    print("M1 capped:", produced["metrics_capped"])
    print("M1 uncapped:", produced["metrics_uncapped"])
    print("M0 capped:", m0["metrics_capped"])
    print("M0 uncapped:", m0["metrics_uncapped"])
    print("headline_match:", comparison["headline_match"], "full_match:", comparison["full_match"])
    print(
        "per-epoch early-stop phase:",
        {k: v for k, v in record["per_epoch_seconds"]["early_stopping_phase"].items() if k != "per_epoch_seconds"},
    )
    print(
        "per-epoch refit phase:",
        {k: v for k, v in record["per_epoch_seconds"]["refit_phase"].items() if k != "per_epoch_seconds"},
    )
    print("per-epoch early-stop seconds:", record["per_epoch_seconds"]["early_stopping_phase"]["per_epoch_seconds"])
    print("per-epoch refit seconds:", record["per_epoch_seconds"]["refit_phase"]["per_epoch_seconds"])
    print(f"Wrote {out.relative_to(REPO_ROOT).as_posix()}")
    print(f"Wrote {predictions_path.relative_to(REPO_ROOT).as_posix()}")
    if not comparison["headline_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
