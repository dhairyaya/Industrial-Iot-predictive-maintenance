"""M3 FD001 five-seed runner (seeds 42-46, all nine M2 arms).

M3 uses the exact M2 protocol: fold-only validation preprocessing, early
stopping for neural models, refit on all 100 training engines, and common
capped_125 / uncapped test truth.  The nine verified seed-42 rows are reused
from results/v2/fd001_seed42_all.json after programmatic config/schema checks;
seeds 43-46 are run fresh.

Every completed (arm, seed) row is checkpointed immediately under
results/v2/m3_checkpoints/ and its per-engine predictions are written under
results/v2/predictions/.  A rerun skips valid completed checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cmapss  # noqa: E402
import evaluate  # noqa: E402
import protocol  # noqa: E402
import train_model as tm  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
REUSED_SEED = 42
SUBSET = "FD001"
EPOCHS = 40
BATCH_SIZE = 64
VALIDATION_FRACTION = 0.15
EARLY_STOPPING_PATIENCE = 6
EVAL_TRUTH_CAP = 125
TRUTH_CONVENTIONS = ["capped_125", "uncapped"]
V2_DIR = REPO_ROOT / "results" / "v2"
PREDICTIONS_DIR = V2_DIR / "predictions"
CHECKPOINT_DIR = V2_DIR / "m3_checkpoints"
M2_PATH = V2_DIR / "fd001_seed42_all.json"
FINAL_PATH = V2_DIR / "fd001_5seed.json"

M2_SOURCE = "m2_fd001_seed42_all.json"
M3_SOURCE = "m3_fd001_fresh_run"

# Same nine arms and order as M2.
ARMS = [
    {
        "arm": "bilstm_cap125_win30",
        "role": "baseline",
        "model": "bilstm",
        "architecture": "bilstm",
        "model_type": "neural",
        "window": 30,
        "rul_cap": 125,
    },
    {
        "arm": "lstm_cap125_win30",
        "role": "baseline",
        "model": "lstm",
        "architecture": "lstm",
        "model_type": "neural",
        "window": 30,
        "rul_cap": 125,
    },
    {
        "arm": "cnn_cap125_win30",
        "role": "baseline",
        "model": "cnn",
        "architecture": "cnn",
        "model_type": "neural",
        "window": 30,
        "rul_cap": 125,
    },
    {
        "arm": "random_forest_cap125_win30",
        "role": "baseline",
        "model": "random_forest",
        "architecture": "random_forest",
        "model_type": "random_forest",
        "window": 30,
        "rul_cap": 125,
    },
    {
        "arm": "bilstm_cap125_win20",
        "role": "window_ablation",
        "model": "bilstm",
        "architecture": "bilstm",
        "model_type": "neural",
        "window": 20,
        "rul_cap": 125,
    },
    {
        "arm": "bilstm_cap125_win50",
        "role": "window_ablation",
        "model": "bilstm",
        "architecture": "bilstm",
        "model_type": "neural",
        "window": 50,
        "rul_cap": 125,
    },
    {
        "arm": "bilstm_cap100_win30",
        "role": "rul_cap_ablation",
        "model": "bilstm",
        "architecture": "bilstm",
        "model_type": "neural",
        "window": 30,
        "rul_cap": 100,
    },
    {
        "arm": "bilstm_cap150_win30",
        "role": "rul_cap_ablation",
        "model": "bilstm",
        "architecture": "bilstm",
        "model_type": "neural",
        "window": 30,
        "rul_cap": 150,
    },
    {
        "arm": "bilstm_cap_none_win30",
        "role": "rul_cap_ablation",
        "model": "bilstm",
        "architecture": "bilstm",
        "model_type": "neural",
        "window": 30,
        "rul_cap": None,
    },
]

ARM_BY_ID = {arm["arm"]: arm for arm in ARMS}

REQUIRED_ROW_KEYS = {
    "arm",
    "role",
    "model",
    "subset",
    "window",
    "rul_cap",
    "seed",
    "refit",
    "epoch_count",
    "val_rmse",
    "truth_conventions",
    "evaluation_rul_cap",
    "metrics_capped",
    "metrics_uncapped",
    "device",
    "batch_size",
    "cuda_op_determinism",
    "wall_clock_s",
    "fold_only_preprocessing",
    "early_stopping_patience",
    "hyperparameters",
    "per_engine_predictions_path",
    "per_engine",
    "model_runtime",
    "fit_epochs_run",
    "refit_epochs_run",
    "train_window_rmse",
    "weight_devices",
    "op_determinism_seed_info",
    "fit_epoch_seconds_total",
    "refit_epoch_seconds_total",
    "preprocessing_mode",
    "early_late",
    "source",
}
M2_ROW_KEYS = REQUIRED_ROW_KEYS - {"source"}
METRIC_KEYS = ("rmse", "mae", "r2_score", "nasa_score")
RF_CORE_HYPERPARAMS = (
    "n_estimators",
    "max_depth",
    "min_samples_leaf",
    "max_features",
    "n_jobs",
    "random_state",
)


def _atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _df_h_root() -> str:
    try:
        completed = subprocess.run(
            ["df", "-h", "/"], capture_output=True, text=True, check=False
        )
        return completed.stdout.strip() or completed.stderr.strip()
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"df -h / failed: {exc}"


def _gpu_device_label() -> str:
    gpus = tf.config.list_physical_devices("GPU")
    return "GPU:0" if gpus else "CPU"


def _summary_features(windows: np.ndarray) -> np.ndarray:
    """Per-sensor mean, std, min, max and final-cycle features (M2 RF rule)."""
    return np.concatenate(
        [
            windows.mean(axis=1),
            windows.std(axis=1),
            windows.min(axis=1),
            windows.max(axis=1),
            windows[:, -1, :],
        ],
        axis=1,
    )


def _prediction_relpath(arm_id: str, seed: int) -> str:
    return f"results/v2/predictions/fd001_seed{seed}_{arm_id}.json"


def _checkpoint_path(arm_id: str, seed: int) -> Path:
    return CHECKPOINT_DIR / f"{arm_id}__seed{seed}.json"


def _neural_hyperparameters(arm: dict) -> dict:
    return {
        "architecture": arm["architecture"],
        "optimizer": "adam",
        "learning_rate": 0.001,
        "loss": "huber",
        "max_epochs": EPOCHS,
        "early_stopping_monitor": "val_loss",
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "early_stopping_restore_best_weights": True,
        "validation_fraction": VALIDATION_FRACTION,
        "batch_size": BATCH_SIZE,
        "fold_only_preprocessing": True,
        "refit_epochs": "selected_epochs",
    }


def _rf_params(seed: int) -> dict:
    return {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "n_jobs": -1,
        "random_state": seed,
    }


def _rf_hyperparameters(seed: int) -> dict:
    return {
        **_rf_params(seed),
        "features": "per sensor: mean, std, min, max, final cycle",
        "validation_fraction": VALIDATION_FRACTION,
        "fold_only_preprocessing": True,
        "refit": "same hyperparameters on all 100 training engines",
        "random_state_note": (
            "TensorFlow op determinism enabled globally; RF determinism "
            f"comes from random_state={seed}."
        ),
    }


def _base_row(arm: dict, seed: int) -> dict:
    return {
        "arm": arm["arm"],
        "role": arm["role"],
        "model": arm["model"],
        "subset": SUBSET,
        "window": int(arm["window"]),
        "rul_cap": None if arm["rul_cap"] is None else int(arm["rul_cap"]),
        "seed": int(seed),
        "refit": True,
        "epoch_count": None,
        "val_rmse": None,
        "truth_conventions": list(TRUTH_CONVENTIONS),
        "evaluation_rul_cap": EVAL_TRUTH_CAP,
        "metrics_capped": None,
        "metrics_uncapped": None,
        "device": None,
        "batch_size": None,
        "cuda_op_determinism": None,
        "wall_clock_s": None,
        "fold_only_preprocessing": True,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "hyperparameters": {},
        "per_engine_predictions_path": None,
        "per_engine": None,
        "model_runtime": None,
        "fit_epochs_run": None,
        "refit_epochs_run": None,
        "train_window_rmse": None,
        "weight_devices": [],
        "op_determinism_seed_info": None,
        "fit_epoch_seconds_total": None,
        "refit_epoch_seconds_total": None,
        "preprocessing_mode": None,
        "early_late": None,
        "source": None,
    }


def _normalize_row_schema(row: dict) -> dict:
    """Give every row the complete M2 + M3 schema key set."""
    defaults = {
        "model_runtime": "TensorFlow/Keras",
        "fit_epochs_run": None,
        "refit_epochs_run": None,
        "train_window_rmse": None,
        "weight_devices": [],
        "op_determinism_seed_info": None,
        "fit_epoch_seconds_total": None,
        "refit_epoch_seconds_total": None,
        "source": M3_SOURCE,
    }
    for key, default in defaults.items():
        row.setdefault(key, default)
    if row.get("model") == "random_forest":
        row["model_runtime"] = row.get(
            "model_runtime", "scikit-learn RandomForestRegressor (n_jobs=-1)"
        )
    return row


def _attach_evaluation(
    row: dict,
    arm: dict,
    prepared: cmapss.PreparedSubset,
    y_pred: np.ndarray,
    wall_clock_s: float,
    seed: int,
) -> dict:
    evaluation = evaluate.evaluate_predictions(
        prepared.test_rul, y_pred, rul_cap=EVAL_TRUTH_CAP
    )
    prediction_path = REPO_ROOT / _prediction_relpath(arm["arm"], seed)
    evaluate.write_per_engine_predictions(prediction_path, evaluation["per_engine"])
    row.update(
        {
            "metrics_capped": evaluation["capped"],
            "metrics_uncapped": evaluation["uncapped"],
            "early_late": {
                "late": evaluation["late"],
                "early": evaluation["early"],
                "mean_bias": evaluation["mean_bias"],
            },
            "wall_clock_s": round(float(wall_clock_s), 3),
            "per_engine_predictions_path": _prediction_relpath(arm["arm"], seed),
            "per_engine": evaluation["per_engine"],
        }
    )
    return row


def run_neural_arm(arm: dict, seed: int) -> dict:
    """Run one neural model/arm/seed through the M2 fold-only + refit protocol."""
    started = time.perf_counter()
    tm.set_seed(seed)
    prepared = cmapss.prepare_subset(
        SUBSET,
        rul_cap=arm["rul_cap"],
        window_length=arm["window"],
        random_state=seed,
    )
    result = protocol.run_protocol(
        prepared,
        tm.MODEL_FACTORIES[arm["architecture"]],
        seed,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        set_seed_fn=tm.set_seed,
        validation_fraction=VALIDATION_FRACTION,
        refit=True,
        window_length=arm["window"],
        fold_only_preprocessing=True,
    )
    wall_clock_s = time.perf_counter() - started

    row = _base_row(arm, seed)
    fit_info = result["fit_seed_info"] or {}
    refit_info = result["refit_seed_info"] or {}
    weight_devices = []
    for variable in getattr(result["model"], "weights", []):
        try:
            weight_devices.append(str(variable.device))
        except Exception:
            try:
                weight_devices.append(str(variable.value.device))
            except Exception:
                pass
    row.update(
        {
            "epoch_count": int(result["selected_epochs"]),
            "fit_epochs_run": int(len(result["history"].get("loss", []))),
            "refit_epochs_run": int(len((result["refit_history"] or {}).get("loss", []))),
            "val_rmse": round(float(result["validation_window_rmse"]), 4),
            "train_window_rmse": round(float(result["train_window_rmse"]), 4),
            "device": _gpu_device_label(),
            "weight_devices": sorted(set(weight_devices)),
            "batch_size": BATCH_SIZE,
            "cuda_op_determinism": bool(
                fit_info.get("op_determinism_enabled", False)
                and refit_info.get("op_determinism_enabled", False)
            ),
            "op_determinism_seed_info": {
                "fit": fit_info,
                "refit": refit_info,
            },
            "preprocessing_mode": result["split"].preprocessing_mode,
            "fit_epoch_seconds_total": round(
                float(sum(result["fit_epoch_seconds"])), 3
            ),
            "refit_epoch_seconds_total": round(
                float(sum(result["refit_epoch_seconds"])), 3
            ),
            "hyperparameters": _neural_hyperparameters(arm),
            "model_runtime": "TensorFlow/Keras",
            "source": M3_SOURCE,
        }
    )
    _attach_evaluation(row, arm, prepared, result["y_pred"], wall_clock_s, seed)
    return row


def run_random_forest_arm(arm: dict, seed: int) -> dict:
    """Fit RF on the 85 % fold, then refit with identical hyperparameters."""
    started = time.perf_counter()
    tm.set_seed(seed)
    prepared = cmapss.prepare_subset(
        SUBSET,
        rul_cap=arm["rul_cap"],
        window_length=arm["window"],
        random_state=seed,
    )
    split = protocol.build_protocol_arrays(
        prepared,
        seed,
        validation_fraction=VALIDATION_FRACTION,
        window_length=arm["window"],
        fold_only_preprocessing=True,
    )
    rf_params = _rf_params(seed)

    rf_fold = RandomForestRegressor(**rf_params)
    rf_fold.fit(_summary_features(split.X_train), split.y_train)
    val_pred = np.clip(
        rf_fold.predict(_summary_features(split.X_val)).astype(float), 0, None
    )
    val_rmse = float(np.sqrt(mean_squared_error(split.y_val, val_pred)))

    rf_refit = RandomForestRegressor(**rf_params)
    rf_refit.fit(_summary_features(split.X_all), split.y_all)
    test_pred = np.clip(
        rf_refit.predict(_summary_features(split.X_test)).astype(float), 0, None
    )
    wall_clock_s = time.perf_counter() - started

    row = _base_row(arm, seed)
    row.update(
        {
            "epoch_count": None,
            "val_rmse": round(val_rmse, 4),
            "device": "CPU",
            "model_runtime": "scikit-learn RandomForestRegressor (n_jobs=-1)",
            "batch_size": None,
            "cuda_op_determinism": bool(tm.set_seed(seed)["op_determinism_enabled"]),
            "preprocessing_mode": split.preprocessing_mode,
            "hyperparameters": _rf_hyperparameters(seed),
            "source": M3_SOURCE,
        }
    )
    _attach_evaluation(row, arm, prepared, test_pred, wall_clock_s, seed)
    return row


def _finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_metrics_block(block: dict, label: str) -> None:
    if not isinstance(block, dict) or set(block.keys()) != set(METRIC_KEYS):
        raise ValueError(f"{label} has wrong keys: {block}")
    for key in METRIC_KEYS:
        if not _finite_number(block[key]):
            raise ValueError(f"{label}.{key} is not finite: {block[key]!r}")


def _validate_row_config(row: dict, arm: dict, seed: int, expected_source: str) -> None:
    """Strictly validate one row's schema, config and prediction artifact."""
    if not isinstance(row, dict):
        raise ValueError("row is not a dict")
    if set(row.keys()) != REQUIRED_ROW_KEYS:
        missing = REQUIRED_ROW_KEYS - set(row.keys())
        extra = set(row.keys()) - REQUIRED_ROW_KEYS
        raise ValueError(f"schema mismatch missing={sorted(missing)} extra={sorted(extra)}")
    expected_identity = {
        "arm": arm["arm"],
        "role": arm["role"],
        "model": arm["model"],
        "subset": SUBSET,
        "window": int(arm["window"]),
        "rul_cap": None if arm["rul_cap"] is None else int(arm["rul_cap"]),
        "seed": int(seed),
        "refit": True,
        "truth_conventions": list(TRUTH_CONVENTIONS),
        "evaluation_rul_cap": EVAL_TRUTH_CAP,
        "fold_only_preprocessing": True,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "cuda_op_determinism": True,
        "source": expected_source,
    }
    for key, expected in expected_identity.items():
        if row.get(key) != expected:
            raise ValueError(
                f"{arm['arm']} seed {seed}: {key}={row.get(key)!r}, expected {expected!r}"
            )
    _validate_metrics_block(row["metrics_capped"], "metrics_capped")
    _validate_metrics_block(row["metrics_uncapped"], "metrics_uncapped")
    for key in ("val_rmse", "wall_clock_s"):
        if not _finite_number(row[key]):
            raise ValueError(f"{arm['arm']} seed {seed}: invalid {key}={row[key]!r}")
    if row["wall_clock_s"] <= 0:
        raise ValueError(f"{arm['arm']} seed {seed}: non-positive wall clock")

    if arm["model_type"] == "random_forest":
        if row["device"] != "CPU" or row["batch_size"] is not None:
            raise ValueError("RF row must be CPU with batch_size=None")
        if row["epoch_count"] is not None:
            raise ValueError("RF epoch_count must be None")
        if row["fit_epochs_run"] is not None or row["refit_epochs_run"] is not None:
            raise ValueError("RF epoch run fields must be None")
        if row["weight_devices"] != []:
            raise ValueError("RF weight_devices must be empty")
        if not isinstance(row["model_runtime"], str) or not row[
            "model_runtime"
        ].startswith("scikit-learn"):
            raise ValueError("RF model_runtime mismatch")
        hp = row["hyperparameters"]
        params = _rf_params(seed)
        for key in RF_CORE_HYPERPARAMS:
            if hp.get(key) != params[key]:
                raise ValueError(
                    f"RF {key}={hp.get(key)!r}, expected {params[key]!r}"
                )
        if hp.get("fold_only_preprocessing") is not True:
            raise ValueError("RF fold_only_preprocessing must be True")
    else:
        if row["device"] != "GPU:0" or row["batch_size"] != BATCH_SIZE:
            raise ValueError("neural row must be GPU:0 with batch_size=64")
        if not isinstance(row["epoch_count"], int) or not (
            1 <= row["epoch_count"] <= EPOCHS
        ):
            raise ValueError(f"invalid epoch_count={row['epoch_count']!r}")
        if not isinstance(row["fit_epochs_run"], int) or not (
            row["epoch_count"] <= row["fit_epochs_run"] <= EPOCHS
        ):
            raise ValueError(f"invalid fit_epochs_run={row['fit_epochs_run']!r}")
        if row["refit_epochs_run"] != row["epoch_count"]:
            raise ValueError("refit_epochs_run must equal selected epoch_count")
        if row["hyperparameters"] != _neural_hyperparameters(arm):
            raise ValueError("neural hyperparameters do not match M2/M3 config")
        if row["preprocessing_mode"] != "fold_only":
            raise ValueError("neural preprocessing_mode must be fold_only")
        if row["model_runtime"] != "TensorFlow/Keras":
            raise ValueError("neural model_runtime mismatch")
        if not row["weight_devices"]:
            raise ValueError("neural weight_devices is empty")
        info = row["op_determinism_seed_info"] or {}
        for phase in ("fit", "refit"):
            phase_info = info.get(phase) or {}
            if phase_info.get("op_determinism_enabled") is not True:
                raise ValueError(f"op determinism not enabled in {phase} phase")
            if phase_info.get("seed") != seed:
                raise ValueError(f"seed mismatch in {phase} determinism info")

    expected_relpath = _prediction_relpath(arm["arm"], seed)
    if row["per_engine_predictions_path"] != expected_relpath:
        raise ValueError(
            f"prediction path {row['per_engine_predictions_path']!r} != "
            f"{expected_relpath!r}"
        )
    prediction_file = REPO_ROOT / expected_relpath
    if not prediction_file.is_file():
        raise ValueError(f"missing prediction file {expected_relpath}")
    try:
        per_engine_file = json.loads(prediction_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid prediction JSON {expected_relpath}: {exc}") from exc
    if not isinstance(per_engine_file, list) or len(per_engine_file) != 100:
        raise ValueError(f"prediction file {expected_relpath} must have 100 engines")
    if row["per_engine"] != per_engine_file:
        raise ValueError("row per_engine differs from prediction file")
    if [entry.get("engine_id") for entry in per_engine_file] != list(range(1, 101)):
        raise ValueError("prediction engine ids must be 1..100")
    for entry in per_engine_file:
        if not _finite_number(entry.get("predicted_rul")):
            raise ValueError("non-finite predicted_rul")
        actual = entry.get("actual_rul")
        capped = entry.get("actual_rul_capped")
        if not isinstance(actual, int) or not isinstance(capped, int):
            raise ValueError("actual_rul fields must be ints")
        if capped != min(max(actual, 0), EVAL_TRUTH_CAP):
            raise ValueError("actual_rul_capped does not match capped_125 truth")


def load_verified_m2_rows(arms: list[dict]) -> dict[str, dict]:
    """Load and programmatically verify the nine M2 seed-42 rows."""
    if not M2_PATH.is_file():
        raise SystemExit(f"M2 seed-42 results not found: {M2_PATH}")
    try:
        m2 = json.loads(M2_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"Could not parse {M2_PATH}: {exc}") from exc
    if (
        m2.get("milestone") != "M2"
        or m2.get("seed") != REUSED_SEED
        or m2.get("subset") != SUBSET
    ):
        raise SystemExit("M2 file metadata does not match M2/FD001/seed 42")
    protocol_meta = m2.get("protocol") or {}
    if (
        protocol_meta.get("fold_only_preprocessing") is not True
        or protocol_meta.get("truth_conventions") != TRUTH_CONVENTIONS
        or protocol_meta.get("evaluation_rul_cap") != EVAL_TRUTH_CAP
        or protocol_meta.get("batch_size") != BATCH_SIZE
        or protocol_meta.get("cuda_op_determinism_enabled") is not True
    ):
        raise SystemExit("M2 protocol metadata does not match M3 requirements")
    early = protocol_meta.get("early_stopping") or {}
    if (
        early.get("monitor") != "val_loss"
        or early.get("patience") != EARLY_STOPPING_PATIENCE
        or early.get("restore_best_weights") is not True
        or early.get("max_epochs") != EPOCHS
    ):
        raise SystemExit("M2 early-stopping metadata does not match M3 requirements")
    raw_rows = m2.get("rows") or []
    expected_ids = [arm["arm"] for arm in arms]
    if len(raw_rows) != len(expected_ids):
        raise SystemExit(
            f"M2 file has {len(raw_rows)} rows, expected {len(expected_ids)}"
        )
    all_raw_keys = {tuple(sorted(row.keys())) for row in raw_rows}
    if len(all_raw_keys) != 1:
        raise SystemExit("M2 rows do not share one uniform schema")
    raw_key_set = set(next(iter(all_raw_keys)))
    if raw_key_set != M2_ROW_KEYS:
        raise SystemExit(
            "M2 row schema differs from expected M2 schema: "
            f"missing={sorted(M2_ROW_KEYS - raw_key_set)} "
            f"extra={sorted(raw_key_set - M2_ROW_KEYS)}"
        )
    by_arm = {row.get("arm"): row for row in raw_rows}
    if set(by_arm) != set(expected_ids) or len(by_arm) != len(raw_rows):
        raise SystemExit("M2 rows do not contain each of the nine M3 arms exactly once")
    verified: dict[str, dict] = {}
    for arm in arms:
        row = copy.deepcopy(by_arm[arm["arm"]])
        row["source"] = M2_SOURCE
        _normalize_row_schema(row)
        _validate_row_config(row, arm, REUSED_SEED, M2_SOURCE)
        verified[arm["arm"]] = row
    return verified


def _load_valid_checkpoint(arm: dict, seed: int) -> dict | None:
    path = _checkpoint_path(arm["arm"], seed)
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[checkpoint-invalid] {path.name}: {exc}", flush=True)
        return None
    expected_source = M2_SOURCE if seed == REUSED_SEED else M3_SOURCE
    try:
        _validate_row_config(row, arm, seed, expected_source)
    except Exception as exc:
        print(f"[checkpoint-invalid] {path.name}: {exc}", flush=True)
        return None
    return row


def _stats(values: list, digits: int) -> dict:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "std_ddof1": None,
            "min": None,
            "max": None,
            "values": [],
        }
    if any(value is None for value in values):
        if all(value is None for value in values):
            return {
                "n": 0,
                "mean": None,
                "std_ddof1": None,
                "min": None,
                "max": None,
                "values": list(values),
            }
        raise ValueError("mixed null/non-null values in summary")
    n = len(values)
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if n > 1 else None
    return {
        "n": n,
        "mean": round(float(mean), digits),
        "std_ddof1": None if std is None else round(float(std), digits),
        "min": round(float(min(values)), digits),
        "max": round(float(max(values)), digits),
        "values": list(values),
    }


def _summarize(rows: list[dict], arms: list[dict], seeds: tuple[int, ...]) -> dict:
    by_arm: dict[str, dict[int, dict]] = {arm["arm"]: {} for arm in arms}
    for row in rows:
        by_arm.setdefault(row["arm"], {})[row["seed"]] = row
    arms_summary = {}
    for arm in arms:
        arm_rows = [by_arm[arm["arm"]][seed] for seed in seeds if seed in by_arm[arm["arm"]]]
        if not arm_rows:
            continue
        entry = {
            "role": arm["role"],
            "model": arm["model"],
            "window": int(arm["window"]),
            "rul_cap": None if arm["rul_cap"] is None else int(arm["rul_cap"]),
            "n_seeds": len(arm_rows),
            "metrics_capped": {},
            "metrics_uncapped": {},
            "epoch_count": _stats([row["epoch_count"] for row in arm_rows], 3),
            "val_rmse": _stats([row["val_rmse"] for row in arm_rows], 4),
            "wall_clock_s": _stats([row["wall_clock_s"] for row in arm_rows], 3),
        }
        wall_values = [row["wall_clock_s"] for row in arm_rows]
        entry["wall_clock_s"]["total"] = round(float(sum(wall_values)), 3)
        for convention, key in (
            ("metrics_capped", "metrics_capped"),
            ("metrics_uncapped", "metrics_uncapped"),
        ):
            for metric in METRIC_KEYS:
                entry[convention][metric] = _stats(
                    [row[key][metric] for row in arm_rows], 4
                )
        arms_summary[arm["arm"]] = entry
    return {
        "summary_method": (
            "Per arm over seeds in seed_order; mean uses statistics.fmean, "
            "std_ddof1 uses statistics.stdev (sample std, ddof=1); min/max "
            "over per-seed values; rounding shown is for summary fields only."
        ),
        "seed_order": list(seeds),
        "arms": arms_summary,
    }


def _build_protocol_metadata(arms: list[dict], seeds: tuple[int, ...]) -> dict:
    return {
        "validation_split": (
            "GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed) "
            "over training engines"
        ),
        "fold_only_preprocessing": True,
        "preprocessing_during_validation": (
            "MinMaxScaler (and KMeans for multi-regime subsets) fitted on the "
            "85 % training-engine fold only; validation fold transformed with "
            "those statistics"
        ),
        "refit_preprocessing": "refitted on all 100 training engines",
        "early_stopping": {
            "monitor": "val_loss",
            "patience": EARLY_STOPPING_PATIENCE,
            "restore_best_weights": True,
            "max_epochs": EPOCHS,
        },
        "refit": (
            "fresh model trained on all 100 training engines for the selected "
            "epoch count (Random Forest: same hyperparameters on all 100 engines)"
        ),
        "random_forest": {
            "n_estimators": 200,
            "n_jobs": -1,
            "random_state": "seed (42, 43, 44, 45, 46)",
            "note": (
                "random_state=seed varies both the engine split and tree "
                "sampling across seeds"
            ),
        },
        "seeds": list(seeds),
        "test_evaluation": (
            "last 30 cycles per test engine, padding rule unchanged; predictions "
            "clipped at 0"
        ),
        "rul_cap_meaning": (
            "Training-label cap for the arm. Test truth is always evaluated with "
            "the same two conventions: capped_125 and uncapped."
        ),
        "truth_conventions": list(TRUTH_CONVENTIONS),
        "evaluation_rul_cap": EVAL_TRUTH_CAP,
        "batch_size": BATCH_SIZE,
        "cuda_op_determinism_enabled": True,
        "cuda_op_determinism_method": (
            "tf.config.experimental.enable_op_determinism() via set_seed() "
            "before every fit/refit"
        ),
        "arms": [arm["arm"] for arm in arms],
        "n_arms": len(arms),
        "n_seeds": len(seeds),
        "n_runs_expected": len(arms) * len(seeds),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Run/resume the M3 FD001 five-seed table."
    )
    parser.add_argument(
        "--arms",
        default=None,
        help="Comma-separated arm ids to run (default: all nine M2 arms).",
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help=(
            "Comma-separated seeds from 42,43,44,45,46 (default: all five). "
            "Intended for debugging/resume; the final table needs all seeds."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Ignore valid checkpoints for fresh seeds 43-46 and rerun them. "
            "Seed 42 M2 rows are always reused after verification."
        ),
    )
    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help=(
            "Do not train; assemble results/v2/fd001_5seed.json from verified "
            "M2 seed-42 rows plus valid checkpoints. Fails if any selected run "
            "is missing."
        ),
    )
    args = parser.parse_args(argv)

    selected_arms = ARMS
    if args.arms:
        wanted = {part.strip() for part in args.arms.split(",") if part.strip()}
        selected_arms = [arm for arm in ARMS if arm["arm"] in wanted]
        unknown = wanted - {arm["arm"] for arm in selected_arms}
        if unknown:
            raise SystemExit(f"Unknown arm(s): {sorted(unknown)}")

    if args.seeds:
        try:
            selected_seeds = tuple(int(part.strip()) for part in args.seeds.split(","))
        except ValueError as exc:
            raise SystemExit(f"Invalid --seeds: {args.seeds!r}") from exc
        # Keep fixed seed order and reject anything outside the pre-registered set.
        bad = [seed for seed in selected_seeds if seed not in SEEDS]
        if bad:
            raise SystemExit(
                f"Seeds must be from the pre-registered set {list(SEEDS)}; got {bad}"
            )
        selected_seeds = tuple(seed for seed in SEEDS if seed in selected_seeds)
        if not selected_seeds:
            raise SystemExit("No seeds selected")
    else:
        selected_seeds = SEEDS

    V2_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    invocation_started_at = datetime.now(timezone.utc).isoformat()
    invocation_started = time.perf_counter()
    disk_start = _df_h_root()

    verified_m2 = load_verified_m2_rows(ARMS)
    print(
        f"[m2-verified] {len(verified_m2)} seed-42 rows verified from "
        f"{M2_PATH.relative_to(REPO_ROOT).as_posix()}",
        flush=True,
    )

    rows_by_key: dict[tuple[str, int], dict] = {}
    fresh_keys: list[tuple[str, int]] = []
    cached_keys: list[tuple[str, int]] = []
    reused_m2_keys: list[tuple[str, int]] = []
    previous_history: list[dict] = []
    if FINAL_PATH.is_file():
        try:
            previous_final = json.loads(FINAL_PATH.read_text(encoding="utf-8"))
            previous_history = list(
                (previous_final.get("runtime") or {}).get("invocations", [])
            )
        except Exception:
            previous_history = []

    for seed in selected_seeds:
        for arm in selected_arms:
            key = (arm["arm"], seed)
            if seed == REUSED_SEED:
                row = copy.deepcopy(verified_m2[arm["arm"]])
                _atomic_write_json(_checkpoint_path(arm["arm"], seed), row)
                rows_by_key[key] = row
                reused_m2_keys.append(key)
                print(
                    f"[reused-m2] {arm['arm']} seed={seed} "
                    f"capped_rmse={row['metrics_capped']['rmse']}",
                    flush=True,
                )
                continue
            row = None if args.force else _load_valid_checkpoint(arm, seed)
            if row is not None:
                rows_by_key[key] = row
                cached_keys.append(key)
                print(
                    f"[checkpoint] {arm['arm']} seed={seed} "
                    f"capped_rmse={row['metrics_capped']['rmse']}",
                    flush=True,
                )
                continue
            if args.assemble_only:
                raise SystemExit(
                    f"Missing valid checkpoint for {arm['arm']} seed {seed}; "
                    "run without --assemble-only"
                )
            print(f"[run] {arm['arm']} seed={seed}", flush=True)
            if arm["model_type"] == "random_forest":
                row = run_random_forest_arm(arm, seed)
            else:
                row = run_neural_arm(arm, seed)
                gc.collect()
                tf.keras.backend.clear_session()
            row = _normalize_row_schema(row)
            _validate_row_config(row, arm, seed, M3_SOURCE)
            _atomic_write_json(_checkpoint_path(arm["arm"], seed), row)
            rows_by_key[key] = row
            fresh_keys.append(key)
            print(
                f"[done] {arm['arm']} seed={seed}: "
                f"capped_rmse={row['metrics_capped']['rmse']} "
                f"uncapped_rmse={row['metrics_uncapped']['rmse']} "
                f"epochs={row['epoch_count']} wall={row['wall_clock_s']}s",
                flush=True,
            )

    ordered_rows = [
        rows_by_key[(arm["arm"], seed)]
        for seed in selected_seeds
        for arm in selected_arms
        if (arm["arm"], seed) in rows_by_key
    ]
    expected_keys = [
        (arm["arm"], seed) for seed in selected_seeds for arm in selected_arms
    ]
    missing = [
        {"arm": arm_id, "seed": seed}
        for arm_id, seed in expected_keys
        if (arm_id, seed) not in rows_by_key
    ]

    invocation_finished_at = datetime.now(timezone.utc).isoformat()
    invocation_wall = round(time.perf_counter() - invocation_started, 3)
    disk_end = _df_h_root()
    invocations = list(previous_history)
    if not args.assemble_only:
        invocations.append(
            {
                "started_at_utc": invocation_started_at,
                "finished_at_utc": invocation_finished_at,
                "run_wall_clock_s": invocation_wall,
                "fresh_runs": [
                    {"arm": arm_id, "seed": seed} for arm_id, seed in fresh_keys
                ],
                "cached_checkpoint_runs": [
                    {"arm": arm_id, "seed": seed} for arm_id, seed in cached_keys
                ],
                "reused_m2_runs": [
                    {"arm": arm_id, "seed": seed} for arm_id, seed in reused_m2_keys
                ],
            }
        )
    elif not invocations:
        invocations.append(
            {
                "started_at_utc": invocation_started_at,
                "finished_at_utc": invocation_finished_at,
                "run_wall_clock_s": invocation_wall,
                "fresh_runs": [],
                "cached_checkpoint_runs": [
                    {"arm": arm_id, "seed": seed} for arm_id, seed in cached_keys
                ],
                "reused_m2_runs": [
                    {"arm": arm_id, "seed": seed} for arm_id, seed in reused_m2_keys
                ],
                "assemble_only": True,
            }
        )
    fresh_all_rows = [
        row for row in ordered_rows if row.get("source") == M3_SOURCE
    ]
    runtime = {
        "invocations": invocations,
        "started_at_utc": invocations[0]["started_at_utc"],
        "finished_at_utc": invocations[-1]["finished_at_utc"],
        "total_wall_clock_s": round(
            float(sum(inv["run_wall_clock_s"] for inv in invocations)), 3
        ),
        "sum_row_wall_clock_s_all_rows": round(
            float(sum(row["wall_clock_s"] for row in ordered_rows)), 3
        ),
        "sum_row_wall_clock_s_fresh_rows": round(
            float(sum(row["wall_clock_s"] for row in fresh_all_rows)), 3
        ),
        "fresh_row_count_in_final": len(fresh_all_rows),
        "reused_m2_row_count_in_final": len(
            [row for row in ordered_rows if row.get("source") == M2_SOURCE]
        ),
        "fresh_runs_this_invocation": len(fresh_keys),
        "cached_checkpoints_this_invocation": len(cached_keys),
        "reused_m2_this_invocation": len(reused_m2_keys),
    }

    complete = len(missing) == 0 and len(ordered_rows) == len(ARMS) * len(SEEDS)
    record = {
        "milestone": "M3",
        "description": (
            "FD001 five-seed (42-46) unified-protocol table for all nine M2 arms: "
            "four untuned base models and five BiLSTM window/RUL-cap ablations."
        ),
        "scope_note": (
            "M3 covers only the untuned base models (BiLSTM, plain LSTM, 1D-CNN, "
            "random forest) and the BiLSTM window/RUL-cap ablation arms under the "
            "exact M2 protocol. Tuned neural variants, gradient boosting, and the "
            "Li et al. (2018) CNN will be added in M5; they are not part of M3."
        ),
        "generated_at_utc": invocation_finished_at,
        "complete": complete,
        "seeds": list(selected_seeds),
        "pre_registered_seeds": list(SEEDS),
        "subset": SUBSET,
        "n_arms": len(selected_arms),
        "n_runs_expected": len(selected_arms) * len(selected_seeds),
        "n_runs_present": len(ordered_rows),
        "missing_runs": missing,
        "reuse": {
            "seed": REUSED_SEED,
            "source_file": "results/v2/fd001_seed42_all.json",
            "verified": True,
            "verification": (
                "programmatic M2 metadata + uniform M2 schema + per-arm model/"
                "window/cap/hyperparameter/truth/determinism checks + prediction "
                "file and 100-engine per-engine consistency checks"
            ),
            "n_reused_rows_in_final": len(
                [row for row in ordered_rows if row.get("source") == M2_SOURCE]
            ),
            "fresh_source_value": M3_SOURCE,
        },
        "protocol": _build_protocol_metadata(selected_arms, selected_seeds),
        "runtime": runtime,
        "disk_check": {
            "command": "df -h /",
            "start": disk_start,
            "end": disk_end,
        },
        "summary": _summarize(ordered_rows, selected_arms, selected_seeds),
        "rows": ordered_rows,
    }
    _atomic_write_json(FINAL_PATH, record)

    print("=== M3 FD001 five-seed summary ===", flush=True)
    for arm_id, summary in record["summary"]["arms"].items():
        capped_rmse = summary["metrics_capped"]["rmse"]
        uncapped_rmse = summary["metrics_uncapped"]["rmse"]
        epoch = summary["epoch_count"]
        wall = summary["wall_clock_s"]
        print(
            f"{arm_id}: capped_rmse={capped_rmse['mean']}±{capped_rmse['std_ddof1']} "
            f"uncapped_rmse={uncapped_rmse['mean']}±{uncapped_rmse['std_ddof1']} "
            f"epochs={epoch['min']}..{epoch['max']} "
            f"wall_total={wall['total']}s values_capped={capped_rmse['values']} "
            f"values_uncapped={uncapped_rmse['values']}",
            flush=True,
        )
    print(
        f"complete={complete} rows={len(ordered_rows)}/{len(ARMS) * len(SEEDS)} "
        f"fresh_this_invocation={len(fresh_keys)} "
        f"checkpoint_this_invocation={len(cached_keys)} "
        f"reused_m2={len(reused_m2_keys)}",
        flush=True,
    )
    print(
        f"total_wall_clock_s={runtime['total_wall_clock_s']} "
        f"fresh_rows_wall_s={runtime['sum_row_wall_clock_s_fresh_rows']} "
        f"all_rows_wall_s={runtime['sum_row_wall_clock_s_all_rows']}",
        flush=True,
    )
    print(disk_end, flush=True)
    print(f"Wrote {FINAL_PATH.relative_to(REPO_ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    main()
