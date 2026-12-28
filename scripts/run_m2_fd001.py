"""M2 FD001 seed-42 unified-protocol runner.

Runs the same procedure for every model/arm:
  1. GroupShuffleSplit 85/15 over training engines (seed 42).
  2. Fit scaler/KMeans on the 85 % training fold only (fold-only protocol),
     early-stop neural models on the validation fold (patience 6, restore best).
     Random Forest is fitted on the same 85 % fold and scored on validation.
  3. Refit scaler/KMeans + model on all 100 training engines (RF uses the exact
     same hyperparameters).
  4. Evaluate on the official FD001 test engines with the same truth
     conventions: capped_125 and uncapped.

All rows are written to results/v2/fd001_seed42_all.json.  Completed rows are
cached outside the repository so an interrupted run can resume.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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

SEED = 42
SUBSET = "FD001"
EPOCHS = 40
BATCH_SIZE = 64
VALIDATION_FRACTION = 0.15
EARLY_STOPPING_PATIENCE = 6
EVAL_TRUTH_CAP = 125
TRUTH_CONVENTIONS = ["capped_125", "uncapped"]
V2_DIR = REPO_ROOT / "results" / "v2"
PREDICTIONS_DIR = V2_DIR / "predictions"
FINAL_PATH = V2_DIR / "fd001_seed42_all.json"
# Cache outside the WSL /tmp tmpfs so completed rows survive a WSL restart.
_WINDOWS_CACHE = Path(
    "/mnt/c/Users/acer/AppData/Local/Temp/opencode/p215_m2_rows"
)
CACHE_DIR = Path(
    os.environ.get(
        "P215_M2_CACHE",
        str(
            _WINDOWS_CACHE
            if _WINDOWS_CACHE.parent.exists()
            else Path(tempfile.gettempdir()) / "p215_m2_rows"
        ),
    )
)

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


def _gpu_device_label() -> str:
    gpus = tf.config.list_physical_devices("GPU")
    return "GPU:0" if gpus else "CPU"


def _summary_features(windows: np.ndarray) -> np.ndarray:
    """Per-sensor mean, std, min, max and final-cycle features (old RF rule)."""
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


def _base_row(arm: dict) -> dict:
    return {
        "arm": arm["arm"],
        "role": arm["role"],
        "model": arm["model"],
        "subset": SUBSET,
        "window": int(arm["window"]),
        "rul_cap": None if arm["rul_cap"] is None else int(arm["rul_cap"]),
        "seed": SEED,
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
    }


def _attach_evaluation(
    row: dict,
    arm: dict,
    prepared: cmapss.PreparedSubset,
    y_pred: np.ndarray,
    wall_clock_s: float,
) -> dict:
    evaluation = evaluate.evaluate_predictions(
        prepared.test_rul, y_pred, rul_cap=EVAL_TRUTH_CAP
    )
    prediction_path = PREDICTIONS_DIR / f"fd001_seed42_{arm['arm']}.json"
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
            "per_engine_predictions_path": prediction_path.relative_to(
                REPO_ROOT
            ).as_posix(),
            "per_engine": evaluation["per_engine"],
        }
    )
    return row


def run_neural_arm(arm: dict) -> dict:
    """Run one neural model/arm through the full fold-only + refit protocol."""
    started = time.perf_counter()
    tm.set_seed(SEED)
    prepared = cmapss.prepare_subset(
        SUBSET,
        rul_cap=arm["rul_cap"],
        window_length=arm["window"],
        random_state=SEED,
    )
    result = protocol.run_protocol(
        prepared,
        tm.MODEL_FACTORIES[arm["architecture"]],
        SEED,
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

    row = _base_row(arm)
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
            "hyperparameters": {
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
            },
        }
    )
    _attach_evaluation(
        row, arm, prepared, result["y_pred"], wall_clock_s
    )
    return row


def run_random_forest_arm(arm: dict) -> dict:
    """Fit RF on the 85 % fold, then refit with identical hyperparameters."""
    started = time.perf_counter()
    tm.set_seed(SEED)
    prepared = cmapss.prepare_subset(
        SUBSET,
        rul_cap=arm["rul_cap"],
        window_length=arm["window"],
        random_state=SEED,
    )
    split = protocol.build_protocol_arrays(
        prepared,
        SEED,
        validation_fraction=VALIDATION_FRACTION,
        window_length=arm["window"],
        fold_only_preprocessing=True,
    )
    rf_params = {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "n_jobs": -1,
        "random_state": SEED,
    }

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

    row = _base_row(arm)
    row.update(
        {
            "epoch_count": None,
            "val_rmse": round(val_rmse, 4),
            "device": "CPU",
            "model_runtime": "scikit-learn RandomForestRegressor (n_jobs=-1)",
            "batch_size": None,
            "cuda_op_determinism": bool(tm.set_seed(SEED)["op_determinism_enabled"]),
            "preprocessing_mode": split.preprocessing_mode,
            "hyperparameters": {
                **rf_params,
                "features": "per sensor: mean, std, min, max, final cycle",
                "validation_fraction": VALIDATION_FRACTION,
                "fold_only_preprocessing": True,
                "refit": "same hyperparameters on all 100 training engines",
                "random_state_note": (
                    "TensorFlow op determinism enabled globally; RF determinism "
                    "comes from random_state=42."
                ),
            },
        }
    )
    _attach_evaluation(row, arm, prepared, test_pred, wall_clock_s)
    return row


def _normalize_row_schema(row: dict) -> dict:
    """Give every row (neural or RF) the same complete set of columns."""
    neural_optional_defaults = {
        "model_runtime": "TensorFlow/Keras",
        "fit_epochs_run": None,
        "refit_epochs_run": None,
        "train_window_rmse": None,
        "weight_devices": [],
        "op_determinism_seed_info": None,
        "fit_epoch_seconds_total": None,
        "refit_epoch_seconds_total": None,
    }
    for key, default in neural_optional_defaults.items():
        row.setdefault(key, default)
    if row.get("model") == "random_forest":
        row["model_runtime"] = row.get(
            "model_runtime", "scikit-learn RandomForestRegressor (n_jobs=-1)"
        )
    return row


def _load_cached(cache_path: Path, arm: dict) -> dict | None:
    if not cache_path.exists():
        return None
    try:
        row = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        row.get("arm") == arm["arm"]
        and row.get("seed") == SEED
        and row.get("subset") == SUBSET
        and row.get("metrics_capped")
        and row.get("per_engine")
    ):
        return row
    return None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run the M2 FD001 seed-42 table.")
    parser.add_argument(
        "--arms",
        default=None,
        help="Comma-separated arm ids to run (default: all M2 arms).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached rows and rerun selected arms.",
    )
    parser.add_argument(
        "--assemble-from-cache",
        action="store_true",
        help=(
            "Assemble the final JSON from cached, already-completed rows without "
            "training; fails if any selected arm is missing from the cache."
        ),
    )
    parser.add_argument(
        "--normalize-existing",
        action="store_true",
        help=(
            "Add any missing common schema keys to rows already in the final JSON "
            "without retraining or changing measured values."
        ),
    )
    args = parser.parse_args(argv)

    if args.normalize_existing:
        existing = json.loads(FINAL_PATH.read_text(encoding="utf-8"))
        existing["rows"] = [
            _normalize_row_schema(row) for row in existing.get("rows", [])
        ]
        FINAL_PATH.write_text(
            json.dumps(existing, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Normalized {len(existing['rows'])} existing rows in {FINAL_PATH}")
        return

    selected = ARMS
    if args.arms:
        wanted = {part.strip() for part in args.arms.split(",") if part.strip()}
        selected = [arm for arm in ARMS if arm["arm"] in wanted]
        unknown = wanted - {arm["arm"] for arm in selected}
        if unknown:
            raise SystemExit(f"Unknown arm(s): {sorted(unknown)}")

    V2_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    run_started_at = datetime.now(timezone.utc).isoformat()
    run_started = time.perf_counter()
    rows = []
    fresh_arms = []
    for arm in selected:
        cache_path = CACHE_DIR / f"{arm['arm']}.json"
        row = (
            None
            if (args.force or args.assemble_from_cache)
            else _load_cached(cache_path, arm)
        )
        if row is not None:
            print(f"[cached] {arm['arm']}: capped RMSE={row['metrics_capped']['rmse']}")
        else:
            if args.assemble_from_cache:
                raise SystemExit(
                    f"No cached row for {arm['arm']}; run without --assemble-from-cache"
                )
            print(f"[run] {arm['arm']}", flush=True)
            if arm["model_type"] == "random_forest":
                row = run_random_forest_arm(arm)
            else:
                row = run_neural_arm(arm)
                gc.collect()
                tf.keras.backend.clear_session()
            row = _normalize_row_schema(row)
            cache_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
            fresh_arms.append(arm["arm"])
            print(
                f"[done] {arm['arm']}: capped RMSE={row['metrics_capped']['rmse']} "
                f"uncapped RMSE={row['metrics_uncapped']['rmse']} "
                f"epochs={row['epoch_count']} wall={row['wall_clock_s']}s",
                flush=True,
            )
        rows.append(_normalize_row_schema(row))

    finished_at = datetime.now(timezone.utc).isoformat()
    run_wall_clock_s = time.perf_counter() - run_started
    record_generated_at = finished_at
    runtime_record = {
        "started_at_utc": run_started_at,
        "finished_at_utc": finished_at,
        "run_wall_clock_s": round(float(run_wall_clock_s), 3),
        "sum_row_wall_clock_s": round(
            float(sum(row["wall_clock_s"] for row in rows)), 3
        ),
        "rows_run_this_invocation": len(fresh_arms),
        "fresh_arms_this_invocation": fresh_arms,
        "cached_arms_this_invocation": [
            row["arm"] for row in rows if row["arm"] not in fresh_arms
        ],
    }
    if args.assemble_from_cache and FINAL_PATH.exists():
        try:
            previous = json.loads(FINAL_PATH.read_text(encoding="utf-8"))
            if len(previous.get("rows", [])) == len(selected):
                record_generated_at = previous.get(
                    "generated_at_utc", record_generated_at
                )
                runtime_record = previous.get("runtime", runtime_record)
        except Exception:
            pass
    record = {
        "milestone": "M2",
        "description": (
            "FD001 seed-42 unified-protocol comparison: baselines and BiLSTM "
            "window/cap ablations, all refit on all 100 training engines."
        ),
        "generated_at_utc": record_generated_at,
        "seed": SEED,
        "subset": SUBSET,
        "protocol": {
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
        },
        "runtime": runtime_record,
        "rows": rows,
    }
    FINAL_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print("=== M2 FD001 seed-42 summary ===")
    for row in rows:
        print(
            f"{row['arm']}: epochs={row['epoch_count']} val_rmse={row['val_rmse']} "
            f"capped={row['metrics_capped']} uncapped={row['metrics_uncapped']} "
            f"wall={row['wall_clock_s']}s"
        )
    print(
        f"run_wall_clock_s={record['runtime']['run_wall_clock_s']} "
        f"sum_row_wall_clock_s={record['runtime']['sum_row_wall_clock_s']}"
    )
    print(f"Wrote {FINAL_PATH.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
