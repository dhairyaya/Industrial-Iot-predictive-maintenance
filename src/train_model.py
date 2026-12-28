"""Train and evaluate BiLSTM (and baseline) RUL models on C-MAPSS subsets.

The M1 refactor keeps ``--subset FD001`` as the default and writes every new
output under ``results/v2/``.  The deployed root artifacts (``model_metrics.json``,
``model_analysis.json``, ``training_history.json``, ``lstm_rul_model.keras``,
``scaler.gz``) are never overwritten by this script.

Usage
-----
    python src/train_model.py --subset FD001 --cap 125 --window 30 --seeds 1 --architecture bilstm
    python src/train_model.py --subset FD002 --seed-list 42,43 --architecture lstm
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    LSTM,
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    MaxPooling1D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

# Allow both ``python src/train_model.py`` and imports from the repository root.
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cmapss  # noqa: E402
import protocol  # noqa: E402
from cmapss import build_sequences, build_test_windows, load_subset  # noqa: E402,F401
from evaluate import (  # noqa: E402,F401
    evaluate_predictions,
    nasa_score,
    regression_metrics,
    write_per_engine_predictions,
)

BASE_DIR = Path(__file__).resolve().parent.parent
V2_DIR = BASE_DIR / "results" / "v2"

# ── Constants kept for backward compatibility / defaults ─────────────────────
ACTIVE_SENSORS = [
    "s2", "s3", "s4", "s6", "s7", "s8", "s9", "s11",
    "s12", "s13", "s14", "s15", "s17", "s20", "s21",
]
RUL_CAP = 125
SEQUENCE_LENGTH = 30
DEFAULT_SEED = 42
EPOCHS = 40
BATCH_SIZE = protocol.DEFAULT_BATCH_SIZE
VALIDATION_FRACTION = protocol.VALIDATION_FRACTION


# ── Model definitions (unchanged architecture and hyperparameters) ──────────
def make_bilstm(sequence_length, n_features):
    model = Sequential(
        [
            Input(shape=(sequence_length, n_features)),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(loss="huber", optimizer=Adam(learning_rate=0.001), metrics=["mae"])
    return model


def make_plain_lstm(sequence_length, n_features):
    model = Sequential(
        [
            Input(shape=(sequence_length, n_features)),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(loss="huber", optimizer=Adam(learning_rate=0.001), metrics=["mae"])
    return model


def make_cnn(sequence_length, n_features):
    model = Sequential(
        [
            Input(shape=(sequence_length, n_features)),
            Conv1D(32, kernel_size=3, activation="relu", padding="same"),
            MaxPooling1D(pool_size=2),
            Conv1D(64, kernel_size=3, activation="relu", padding="same"),
            GlobalAveragePooling1D(),
            Dense(32, activation="relu"),
            Dropout(0.2),
            Dense(1),
        ]
    )
    model.compile(loss="huber", optimizer=Adam(learning_rate=0.001), metrics=["mae"])
    return model


MODEL_FACTORIES = {"bilstm": make_bilstm, "lstm": make_plain_lstm, "cnn": make_cnn}


def set_seed(seed):
    """Seed Python/NumPy/TF and enable op determinism, returning the status."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    info = {
        "seed": int(seed),
        "op_determinism_enabled": False,
        "op_determinism_error": None,
    }
    try:
        tf.config.experimental.enable_op_determinism()
        info["op_determinism_enabled"] = True
    except Exception as exc:
        info["op_determinism_error"] = repr(exc)
    return info


# ── Backward-compatible wrappers (used by M0 reproduction test/scripts) ─────
def load_train_frame(subset="FD001", rul_cap=RUL_CAP):
    train, _, _ = load_subset(subset, rul_cap=rul_cap)
    return train


def load_test_frame(subset="FD001"):
    _, test, test_rul = load_subset(subset, rul_cap=RUL_CAP)
    return test, test_rul


def predict_test(
    model,
    scaler,
    df_test,
    sequence_length_default=SEQUENCE_LENGTH,
    sensors=ACTIVE_SENSORS,
):
    """Legacy single-regime predictor used by the committed FD001 artifact check."""
    scaled = df_test.copy()
    scaled[sensors] = scaler.transform(scaled[sensors])
    windows = build_test_windows(scaled, sensors, sequence_length_default)
    return protocol.predict_test(model, windows)


def evaluate_test(
    model,
    scaler,
    df_test,
    rul_truth,
    sequence_length=SEQUENCE_LENGTH,
    sensors=ACTIVE_SENSORS,
    rul_cap=RUL_CAP,
):
    """Legacy evaluation helper preserving the old ``evaluate_test`` return keys."""
    y_pred = predict_test(model, scaler, df_test, sequence_length, sensors)
    return evaluate_predictions(rul_truth, y_pred, rul_cap=rul_cap)


# ── Protocol-based training/evaluation ───────────────────────────────────────
def train_and_evaluate(
    seed,
    epochs=EPOCHS,
    architecture="bilstm",
    sequence_length=SEQUENCE_LENGTH,
    rul_cap=RUL_CAP,
    verbose=0,
    analysis_seed_split=True,
    refit_on_all=True,
    subset="FD001",
    prepared=None,
    fold_only_preprocessing=True,
):
    """Train one model through the M1/M2 protocol and return metrics/history.

    Returns ``(model, scaler, produced, history)``.  For single-regime subsets
    (FD001/FD003) ``scaler`` is the ``MinMaxScaler``; for multi-regime subsets
    it is the list of per-regime scalers.  With the default
    ``fold_only_preprocessing=True`` (M2), validation-phase statistics come from
    the 85 % training-engine fold only and are refitted on all training engines
    for the final model.  ``False`` preserves the legacy M1 behaviour.
    """
    if not analysis_seed_split:
        raise ValueError(
            "The M1 protocol always uses the grouped validation split; "
            "analysis_seed_split=False is not supported."
        )
    if architecture not in MODEL_FACTORIES:
        raise ValueError(f"Unknown architecture {architecture!r}")

    # Match the original train_and_evaluate call order: seed before loading.
    set_seed(seed)
    if prepared is None:
        prepared = cmapss.prepare_subset(
            subset, rul_cap=rul_cap, window_length=sequence_length
        )
    else:
        if (
            prepared.subset != subset
            or prepared.rul_cap != rul_cap
            or prepared.window_length != sequence_length
        ):
            raise ValueError("prepared subset does not match train_and_evaluate arguments")

    def model_factory(width, features):
        return MODEL_FACTORIES[architecture](width, features)

    result = protocol.run_protocol(
        prepared,
        model_factory,
        seed,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        verbose=verbose,
        set_seed_fn=set_seed,
        validation_fraction=VALIDATION_FRACTION,
        refit=refit_on_all,
        window_length=sequence_length,
        fold_only_preprocessing=fold_only_preprocessing,
    )

    evaluation = evaluate_predictions(
        prepared.test_rul, result["y_pred"], rul_cap=prepared.rul_cap
    )
    produced = {
        "seed": int(seed),
        "architecture": architecture,
        "subset": prepared.subset,
        "sequence_length": int(sequence_length),
        "window_length": int(sequence_length),
        "rul_cap": None if prepared.rul_cap is None else int(prepared.rul_cap),
        "regime_count": int(prepared.regime_count),
        "dropped_channels": list(prepared.dropped_channels),
        "active_channels": list(prepared.active_channels),
        "validation_engines": sorted(int(e) for e in result["split"].val_engines),
        "train_engines": sorted(int(e) for e in result["split"].train_engines),
        "best_epochs": int(result["selected_epochs"]),
        "refit_on_all_engines": bool(refit_on_all),
        "fold_only_preprocessing": bool(fold_only_preprocessing),
        "preprocessing_mode": result["split"].preprocessing_mode,
        "train_window_rmse": round(float(result["train_window_rmse"]), 2),
        "validation_window_rmse": round(float(result["validation_window_rmse"]), 2),
        "metrics_capped": evaluation["capped"],
        "metrics_uncapped": evaluation["uncapped"],
        "per_engine": evaluation["per_engine"],
        "early_late": {
            "late": evaluation["late"],
            "early": evaluation["early"],
            "mean_bias": evaluation["mean_bias"],
        },
        "history_epochs_run": len(result["history"].get("loss", [])),
        "epoch_seconds": result["fit_epoch_seconds"],
        "refit_epoch_seconds": result["refit_epoch_seconds"],
        "op_determinism": result["fit_seed_info"],
        "refit_op_determinism": result["refit_seed_info"],
    }
    scaler_out = (
        prepared.regime_scalers[0]
        if prepared.regime_count == 1
        else prepared.regime_scalers
    )
    return result["model"], scaler_out, produced, result["history"]


# ── CLI ──────────────────────────────────────────────────────────────────────
def _parse_cap(value: str) -> int | None:
    if str(value).strip().lower() in {"none", "uncapped", "null"}:
        return None
    cap = int(value)
    if cap <= 0:
        raise argparse.ArgumentTypeError("--cap must be a positive integer or 'none'")
    return cap


def _resolve_v2_path(value: str, default_name: str) -> Path:
    raw = Path(value) if value else V2_DIR / default_name
    path = raw if raw.is_absolute() else BASE_DIR / raw
    path = path.resolve()
    try:
        path.relative_to(V2_DIR.resolve())
    except ValueError as exc:
        raise SystemExit(
            f"Refusing to write outside results/v2/: {path}"
        ) from exc
    if path == V2_DIR.resolve():
        raise SystemExit("Output path must be a file inside results/v2/")
    return path


def _seed_summary(per_seed: list[dict]) -> dict:
    def stats(key: str, metric: str) -> dict:
        values = np.array([row[key][metric] for row in per_seed], dtype=float)
        return {
            "mean": round(float(values.mean()), 2),
            "std": round(float(values.std(ddof=1)), 2) if len(values) > 1 else 0.0,
        }

    return {
        "n_seeds": len(per_seed),
        "seeds": [row["seed"] for row in per_seed],
        "metrics_capped": {
            metric: stats("metrics_capped", metric)
            for metric in ("rmse", "mae", "r2_score", "nasa_score")
        },
        "metrics_uncapped": {
            metric: stats("metrics_uncapped", metric)
            for metric in ("rmse", "mae", "r2_score", "nasa_score")
        },
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Train/evaluate a C-MAPSS RUL model with the M1 protocol."
    )
    parser.add_argument(
        "--subset", choices=cmapss.SUBSETS, default="FD001", help="C-MAPSS subset."
    )
    parser.add_argument(
        "--cap",
        type=_parse_cap,
        default=RUL_CAP,
        help="RUL cap in cycles (default 125) or 'none' for uncapped labels.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=SEQUENCE_LENGTH,
        help="Sequence window length in cycles (default 30).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Number of consecutive seeds starting at 42 (default 1).",
    )
    parser.add_argument(
        "--seed-list",
        default=None,
        help="Explicit comma-separated seed values, e.g. 42,43 (overrides --seeds).",
    )
    parser.add_argument(
        "--architecture",
        choices=sorted(MODEL_FACTORIES),
        default="bilstm",
        help="Model architecture (default bilstm).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Maximum early-stopping epochs (default 40).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path under results/v2/ (default derived from arguments).",
    )
    parser.add_argument(
        "--predictions-output",
        default=None,
        help="Per-engine predictions JSON path under results/v2/ (default sibling file).",
    )
    parser.add_argument(
        "--no-refit",
        action="store_true",
        help="Skip the final all-training-engine refit (not the M1/M2 protocol).",
    )
    parser.add_argument(
        "--legacy-full-train-scaling",
        action="store_true",
        help=(
            "Use the M1 legacy behaviour of fitting the scaler/KMeans once on "
            "all training engines before the validation split (for M1 parity only)."
        ),
    )
    parser.add_argument("--verbose", type=int, default=0, help="Keras verbosity.")
    args = parser.parse_args(argv)

    if args.seed_list:
        seeds = [int(part.strip()) for part in args.seed_list.split(",") if part.strip()]
    else:
        seeds = [DEFAULT_SEED + i for i in range(max(1, args.seeds))]
    if not seeds:
        raise SystemExit("No seeds selected")

    cap_tag = "none" if args.cap is None else str(args.cap)
    if len(seeds) == 1:
        default_name = (
            f"{args.subset}_{args.architecture}_cap{cap_tag}_win{args.window}"
            f"_seed{seeds[0]}.json"
        )
    else:
        default_name = (
            f"{args.subset}_{args.architecture}_cap{cap_tag}_win{args.window}"
            f"_seeds{seeds[0]}-{seeds[-1]}.json"
        )
    output_path = _resolve_v2_path(args.output, default_name)

    per_seed = []
    prediction_files = []
    for seed in seeds:
        _model, _scaler, produced, _history = train_and_evaluate(
            seed,
            epochs=args.epochs,
            architecture=args.architecture,
            sequence_length=args.window,
            rul_cap=args.cap,
            verbose=args.verbose,
            refit_on_all=not args.no_refit,
            subset=args.subset,
            fold_only_preprocessing=not args.legacy_full_train_scaling,
        )
        per_seed.append(produced)

        if args.predictions_output:
            base = _resolve_v2_path(args.predictions_output, "")
            if len(seeds) == 1:
                predictions_path = base
            else:
                predictions_path = base.with_name(
                    f"{base.stem}_seed{seed}{base.suffix or '.json'}"
                )
        else:
            predictions_path = output_path.with_name(
                f"{output_path.stem}_predictions_seed{seed}.json"
            )
        write_per_engine_predictions(predictions_path, produced["per_engine"])
        prediction_files.append(predictions_path.relative_to(BASE_DIR.resolve()).as_posix())

        print(
            f"seed {seed} [{args.subset}/{args.architecture}] "
            f"capped RMSE={produced['metrics_capped']['rmse']} "
            f"uncapped RMSE={produced['metrics_uncapped']['rmse']} "
            f"best_epochs={produced['best_epochs']}"
        )

    record = {
        "subset": args.subset,
        "architecture": args.architecture,
        "rul_cap": args.cap,
        "window_length": args.window,
        "max_epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "per_seed": per_seed,
        "prediction_files": prediction_files,
    }
    record.update(per_seed[0])
    record["primary_seed"] = seeds[0]
    record["seed_summary"] = _seed_summary(per_seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path.relative_to(BASE_DIR.resolve()).as_posix()}")


if __name__ == "__main__":
    main()
