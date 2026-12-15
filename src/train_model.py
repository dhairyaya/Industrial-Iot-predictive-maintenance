"""Train and evaluate the Bidirectional-LSTM RUL model on NASA C-MAPSS FD001.

Usage
-----
    python src/train_model.py                 # single-seed training + evaluation
    python src/train_model.py --seeds 5       # report mean +/- std over 5 seeds
    python src/train_model.py --analysis      # add baselines + window/cap ablation

Everything written by this script (model_metrics.json, training_history.json,
model_analysis.json) is produced from the dataset.  Nothing is hand-edited.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    LSTM,
    BatchNormalization,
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

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
TRAIN_PATH = BASE_DIR / "CMaps" / "train_FD001.txt"
TEST_PATH = BASE_DIR / "CMaps" / "test_FD001.txt"
RUL_PATH = BASE_DIR / "CMaps" / "RUL_FD001.txt"

# ── Constants ────────────────────────────────────────────────────────────────
COLUMNS = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]

# Active degradation sensors (dropping flatline/invariant sensors s1, s5, s10, s16, s18, s19)
ACTIVE_SENSORS = ["s2", "s3", "s4", "s6", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

RUL_CAP = 125
SEQUENCE_LENGTH = 30
DEFAULT_SEED = 42
EPOCHS = 40
BATCH_SIZE = 64
VALIDATION_FRACTION = 0.15


# ── Data loading ─────────────────────────────────────────────────────────────
def load_train_frame():
    df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None, names=COLUMNS)
    max_cycles = df.groupby("engine_id")["cycle"].max().rename("max_cycle")
    df = df.merge(max_cycles, on="engine_id", how="left")
    df["RUL"] = (df["max_cycle"] - df["cycle"]).clip(upper=RUL_CAP)
    return df.drop(columns=["max_cycle"])


def load_test_frame():
    df = pd.read_csv(TEST_PATH, sep=r"\s+", header=None, names=COLUMNS)
    rul = pd.read_csv(RUL_PATH, header=None, names=["true_rul"])["true_rul"].values
    return df, rul


def build_sequences(frame, sensor_columns, sequence_length, label_column="RUL"):
    """Return windows and the label of the *last* cycle in each window.

    The label belongs to row ``i + sequence_length - 1`` (the window end), which
    is exactly how inference builds its input (last 30 cycles).
    """
    features, labels, groups = [], [], []
    for engine_id in frame["engine_id"].unique():
        engine_data = frame[frame["engine_id"] == engine_id]
        data_matrix = engine_data[sensor_columns].values
        labels_array = engine_data[label_column].values
        for i in range(len(engine_data) - sequence_length + 1):
            features.append(data_matrix[i : i + sequence_length])
            labels.append(labels_array[i + sequence_length - 1])
            groups.append(engine_id)
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.float32), np.asarray(groups)


# ── Metrics ──────────────────────────────────────────────────────────────────
def nasa_score(y_true, y_pred):
    """NASA asymmetric score (Saxena et al. 2008).

    d = predicted - actual.  d < 0 is an early (safe) prediction and is
    penalised with exp(-d / 13) - 1; d > 0 is a late (dangerous) prediction and
    is penalised harder with exp(d / 10) - 1.
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def regression_metrics(y_true, y_pred):
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "r2_score": round(float(r2_score(y_true, y_pred)), 4),
        "nasa_score": round(nasa_score(y_true, y_pred), 2),
    }


# ── Model definitions ────────────────────────────────────────────────────────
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
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


# ── Training / evaluation ────────────────────────────────────────────────────
def train_one(architecture, X_train, y_train, X_val, y_val, seed, epochs=EPOCHS, verbose=0):
    set_seed(seed)
    model = MODEL_FACTORIES[architecture](X_train.shape[1], X_train.shape[2])
    early_stopping = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=0)
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping],
        verbose=verbose,
    )
    best_epochs = int(getattr(early_stopping, "best_epoch", None) or 0) + 1
    return model, history.history, max(1, best_epochs)


def predict_test(model, scaler, df_test, sequence_length_default=SEQUENCE_LENGTH, sensors=ACTIVE_SENSORS):
    """Predict the RUL of every test engine from its last window (one batched call)."""
    scaled = df_test.copy()
    scaled[sensors] = scaler.transform(scaled[sensors])
    windows = []
    for engine_id in sorted(df_test["engine_id"].unique()):
        engine_df = scaled[scaled["engine_id"] == engine_id]
        seq_len = sequence_length_default
        if len(engine_df) >= seq_len:
            seq = engine_df[sensors].tail(seq_len).values
        else:
            pad = np.repeat(engine_df[sensors].iloc[0:1].values, seq_len - len(engine_df), axis=0)
            seq = np.vstack([pad, engine_df[sensors].values])
        windows.append(seq)
    batch = np.asarray(windows, dtype=np.float32)
    preds = model.predict(batch, batch_size=512, verbose=0).ravel()
    return np.clip(preds.astype(float), 0, None)


def evaluate_test(model, scaler, df_test, rul_truth, sequence_length=SEQUENCE_LENGTH, sensors=ACTIVE_SENSORS, rul_cap=RUL_CAP):
    y_pred = predict_test(model, scaler, df_test, sequence_length, sensors)
    truth_capped = np.clip(rul_truth, 0, rul_cap) if rul_cap is not None else rul_truth
    diff = y_pred - truth_capped
    per_engine = [
        {
            "engine_id": int(i + 1),
            "actual_rul": int(rul_truth[i]),
            "actual_rul_capped": int(truth_capped[i]),
            "predicted_rul": round(float(y_pred[i]), 1),
            "error": round(float(diff[i]), 1),
            "early_late": "late" if diff[i] > 0 else ("early" if diff[i] < 0 else "exact"),
        }
        for i in range(len(y_pred))
    ]
    return {
        "capped": regression_metrics(truth_capped, y_pred),
        "uncapped": regression_metrics(rul_truth, y_pred),
        "predictions": y_pred,
        "per_engine": per_engine,
        "late": int(np.sum(diff > 0)),
        "early": int(np.sum(diff < 0)),
        "mean_bias": round(float(np.mean(diff)), 2),
    }


def train_and_evaluate(seed, epochs=EPOCHS, architecture="bilstm", sequence_length=SEQUENCE_LENGTH,
                       rul_cap=RUL_CAP, verbose=0, analysis_seed_split=True, refit_on_all=True):
    """Train one model from scratch and return (model, scaler, metrics, history, val_engines)."""
    set_seed(seed)

    df_train = load_train_frame()
    if rul_cap is None:
        max_cycles = df_train.groupby("engine_id")["cycle"].max().rename("max_cycle")
        df_train = df_train.merge(max_cycles, on="engine_id", how="left")
        df_train["RUL"] = df_train["max_cycle"] - df_train["cycle"]
        df_train = df_train.drop(columns=["max_cycle"])
    elif rul_cap != RUL_CAP:
        max_cycles = df_train.groupby("engine_id")["cycle"].max().rename("max_cycle")
        df_train = df_train.merge(max_cycles, on="engine_id", how="left")
        df_train["RUL"] = (df_train["max_cycle"] - df_train["cycle"]).clip(upper=rul_cap)
        df_train = df_train.drop(columns=["max_cycle"])

    scaler = MinMaxScaler(feature_range=(0, 1))
    df_train[ACTIVE_SENSORS] = scaler.fit_transform(df_train[ACTIVE_SENSORS])

    # Explicit engine-level train/validation split (no engine appears on both sides)
    engine_ids = df_train["engine_id"].unique()
    if analysis_seed_split:
        splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=seed)
        train_idx, val_idx = next(splitter.split(engine_ids, groups=engine_ids))
    else:
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(engine_ids)
        n_val = max(1, int(round(len(shuffled) * VALIDATION_FRACTION)))
        val_idx, train_idx = shuffled[:n_val], shuffled[n_val:]
    train_engines = set(engine_ids[train_idx])
    val_engines = set(engine_ids[val_idx])

    df_fit = df_train[df_train["engine_id"].isin(train_engines)]
    df_val = df_train[df_train["engine_id"].isin(val_engines)]

    X_train, y_train, _ = build_sequences(df_fit, ACTIVE_SENSORS, sequence_length)
    X_val, y_val, _ = build_sequences(df_val, ACTIVE_SENSORS, sequence_length)

    model, history, best_epochs = train_one(architecture, X_train, y_train, X_val, y_val, seed, epochs, verbose)

    # Held-out window error is measured with the early-stopped model, before the
    # final all-engine refit, so it remains a genuine out-of-engine estimate.
    train_window_pred = model.predict(X_train, verbose=0).ravel().clip(min=0)
    train_window_rmse = float(np.sqrt(mean_squared_error(y_train, train_window_pred)))
    val_window_pred = model.predict(X_val, verbose=0).ravel().clip(min=0)
    val_window_rmse = float(np.sqrt(mean_squared_error(y_val, val_window_pred)))

    # Refit the selected architecture on every training engine for the number of
    # epochs chosen on the grouped validation split.  This is the model that is
    # shipped and evaluated; the held-out split remains the early-stopping guard.
    if refit_on_all:
        X_all, y_all, _ = build_sequences(df_train, ACTIVE_SENSORS, sequence_length)
        set_seed(seed)
        model = MODEL_FACTORIES[architecture](sequence_length, len(ACTIVE_SENSORS))
        model.fit(
            X_all,
            y_all,
            epochs=best_epochs,
            batch_size=BATCH_SIZE,
            verbose=verbose,
        )

    df_test, rul_truth = load_test_frame()
    evaluation = evaluate_test(model, scaler, df_test, rul_truth, sequence_length, rul_cap=rul_cap)

    produced = {
        "seed": int(seed),
        "architecture": architecture,
        "sequence_length": int(sequence_length),
        "rul_cap": None if rul_cap is None else int(rul_cap),
        "validation_engines": sorted(int(e) for e in val_engines),
        "train_engines": sorted(int(e) for e in train_engines),
        "best_epochs": int(best_epochs),
        "refit_on_all_engines": bool(refit_on_all),
        "train_window_rmse": round(train_window_rmse, 2),
        "validation_window_rmse": round(val_window_rmse, 2),
        "metrics_capped": evaluation["capped"],
        "metrics_uncapped": evaluation["uncapped"],
        "per_engine": evaluation["per_engine"],
        "early_late": {"late": evaluation["late"], "early": evaluation["early"], "mean_bias": evaluation["mean_bias"]},
    }
    return model, scaler, produced, history


# ── Analysis: baselines + ablations ──────────────────────────────────────────
def evaluate_baselines(seed=0, epochs=EPOCHS):
    """Plain LSTM, 1D-CNN and Random-Forest baselines on the same windows."""
    results = {}
    df_train = load_train_frame()
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_train[ACTIVE_SENSORS] = scaler.fit_transform(df_train[ACTIVE_SENSORS])
    X, y, groups = build_sequences(df_train, ACTIVE_SENSORS, SEQUENCE_LENGTH)
    engine_ids = df_train["engine_id"].unique()
    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=seed)
    train_idx, val_idx = next(splitter.split(engine_ids, groups=engine_ids))
    train_engines, val_engines = set(engine_ids[train_idx]), set(engine_ids[val_idx])
    train_mask = np.isin(groups, list(train_engines))
    val_mask = np.isin(groups, list(val_engines))

    df_test, rul_truth = load_test_frame()
    for arch in ("lstm", "cnn"):
        model, _, _ = train_one(arch, X[train_mask], y[train_mask], X[val_mask], y[val_mask], seed, epochs=epochs)
        evaluation = evaluate_test(model, scaler, df_test, rul_truth)
        results[arch] = {"capped": evaluation["capped"], "uncapped": evaluation["uncapped"]}

    # Classical baseline: Random Forest on per-sensor summary features
    def summary_features(windows):
        return np.concatenate(
            [windows.mean(axis=1), windows.std(axis=1), windows.min(axis=1), windows.max(axis=1), windows[:, -1, :]],
            axis=1,
        )

    rf = RandomForestRegressor(n_estimators=200, max_depth=None, n_jobs=-1, random_state=seed)
    rf.fit(summary_features(X[train_mask]), y[train_mask])

    test_scaled = df_test.copy()
    test_scaled[ACTIVE_SENSORS] = scaler.transform(df_test[ACTIVE_SENSORS])
    test_windows = []
    for engine_id in sorted(df_test["engine_id"].unique()):
        engine_df = test_scaled[test_scaled["engine_id"] == engine_id]
        if len(engine_df) >= SEQUENCE_LENGTH:
            test_windows.append(engine_df[ACTIVE_SENSORS].tail(SEQUENCE_LENGTH).values)
        else:
            pad = np.repeat(engine_df[ACTIVE_SENSORS].iloc[0:1].values, SEQUENCE_LENGTH - len(engine_df), axis=0)
            test_windows.append(np.vstack([pad, engine_df[ACTIVE_SENSORS].values]))
    rf_pred = np.clip(rf.predict(summary_features(np.asarray(test_windows))), 0, None)
    results["random_forest"] = {
        "capped": regression_metrics(np.clip(rul_truth, 0, RUL_CAP), rf_pred),
        "uncapped": regression_metrics(rul_truth, rf_pred),
    }
    return results


def evaluate_ablations(seed=0, epochs=EPOCHS):
    """Ablate window length (20/30/50) and RUL cap (none/100/125/150)."""
    results = {"window_length": {}, "rul_cap": {}}
    for window in (20, 30, 50):
        _, _, produced, _ = train_and_evaluate(seed, epochs=epochs, sequence_length=window)
        results["window_length"][str(window)] = {
            "metrics_capped": produced["metrics_capped"],
            "metrics_uncapped": produced["metrics_uncapped"],
        }
    for cap in (None, 100, 125, 150):
        _, _, produced, _ = train_and_evaluate(seed, epochs=epochs, rul_cap=cap)
        results["rul_cap"]["none" if cap is None else str(cap)] = {
            "metrics_capped": produced["metrics_capped"],
            "metrics_uncapped": produced["metrics_uncapped"],
        }
    return results


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train the C-MAPSS FD001 RUL model.")
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds to train (mean +/- std is reported when > 1).")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Maximum training epochs.")
    parser.add_argument("--analysis", action="store_true", help="Also train baselines and run window/cap ablations.")
    parser.add_argument("--analysis-only", action="store_true", help="Only run baselines/ablations and write model_analysis.json.")
    parser.add_argument("--no-refit", action="store_true", help="Skip the final all-engine refit (not recommended).")
    parser.add_argument("--verbose", type=int, default=0, help="Keras verbosity.")
    args = parser.parse_args()

    if args.analysis_only:
        print("🧪 Running baselines (plain LSTM, 1D-CNN, Random Forest)...")
        baselines = evaluate_baselines(seed=0, epochs=args.epochs)
        print("🧪 Running window-length and RUL-cap ablations...")
        ablations = evaluate_ablations(seed=0, epochs=args.epochs)
        with open(BASE_DIR / "model_analysis.json", "w") as f:
            json.dump(
                {
                    "baselines": baselines,
                    "ablations": ablations,
                    "note": (
                        "Metrics use the corrected NASA score and are reported for capped and uncapped truth. "
                        f"Analysis arms were trained with a {args.epochs}-epoch budget."
                    ),
                },
                f,
                indent=2,
            )
        print("💾 Analysis exported to 'model_analysis.json'.")
        return

    seeds = [DEFAULT_SEED + i for i in range(max(1, args.seeds))]

    print("📊 Loading NASA C-MAPSS FD001 training data...")
    print(f"   Training with {len(seeds)} seed(s): {seeds}")

    seed_results = []
    best_model = None
    best_scaler = None
    primary = None
    primary_history = None

    for seed in seeds:
        print(f"\n🚀 Training seed {seed} ...")
        model, scaler, produced, history = train_and_evaluate(
            seed, epochs=args.epochs, verbose=args.verbose, refit_on_all=not args.no_refit
        )
        seed_results.append(
            {
                "seed": seed,
                "metrics_capped": produced["metrics_capped"],
                "metrics_uncapped": produced["metrics_uncapped"],
                "validation_window_rmse": produced["validation_window_rmse"],
            }
        )
        print(
            f"   seed {seed}: capped RMSE={produced['metrics_capped']['rmse']} | "
            f"uncapped RMSE={produced['metrics_uncapped']['rmse']} | "
            f"NASA(capped)={produced['metrics_capped']['nasa_score']}"
        )
        if primary is None:
            primary, primary_history, best_model, best_scaler = produced, history, model, scaler

    # ── Aggregate seed statistics ────────────────────────────────────────────
    def seed_stats(key, metric):
        values = np.array([r[key][metric] for r in seed_results], dtype=float)
        return {"mean": round(float(values.mean()), 2), "std": round(float(values.std(ddof=1)), 2) if len(values) > 1 else 0.0}

    seed_summary = {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "metrics_capped": {m: seed_stats("metrics_capped", m) for m in ("rmse", "mae", "r2_score", "nasa_score")},
        "metrics_uncapped": {m: seed_stats("metrics_uncapped", m) for m in ("rmse", "mae", "r2_score", "nasa_score")},
        "per_seed": seed_results,
    }

    # ── Save primary model, scaler and history ───────────────────────────────
    best_model.save(BASE_DIR / "lstm_rul_model.keras")
    joblib.dump(best_scaler, BASE_DIR / "scaler.gz")
    with open(BASE_DIR / "training_history.json", "w") as f:
        json.dump(primary_history, f, indent=2)
    print("\n💾 Model saved to 'lstm_rul_model.keras'; scaler to 'scaler.gz'; history to 'training_history.json'.")

    metrics = {
        "dataset": "NASA C-MAPSS FD001",
        "test_engines": len(primary["per_engine"]),
        "rul_cap": primary["rul_cap"],
        "sequence_length": primary["sequence_length"],
        "architecture": primary["architecture"],
        "primary_seed": primary["seed"],
        "best_epochs": primary.get("best_epochs"),
        "refit_on_all_engines": primary.get("refit_on_all_engines", False),
        "metrics_capped": primary["metrics_capped"],
        "metrics_uncapped": primary["metrics_uncapped"],
        "train_window_rmse": primary["train_window_rmse"],
        "validation_window_rmse": primary["validation_window_rmse"],
        "early_late": primary["early_late"],
        "validation_engines": primary["validation_engines"],
        "per_engine": primary["per_engine"],
        "sample_predictions": primary["per_engine"][:20],
        "seed_summary": seed_summary,
    }

    with open(BASE_DIR / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("📊 Metrics exported to 'model_metrics.json'.")

    if args.analysis:
        print("\n🧪 Running baselines (plain LSTM, 1D-CNN, Random Forest)...")
        baselines = evaluate_baselines(seed=0, epochs=args.epochs)
        print("🧪 Running window-length and RUL-cap ablations (this retrains several models)...")
        ablations = evaluate_ablations(seed=0, epochs=args.epochs)
        with open(BASE_DIR / "model_analysis.json", "w") as f:
            json.dump(
                {
                    "baselines": baselines,
                    "ablations": ablations,
                    "note": "Metrics use the corrected NASA score and are reported for capped and uncapped truth.",
                },
                f,
                indent=2,
            )
        print("💾 Analysis exported to 'model_analysis.json'.")

    print("\n🎯 Evaluation complete (primary seed):")
    print(f"   • Capped truth    RMSE {primary['metrics_capped']['rmse']:.2f} | MAE {primary['metrics_capped']['mae']:.2f} | "
          f"R² {primary['metrics_capped']['r2_score']:.4f} | NASA {primary['metrics_capped']['nasa_score']:.2f}")
    print(f"   • Uncapped truth  RMSE {primary['metrics_uncapped']['rmse']:.2f} | MAE {primary['metrics_uncapped']['mae']:.2f} | "
          f"R² {primary['metrics_uncapped']['r2_score']:.4f} | NASA {primary['metrics_uncapped']['nasa_score']:.2f}")
    print(f"   • Early/late: {primary['early_late']}")


if __name__ == "__main__":
    main()
