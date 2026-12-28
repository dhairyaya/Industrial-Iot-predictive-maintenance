"""The single training/evaluation protocol used for every model and subset.

Protocol:
1. Engine-grouped validation split: 15 % of training engines via
   ``GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)``.
2. Fit scalers (and KMeans operating regimes for FD002/FD004) on the 85 %
   training-engine fold only, transform the 15 % validation fold with those
   fold statistics, and fit the model with early stopping on ``val_loss``
   (patience 6, restore best weights).
3. Refit the preprocessing statistics and the same architecture on all
   training engines for the selected epoch count.
4. Evaluate test engines using their last 30 cycles (padding rule unchanged).

``fold_only_preprocessing=False`` preserves the legacy M1 behaviour where a
single scaler/KMeans fit on all training engines was used for both the
validation and refit phases; it exists only for exact M1 parity checks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

from cmapss import (
    PreparedSubset,
    build_sequences,
    build_test_windows,
    fit_preprocessing,
    transform_frame,
)

VALIDATION_FRACTION = 0.15
EARLY_STOPPING_PATIENCE = 6
DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 64
DEFAULT_WINDOW_LENGTH = 30


@dataclass
class ProtocolSplit:
    train_engines: set[int]
    val_engines: set[int]
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_all: np.ndarray
    y_all: np.ndarray
    X_test: np.ndarray
    test_engine_ids: list[int]
    preprocessing_mode: str
    fold_scaler_stats: list[dict]
    full_scaler_stats: list[dict]
    fold_cluster_centers: np.ndarray | None
    full_cluster_centers: np.ndarray | None


def scaler_stats(scaler) -> dict:
    """Return JSON-friendly MinMaxScaler statistics for one regime."""
    return {
        "data_min": scaler.data_min_.astype(float).tolist(),
        "data_max": scaler.data_max_.astype(float).tolist(),
        "data_range": scaler.data_range_.astype(float).tolist(),
        "scale": scaler.scale_.astype(float).tolist(),
        "min": scaler.min_.astype(float).tolist(),
    }


class EpochTimer(tf.keras.callbacks.Callback):
    """Record wall-clock seconds for each epoch (training + validation)."""

    def __init__(self) -> None:
        super().__init__()
        self.epoch_seconds: list[float] = []
        self._epoch_start: float | None = None

    def on_epoch_begin(self, epoch, logs=None) -> None:  # noqa: D102
        self._epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None) -> None:  # noqa: D102
        if self._epoch_start is not None:
            self.epoch_seconds.append(time.perf_counter() - self._epoch_start)


def split_engines(
    train_frame,
    seed: int,
    validation_fraction: float = VALIDATION_FRACTION,
) -> tuple[set[int], set[int]]:
    """Return the grouped train/validation engine IDs for one seed."""
    engine_ids = train_frame["engine_id"].unique()
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=validation_fraction, random_state=seed
    )
    train_idx, val_idx = next(splitter.split(engine_ids, groups=engine_ids))
    return set(engine_ids[train_idx]), set(engine_ids[val_idx])


def build_protocol_arrays(
    prepared: PreparedSubset,
    seed: int,
    validation_fraction: float = VALIDATION_FRACTION,
    window_length: int | None = None,
    fold_only_preprocessing: bool = True,
) -> ProtocolSplit:
    """Build the train/validation/all-train/test arrays for one seed.

    With ``fold_only_preprocessing=True`` (the M2 protocol), scalers and KMeans
    centres used during early stopping are fitted on the 85 % training-engine
    fold only; validation rows are transformed with those fold statistics.
    ``X_all``/``X_test`` use the full-training preprocessing for the final refit
    and test evaluation.  Passing ``False`` reproduces the legacy M1 arrays
    exactly.
    """
    sequence_length = prepared.window_length if window_length is None else window_length
    sensors = prepared.active_channels
    train_engines, val_engines = split_engines(
        prepared.train, seed, validation_fraction=validation_fraction
    )

    train_raw_fold = prepared.train_raw[
        prepared.train_raw["engine_id"].isin(train_engines)
    ]
    val_raw_fold = prepared.train_raw[
        prepared.train_raw["engine_id"].isin(val_engines)
    ]

    if fold_only_preprocessing:
        fold_fit = fit_preprocessing(
            train_raw_fold,
            prepared.subset,
            active_channels=sensors,
            dropped_channels=prepared.dropped_channels,
            random_state=prepared.random_state,
        )
        df_fit = transform_frame(train_raw_fold, fold_fit)
        df_val = transform_frame(val_raw_fold, fold_fit)
        fold_scaler_stats = [scaler_stats(s) for s in fold_fit.regime_scalers]
        fold_cluster_centers = fold_fit.cluster_centers
        preprocessing_mode = "fold_only"
    else:
        df_fit = prepared.train[prepared.train["engine_id"].isin(train_engines)]
        df_val = prepared.train[prepared.train["engine_id"].isin(val_engines)]
        fold_scaler_stats = [scaler_stats(s) for s in prepared.regime_scalers]
        fold_cluster_centers = prepared.cluster_centers
        preprocessing_mode = "legacy_full_train"

    X_train, y_train, _ = build_sequences(df_fit, sensors, sequence_length)
    X_val, y_val, _ = build_sequences(df_val, sensors, sequence_length)
    X_all, y_all, _ = build_sequences(prepared.train, sensors, sequence_length)
    X_test = build_test_windows(prepared.test, sensors, sequence_length)
    test_engine_ids = sorted(int(e) for e in prepared.test["engine_id"].unique())
    full_scaler_stats = [scaler_stats(s) for s in prepared.regime_scalers]

    return ProtocolSplit(
        train_engines=train_engines,
        val_engines=val_engines,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_all=X_all,
        y_all=y_all,
        X_test=X_test,
        test_engine_ids=test_engine_ids,
        preprocessing_mode=preprocessing_mode,
        fold_scaler_stats=fold_scaler_stats,
        full_scaler_stats=full_scaler_stats,
        fold_cluster_centers=fold_cluster_centers,
        full_cluster_centers=prepared.cluster_centers,
    )


def fit_selected_model(
    model_factory,
    split: ProtocolSplit,
    seed: int,
    max_epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    verbose: int = 0,
    patience: int = EARLY_STOPPING_PATIENCE,
    set_seed_fn=None,
) -> dict:
    """Fit on non-validation engines with early stopping; return best weights."""
    seed_info = set_seed_fn(seed) if set_seed_fn is not None else None
    model = model_factory(split.X_train.shape[1], split.X_train.shape[2])
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=0,
    )
    timer = EpochTimer()
    history = model.fit(
        split.X_train,
        split.y_train,
        epochs=max_epochs,
        batch_size=batch_size,
        validation_data=(split.X_val, split.y_val),
        callbacks=[early_stopping, timer],
        verbose=verbose,
    )
    best_epochs = int(getattr(early_stopping, "best_epoch", None) or 0) + 1
    return {
        "model": model,
        "history": history.history,
        "selected_epochs": max(1, best_epochs),
        "early_stopping": early_stopping,
        "epoch_seconds": timer.epoch_seconds,
        "seed_info": seed_info,
    }


def refit_on_all_engines(
    model_factory,
    split: ProtocolSplit,
    selected_epochs: int,
    seed: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    verbose: int = 0,
    set_seed_fn=None,
) -> dict:
    """Refit a fresh model on every training engine for ``selected_epochs``."""
    seed_info = set_seed_fn(seed) if set_seed_fn is not None else None
    model = model_factory(split.X_all.shape[1], split.X_all.shape[2])
    timer = EpochTimer()
    history = model.fit(
        split.X_all,
        split.y_all,
        epochs=selected_epochs,
        batch_size=batch_size,
        callbacks=[timer],
        verbose=verbose,
    )
    return {
        "model": model,
        "history": history.history,
        "epoch_seconds": timer.epoch_seconds,
        "seed_info": seed_info,
    }


def predict_test(model, X_test: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Predict test engines and clip predictions at zero, matching the old rule."""
    predictions = model.predict(X_test, batch_size=batch_size, verbose=0).ravel()
    return np.clip(predictions.astype(float), 0, None)


def run_protocol(
    prepared: PreparedSubset,
    model_factory,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    verbose: int = 0,
    set_seed_fn=None,
    validation_fraction: float = VALIDATION_FRACTION,
    refit: bool = True,
    window_length: int | None = None,
    fold_only_preprocessing: bool = True,
) -> dict:
    """Execute the full protocol and return model, arrays, history and timings."""
    split = build_protocol_arrays(
        prepared,
        seed,
        validation_fraction=validation_fraction,
        window_length=window_length,
        fold_only_preprocessing=fold_only_preprocessing,
    )
    fitted = fit_selected_model(
        model_factory,
        split,
        seed,
        max_epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
        set_seed_fn=set_seed_fn,
    )
    model = fitted["model"]

    # Held-out window errors use the early-stopped model before the refit.
    train_window_pred = model.predict(split.X_train, verbose=0).ravel().clip(min=0)
    train_window_rmse = float(
        np.sqrt(mean_squared_error(split.y_train, train_window_pred))
    )
    val_window_pred = model.predict(split.X_val, verbose=0).ravel().clip(min=0)
    validation_window_rmse = float(
        np.sqrt(mean_squared_error(split.y_val, val_window_pred))
    )

    refit_result = None
    if refit:
        refit_result = refit_on_all_engines(
            model_factory,
            split,
            fitted["selected_epochs"],
            seed,
            batch_size=batch_size,
            verbose=verbose,
            set_seed_fn=set_seed_fn,
        )
        model = refit_result["model"]

    y_pred = predict_test(model, split.X_test)
    return {
        "model": model,
        "split": split,
        "y_pred": y_pred,
        "selected_epochs": fitted["selected_epochs"],
        "history": fitted["history"],
        "fit_epoch_seconds": fitted["epoch_seconds"],
        "fit_seed_info": fitted["seed_info"],
        "refit_history": None if refit_result is None else refit_result["history"],
        "refit_epoch_seconds": [] if refit_result is None else refit_result["epoch_seconds"],
        "refit_seed_info": None if refit_result is None else refit_result["seed_info"],
        "train_window_rmse": train_window_rmse,
        "validation_window_rmse": validation_window_rmse,
    }
