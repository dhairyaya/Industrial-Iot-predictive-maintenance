"""C-MAPSS subset loading, channel detection and regime-aware scaling.

The module supports all four FD001--FD004 subsets.  Preprocessing is always
fitted on the *training* split of a subset only; test rows are transformed with
those training statistics and never participate in channel detection, regime
clustering or scaler fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = Path(__file__).resolve().parent.parent
CMAPS_DIR = BASE_DIR / "CMaps"

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
OP_COLUMNS = ["op1", "op2", "op3"]
SENSOR_COLUMNS = [f"s{i}" for i in range(1, 22)]
BASE_COLUMNS = ["engine_id", "cycle"] + OP_COLUMNS + SENSOR_COLUMNS
RAW_COLUMNS = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + SENSOR_COLUMNS
RAW_TO_OP = {"setting_1": "op1", "setting_2": "op2", "setting_3": "op3"}

# Operating-condition structure: FD002/FD004 have six regimes; FD001/FD003 use
# one regime so their behaviour matches the original FD001 pipeline.
REGIME_COUNTS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}

DEFAULT_RUL_CAP = 125
DEFAULT_WINDOW_LENGTH = 30
DEFAULT_RANDOM_STATE = 42
CONSTANT_TOLERANCE = 1e-12
KMEANS_N_INIT = 10


@dataclass
class PreparedSubset:
    """A loaded subset with training-only channel/regime/scaler statistics."""

    subset: str
    train_raw: pd.DataFrame
    test_raw: pd.DataFrame
    test_rul: np.ndarray
    train: pd.DataFrame
    test: pd.DataFrame
    active_channels: list[str]
    dropped_channels: list[str]
    regime_count: int
    cluster_centers: np.ndarray | None
    regime_scalers: list[MinMaxScaler]
    regime_row_counts_train: list[int]
    regime_row_counts_test: list[int]
    rul_cap: int | None
    window_length: int
    random_state: int


def _validate_subset(name: str) -> None:
    if name not in SUBSETS:
        raise ValueError(f"Unknown C-MAPSS subset {name!r}; expected one of {SUBSETS}")


def compute_rul(train_frame: pd.DataFrame, rul_cap: int | None = DEFAULT_RUL_CAP) -> np.ndarray:
    """Compute capped (or uncapped) training RUL labels for every row."""
    max_cycle = train_frame.groupby("engine_id")["cycle"].transform("max")
    rul = max_cycle - train_frame["cycle"]
    if rul_cap is not None:
        rul = rul.clip(upper=rul_cap)
    return rul.to_numpy()


def load_subset(
    name: str, rul_cap: int | None = DEFAULT_RUL_CAP
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load one C-MAPSS subset.

    Returns ``(train, test, test_rul)`` where both frames have columns
    ``engine_id, cycle, op1, op2, op3, s1..s21``.  The training frame also has
    the capped ``RUL`` label column; ``test_rul`` is the official test RUL.
    """
    _validate_subset(name)
    train = pd.read_csv(
        CMAPS_DIR / f"train_{name}.txt", sep=r"\s+", header=None, names=RAW_COLUMNS
    ).rename(columns=RAW_TO_OP)
    test = pd.read_csv(
        CMAPS_DIR / f"test_{name}.txt", sep=r"\s+", header=None, names=RAW_COLUMNS
    ).rename(columns=RAW_TO_OP)
    test_rul = (
        pd.read_csv(CMAPS_DIR / f"RUL_{name}.txt", header=None, names=["true_rul"])[
            "true_rul"
        ]
        .to_numpy()
    )
    train["RUL"] = compute_rul(train, rul_cap=rul_cap)
    return train, test, test_rul


def detect_constant_channels(
    train_frame: pd.DataFrame,
    sensor_columns: list[str] | None = None,
    tolerance: float = CONSTANT_TOLERANCE,
) -> list[str]:
    """Return channels whose range on the training frame is within tolerance."""
    columns = list(sensor_columns or SENSOR_COLUMNS)
    dropped = []
    for column in columns:
        values = train_frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite value found in training channel {column}")
        if float(values.max() - values.min()) <= tolerance:
            dropped.append(column)
    return dropped


def cluster_operating_regimes(
    train_frame: pd.DataFrame,
    n_regimes: int,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> np.ndarray:
    """K-means cluster the three operating settings on training rows only."""
    kmeans = KMeans(
        n_clusters=n_regimes,
        random_state=random_state,
        n_init=KMEANS_N_INIT,
    )
    kmeans.fit(train_frame[OP_COLUMNS].to_numpy(dtype=float))
    return kmeans.cluster_centers_.astype(float)


def assign_regimes(op_values: np.ndarray, cluster_centers: np.ndarray) -> np.ndarray:
    """Assign each row to its nearest operating-condition centroid."""
    values = np.asarray(op_values, dtype=float)
    centers = np.asarray(cluster_centers, dtype=float)
    distances = ((values[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def build_sequences(
    frame: pd.DataFrame,
    sensor_columns: list[str],
    sequence_length: int,
    label_column: str = "RUL",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return windows and labels; the label belongs to the last cycle in a window."""
    features, labels, groups = [], [], []
    for engine_id in frame["engine_id"].unique():
        engine_data = frame[frame["engine_id"] == engine_id]
        data_matrix = engine_data[sensor_columns].values
        labels_array = engine_data[label_column].values
        for i in range(len(engine_data) - sequence_length + 1):
            features.append(data_matrix[i : i + sequence_length])
            labels.append(labels_array[i + sequence_length - 1])
            groups.append(engine_id)
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.float32),
        np.asarray(groups),
    )


def build_test_windows(
    test_frame: pd.DataFrame,
    sensor_columns: list[str],
    sequence_length: int,
) -> np.ndarray:
    """Build one last-window input per test engine, preserving the old padding rule."""
    windows = []
    for engine_id in sorted(test_frame["engine_id"].unique()):
        engine_df = test_frame[test_frame["engine_id"] == engine_id]
        if len(engine_df) >= sequence_length:
            seq = engine_df[sensor_columns].tail(sequence_length).values
        else:
            first_row = engine_df[sensor_columns].iloc[0:1].values
            pad = np.repeat(first_row, sequence_length - len(engine_df), axis=0)
            seq = np.vstack([pad, engine_df[sensor_columns].values])
        windows.append(seq)
    return np.asarray(windows, dtype=np.float32)


def prepare_frames(
    subset: str,
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    test_rul: np.ndarray,
    rul_cap: int | None = DEFAULT_RUL_CAP,
    window_length: int = DEFAULT_WINDOW_LENGTH,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> PreparedSubset:
    """Fit all preprocessing on ``train_raw`` and transform train/test frames.

    Exposed separately from :func:`prepare_subset` so tests can supply modified
    frames and verify that test rows never influence training statistics.
    """
    _validate_subset(subset)
    train_raw = train_raw.copy()
    test_raw = test_raw.copy()
    test_rul = np.asarray(test_rul)
    train_raw["RUL"] = compute_rul(train_raw, rul_cap=rul_cap)

    dropped_channels = detect_constant_channels(train_raw)
    active_channels = [c for c in SENSOR_COLUMNS if c not in dropped_channels]
    if not active_channels:
        raise ValueError(f"No active sensor channels remain for {subset}")

    regime_count = REGIME_COUNTS[subset]
    if regime_count == 1:
        cluster_centers = None
        train_regimes = np.zeros(len(train_raw), dtype=int)
        test_regimes = np.zeros(len(test_raw), dtype=int)
    else:
        cluster_centers = cluster_operating_regimes(
            train_raw, n_regimes=regime_count, random_state=random_state
        )
        train_regimes = assign_regimes(
            train_raw[OP_COLUMNS].to_numpy(dtype=float), cluster_centers
        )
        test_regimes = assign_regimes(
            test_raw[OP_COLUMNS].to_numpy(dtype=float), cluster_centers
        )

    train_scaled = train_raw.copy()
    test_scaled = test_raw.copy()
    # Sensor columns can be integer-typed; scaled values must be assigned into
    # float storage.
    train_scaled[active_channels] = train_scaled[active_channels].astype(float)
    test_scaled[active_channels] = test_scaled[active_channels].astype(float)
    train_scaled["regime"] = train_regimes.astype(int)
    test_scaled["regime"] = test_regimes.astype(int)

    regime_scalers: list[MinMaxScaler] = []
    for regime in range(regime_count):
        train_mask = train_regimes == regime
        if not train_mask.any():
            raise ValueError(f"Regime {regime} has no training rows for {subset}")
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(train_raw.loc[train_mask, active_channels])
        regime_scalers.append(scaler)
        train_scaled.loc[train_mask, active_channels] = scaler.transform(
            train_raw.loc[train_mask, active_channels]
        )
        test_mask = test_regimes == regime
        if test_mask.any():
            test_scaled.loc[test_mask, active_channels] = scaler.transform(
                test_raw.loc[test_mask, active_channels]
            )

    return PreparedSubset(
        subset=subset,
        train_raw=train_raw,
        test_raw=test_raw,
        test_rul=test_rul,
        train=train_scaled,
        test=test_scaled,
        active_channels=active_channels,
        dropped_channels=dropped_channels,
        regime_count=regime_count,
        cluster_centers=cluster_centers,
        regime_scalers=regime_scalers,
        regime_row_counts_train=np.bincount(
            train_regimes, minlength=regime_count
        ).astype(int).tolist(),
        regime_row_counts_test=np.bincount(
            test_regimes, minlength=regime_count
        ).astype(int).tolist(),
        rul_cap=rul_cap,
        window_length=window_length,
        random_state=random_state,
    )


def prepare_subset(
    name: str,
    rul_cap: int | None = DEFAULT_RUL_CAP,
    window_length: int = DEFAULT_WINDOW_LENGTH,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> PreparedSubset:
    """Load and preprocess one subset using training-only statistics."""
    train_raw, test_raw, test_rul = load_subset(name, rul_cap=rul_cap)
    return prepare_frames(
        name,
        train_raw,
        test_raw,
        test_rul,
        rul_cap=rul_cap,
        window_length=window_length,
        random_state=random_state,
    )


def build_channels_manifest(
    rul_cap: int | None = DEFAULT_RUL_CAP,
    window_length: int = DEFAULT_WINDOW_LENGTH,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict:
    """Return the deterministic channel/regime manifest for all subsets."""
    manifest = {
        "milestone": "M1",
        "generated_by": "scripts/build_channels.py",
        "constant_channel_tolerance": CONSTANT_TOLERANCE,
        "default_rul_cap": rul_cap,
        "default_window_length": window_length,
        "regime_algorithm": "KMeans on op1..op3 (training rows only), nearest-centroid assignment",
        "kmeans_n_init": KMEANS_N_INIT,
        "scaler": "MinMaxScaler(feature_range=(0, 1)) per regime, fit on training rows only",
        "subsets": {},
    }
    for subset in SUBSETS:
        prepared = prepare_subset(
            subset,
            rul_cap=rul_cap,
            window_length=window_length,
            random_state=random_state,
        )
        clustered = prepared.regime_count > 1
        manifest["subsets"][subset] = {
            "regime_count": prepared.regime_count,
            "regime_method": "kmeans" if clustered else "single_regime",
            "kmeans_random_state": random_state if clustered else None,
            "kmeans_n_init": KMEANS_N_INIT if clustered else None,
            "cluster_centers": (
                [] if prepared.cluster_centers is None else prepared.cluster_centers.tolist()
            ),
            "dropped_channels": prepared.dropped_channels,
            "active_channels": prepared.active_channels,
            "n_dropped_channels": len(prepared.dropped_channels),
            "n_active_channels": len(prepared.active_channels),
            "n_train_rows": int(len(prepared.train_raw)),
            "n_test_rows": int(len(prepared.test_raw)),
            "regime_row_counts_train": prepared.regime_row_counts_train,
            "regime_row_counts_test": prepared.regime_row_counts_test,
        }
    return manifest
