"""Protocol hygiene tests: fold-only preprocessing must not see validation rows."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cmapss  # noqa: E402
import protocol  # noqa: E402

SEED = 42
RUL_CAP = 125
WINDOW = 30


def _prepare_and_split(subset, train_raw, test_raw, test_rul):
    prepared = cmapss.prepare_frames(
        subset,
        train_raw,
        test_raw,
        test_rul,
        rul_cap=RUL_CAP,
        window_length=WINDOW,
    )
    return prepared, protocol.build_protocol_arrays(
        prepared, SEED, fold_only_preprocessing=True
    )


@pytest.mark.parametrize("subset", ["FD001", "FD002"])
def test_validation_rows_do_not_affect_fold_scaler_and_kmeans(subset):
    """Outlier validation rows must leave 85 %-fold scaler/KMeans stats intact."""
    train_raw, test_raw, test_rul = cmapss.load_subset(subset, rul_cap=RUL_CAP)
    baseline_prepared, baseline = _prepare_and_split(
        subset, train_raw, test_raw, test_rul
    )

    # Corrupt the active sensors and operating settings of validation engines
    # only.  Dropped channels stay untouched so channel selection is unchanged.
    modified_train = train_raw.copy()
    val_mask = modified_train["engine_id"].isin(baseline.val_engines)
    assert val_mask.any()
    corrupt_columns = baseline_prepared.active_channels + cmapss.OP_COLUMNS
    modified_train.loc[val_mask, corrupt_columns] = (
        modified_train.loc[val_mask, corrupt_columns].astype(float) * 1e6 + 999.0
    )
    modified_prepared, modified = _prepare_and_split(
        subset, modified_train, test_raw, test_rul
    )

    assert baseline.preprocessing_mode == "fold_only"
    assert modified.preprocessing_mode == "fold_only"
    assert baseline.train_engines == modified.train_engines
    assert baseline.val_engines == modified.val_engines
    assert len(baseline.fold_scaler_stats) == baseline_prepared.regime_count

    # Fold-only scaler statistics must be bit-for-bit identical.
    for regime, (base_stats, mod_stats) in enumerate(
        zip(baseline.fold_scaler_stats, modified.fold_scaler_stats)
    ):
        for key in ("data_min", "data_max", "data_range", "scale", "min"):
            np.testing.assert_array_equal(
                mod_stats[key],
                base_stats[key],
                err_msg=f"{subset} regime {regime} fold scaler {key} changed",
            )

    # Fold-only KMeans centres must also be identical (FD002 clusters; FD001 is
    # single-regime and has no centres).
    if subset == "FD002":
        assert baseline.fold_cluster_centers is not None
        assert modified.fold_cluster_centers is not None
        np.testing.assert_array_equal(
            modified.fold_cluster_centers, baseline.fold_cluster_centers
        )
    else:
        assert baseline.fold_cluster_centers is None
        assert modified.fold_cluster_centers is None

    # Training fold arrays are unchanged; validation arrays do change because
    # the outlier rows are transformed with the unchanged fold scaler.
    np.testing.assert_array_equal(modified.X_train, baseline.X_train)
    np.testing.assert_array_equal(modified.y_train, baseline.y_train)
    np.testing.assert_array_equal(modified.y_val, baseline.y_val)
    assert not np.array_equal(modified.X_val, baseline.X_val)

    # The full-training refit statistics legitimately see all training engines,
    # so the outlier validation rows do change those (and only those).
    assert modified.full_scaler_stats != baseline.full_scaler_stats
    if subset == "FD002":
        assert not np.array_equal(
            modified.full_cluster_centers, baseline.full_cluster_centers
        )


def test_legacy_flag_restores_m1_full_train_preprocessing():
    """The explicit legacy flag keeps full-training scaling for M1 parity."""
    train_raw, test_raw, test_rul = cmapss.load_subset("FD001", rul_cap=RUL_CAP)
    baseline_prepared = cmapss.prepare_frames(
        "FD001", train_raw, test_raw, test_rul, rul_cap=RUL_CAP, window_length=WINDOW
    )
    baseline = protocol.build_protocol_arrays(
        baseline_prepared, SEED, fold_only_preprocessing=True
    )

    # Make validation rows extreme, then compare legacy and fold-only modes on
    # the same modified training frame.
    modified_train = train_raw.copy()
    val_mask = modified_train["engine_id"].isin(baseline.val_engines)
    modified_train.loc[val_mask, baseline_prepared.active_channels] = (
        modified_train.loc[val_mask, baseline_prepared.active_channels].astype(float)
        * 1e6
        + 999.0
    )
    modified_prepared = cmapss.prepare_frames(
        "FD001",
        modified_train,
        test_raw,
        test_rul,
        rul_cap=RUL_CAP,
        window_length=WINDOW,
    )
    legacy = protocol.build_protocol_arrays(
        modified_prepared, SEED, fold_only_preprocessing=False
    )
    fold_only = protocol.build_protocol_arrays(
        modified_prepared, SEED, fold_only_preprocessing=True
    )

    assert legacy.preprocessing_mode == "legacy_full_train"
    assert fold_only.preprocessing_mode == "fold_only"
    assert legacy.fold_scaler_stats == legacy.full_scaler_stats
    assert legacy.fold_scaler_stats != fold_only.fold_scaler_stats
    # Fold-only training arrays and scaler stats ignore the corrupted validation
    # rows; the validation inputs themselves are still the corrupted rows.
    assert fold_only.fold_scaler_stats == baseline.fold_scaler_stats
    np.testing.assert_array_equal(fold_only.X_train, baseline.X_train)
    assert not np.array_equal(fold_only.X_val, baseline.X_val)
    # Legacy scales the same arrays with the contaminated full-training fit.
    assert not np.array_equal(legacy.X_train, fold_only.X_train)
    assert not np.array_equal(legacy.X_val, fold_only.X_val)
    # The 100 % refit arrays use full-training preprocessing in both modes.
    np.testing.assert_array_equal(legacy.X_all, fold_only.X_all)
    np.testing.assert_array_equal(legacy.X_test, fold_only.X_test)
