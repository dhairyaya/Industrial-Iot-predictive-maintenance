"""Unit tests for src/cmapss.py (channel dropping, regimes, leakage, padding)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cmapss  # noqa: E402


@pytest.fixture(scope="module")
def prepared_all():
    return {
        name: cmapss.prepare_subset(name, rul_cap=125, window_length=30)
        for name in cmapss.SUBSETS
    }


def test_load_subset_columns_rul_and_cap():
    train, test, test_rul = cmapss.load_subset("FD001", rul_cap=125)
    assert list(train.columns[: len(cmapss.BASE_COLUMNS)]) == cmapss.BASE_COLUMNS
    assert list(test.columns) == cmapss.BASE_COLUMNS
    assert "RUL" in train.columns
    assert len(test_rul) == test["engine_id"].nunique()
    assert int(train["RUL"].max()) == 125
    assert int(train["RUL"].min()) == 0

    train_uncapped, _, _ = cmapss.load_subset("FD001", rul_cap=None)
    assert int(train_uncapped["RUL"].max()) > 125


def test_channel_dropping_is_computed_from_training_data(prepared_all):
    # FD001 and FD003 are not identical: s10 varies in FD003, so a hard-coded
    # FD001 drop list would be wrong.
    assert prepared_all["FD001"].dropped_channels == [
        "s1", "s5", "s10", "s16", "s18", "s19",
    ]
    assert prepared_all["FD003"].dropped_channels == [
        "s1", "s5", "s16", "s18", "s19",
    ]
    # FD002/FD004 vary globally because of the operating conditions, so no
    # channel is constant over the whole training set.
    assert prepared_all["FD002"].dropped_channels == []
    assert prepared_all["FD004"].dropped_channels == []

    for name, prepared in prepared_all.items():
        assert prepared.active_channels == [
            c for c in cmapss.SENSOR_COLUMNS if c not in prepared.dropped_channels
        ]
        assert not set(prepared.active_channels) & set(prepared.dropped_channels)


def test_regime_assignment_counts_for_all_subsets(prepared_all):
    assert prepared_all["FD001"].regime_count == 1
    assert prepared_all["FD002"].regime_count == 6
    assert prepared_all["FD003"].regime_count == 1
    assert prepared_all["FD004"].regime_count == 6

    for name in ("FD001", "FD003"):
        prepared = prepared_all[name]
        assert prepared.cluster_centers is None
        assert set(prepared.train["regime"].unique()) == {0}
        assert set(prepared.test["regime"].unique()) == {0}

    for name in ("FD002", "FD004"):
        prepared = prepared_all[name]
        assert prepared.cluster_centers is not None
        assert prepared.cluster_centers.shape == (6, 3)
        assert set(prepared.train["regime"].unique()) == set(range(6))
        assert set(prepared.test["regime"].unique()) == set(range(6))

        # Regimes must be the nearest-centroid assignment.
        ops = prepared.train[cmapss.OP_COLUMNS].to_numpy(dtype=float)[:500]
        expected = ((ops[:, None, :] - prepared.cluster_centers[None, :, :]) ** 2).sum(
            axis=2
        ).argmin(axis=1)
        assert np.array_equal(prepared.train["regime"].to_numpy()[:500], expected)


def test_no_test_data_used_in_clustering_or_scaling():
    # FD002 covers both k-means clustering and per-regime scaling.  Replacing
    # test operating settings and sensor values with extreme outliers must not
    # change any statistic fitted from the training frame.
    train_raw, test_raw, test_rul = cmapss.load_subset("FD002", rul_cap=125)
    baseline = cmapss.prepare_frames("FD002", train_raw, test_raw, test_rul)

    test_extreme = test_raw.copy()
    test_extreme[cmapss.OP_COLUMNS] = test_extreme[cmapss.OP_COLUMNS] + 12345.0
    test_extreme[cmapss.SENSOR_COLUMNS] = (
        test_extreme[cmapss.SENSOR_COLUMNS] * 1e6 + 999.0
    )
    outlier = cmapss.prepare_frames("FD002", train_raw, test_extreme, test_rul)

    assert outlier.dropped_channels == baseline.dropped_channels
    np.testing.assert_array_equal(outlier.cluster_centers, baseline.cluster_centers)
    for regime in range(6):
        np.testing.assert_array_equal(
            outlier.regime_scalers[regime].data_min_,
            baseline.regime_scalers[regime].data_min_,
        )
        np.testing.assert_array_equal(
            outlier.regime_scalers[regime].data_max_,
            baseline.regime_scalers[regime].data_max_,
        )
        np.testing.assert_array_equal(
            outlier.regime_scalers[regime].scale_,
            baseline.regime_scalers[regime].scale_,
        )
    np.testing.assert_array_equal(
        outlier.train[baseline.active_channels].to_numpy(),
        baseline.train[baseline.active_channels].to_numpy(),
    )

    # Scaler bounds equal training-only bounds within each regime.
    for regime in range(6):
        rows = train_raw[baseline.train["regime"] == regime]
        np.testing.assert_allclose(
            baseline.regime_scalers[regime].data_min_,
            rows[baseline.active_channels].min().to_numpy(),
            rtol=0,
            atol=0,
        )
        np.testing.assert_allclose(
            baseline.regime_scalers[regime].data_max_,
            rows[baseline.active_channels].max().to_numpy(),
            rtol=0,
            atol=0,
        )

    # FD001 covers the single-regime scaling path.
    train1, test1, rul1 = cmapss.load_subset("FD001", rul_cap=125)
    baseline1 = cmapss.prepare_frames("FD001", train1, test1, rul1)
    test1_extreme = test1.copy()
    test1_extreme[cmapss.SENSOR_COLUMNS] = test1_extreme[cmapss.SENSOR_COLUMNS] * 1e6
    outlier1 = cmapss.prepare_frames("FD001", train1, test1_extreme, rul1)
    np.testing.assert_array_equal(
        outlier1.regime_scalers[0].data_min_, baseline1.regime_scalers[0].data_min_
    )
    np.testing.assert_array_equal(
        outlier1.regime_scalers[0].data_max_, baseline1.regime_scalers[0].data_max_
    )
    np.testing.assert_allclose(
        baseline1.regime_scalers[0].data_min_,
        train1[baseline1.active_channels].min().to_numpy(),
        rtol=0,
        atol=0,
    )


def test_short_test_engine_padding_unchanged():
    frame = pd.DataFrame(
        {
            "engine_id": [1] * 5,
            "cycle": [1, 2, 3, 4, 5],
            "s1": [10.0, 11.0, 12.0, 13.0, 14.0],
            "s2": [20.0, 21.0, 22.0, 23.0, 24.0],
        }
    )
    windows = cmapss.build_test_windows(frame, ["s1", "s2"], 30)
    assert windows.shape == (1, 30, 2)
    assert windows.dtype == np.float32
    np.testing.assert_array_equal(
        windows[0, :25], np.repeat([[10.0, 20.0]], 25, axis=0)
    )
    np.testing.assert_array_equal(windows[0, 25:], frame[["s1", "s2"]].to_numpy())

    # An engine at least as long as the window uses its last 30 cycles.
    long_frame = pd.DataFrame(
        {
            "engine_id": [2] * 40,
            "cycle": np.arange(1, 41),
            "s1": np.arange(40, dtype=float),
            "s2": np.arange(40, dtype=float) + 0.5,
        }
    )
    long_window = cmapss.build_test_windows(long_frame, ["s1", "s2"], 30)
    assert long_window.shape == (1, 30, 2)
    np.testing.assert_array_equal(
        long_window[0], long_frame[["s1", "s2"]].tail(30).to_numpy()
    )
