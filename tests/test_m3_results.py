"""M3 result integrity tests for results/v2/fd001_5seed.json.

Checks the pre-registered 9 arms x 5 seeds = 45 rows, the M2-compatible schema
plus source, finite metrics, refit/determinism flags, prediction artifacts and
that the ddof=1 aggregate summary is exactly reproducible from the per-seed
rows.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_DIR = REPO_ROOT / "results" / "v2"
M3_PATH = V2_DIR / "fd001_5seed.json"

SEEDS = [42, 43, 44, 45, 46]
ARMS = [
    "bilstm_cap125_win30",
    "lstm_cap125_win30",
    "cnn_cap125_win30",
    "random_forest_cap125_win30",
    "bilstm_cap125_win20",
    "bilstm_cap125_win50",
    "bilstm_cap100_win30",
    "bilstm_cap150_win30",
    "bilstm_cap_none_win30",
]
RF_ARM = "random_forest_cap125_win30"
METRICS = ("rmse", "mae", "r2_score", "nasa_score")
M2_SOURCE = "m2_fd001_seed42_all.json"
M3_SOURCE = "m3_fd001_fresh_run"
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


@pytest.fixture(scope="module")
def data():
    assert M3_PATH.is_file(), f"Missing {M3_PATH}"
    return json.loads(M3_PATH.read_text(encoding="utf-8"))


def _finite(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def test_metadata_complete_and_scope_note(data):
    assert data["milestone"] == "M3"
    assert data["subset"] == "FD001"
    assert data["seeds"] == SEEDS
    assert data["pre_registered_seeds"] == SEEDS
    assert data["complete"] is True
    assert data["n_arms"] == 9
    assert data["n_runs_expected"] == 45
    assert data["n_runs_present"] == 45
    assert data["missing_runs"] == []

    scope = data["scope_note"].lower()
    assert "m5" in scope and "tuned" in scope
    assert "not part of m3" in scope

    protocol = data["protocol"]
    assert protocol["fold_only_preprocessing"] is True
    assert protocol["truth_conventions"] == ["capped_125", "uncapped"]
    assert protocol["evaluation_rul_cap"] == 125
    assert protocol["batch_size"] == 64
    assert protocol["cuda_op_determinism_enabled"] is True
    assert protocol["n_runs_expected"] == 45
    assert protocol["seeds"] == SEEDS
    assert protocol["arms"] == ARMS
    assert protocol["random_forest"]["random_state"].startswith("seed")
    assert protocol["random_forest"]["n_estimators"] == 200
    assert protocol["random_forest"]["n_jobs"] == -1

    reuse = data["reuse"]
    assert reuse["seed"] == 42
    assert reuse["source_file"] == "results/v2/fd001_seed42_all.json"
    assert reuse["verified"] is True
    assert reuse["n_reused_rows_in_final"] == 9
    assert reuse["fresh_source_value"] == M3_SOURCE

    disk = data["disk_check"]
    assert disk["command"] == "df -h /"
    for key in ("start", "end"):
        assert "Filesystem" in disk[key] and "Mounted on" in disk[key]
        assert "/dev/" in disk[key]
    runtime = data["runtime"]
    assert runtime["total_wall_clock_s"] > 0
    assert runtime["sum_row_wall_clock_s_all_rows"] > 0
    assert runtime["fresh_row_count_in_final"] == 36
    assert runtime["reused_m2_row_count_in_final"] == 9


def test_exactly_45_rows_full_cartesian_product(data):
    rows = data["rows"]
    assert len(rows) == 45
    keys = [(row["arm"], row["seed"]) for row in rows]
    assert len(set(keys)) == 45
    expected = {(arm, seed) for arm in ARMS for seed in SEEDS}
    assert set(keys) == expected
    assert all(rows.count(row) == 1 for row in rows)

    # All rows share the exact same schema including source.
    key_sets = {tuple(sorted(row.keys())) for row in rows}
    assert len(key_sets) == 1
    assert set(rows[0].keys()) == REQUIRED_ROW_KEYS

    sources = [row["source"] for row in rows]
    assert sources.count(M2_SOURCE) == 9
    assert sources.count(M3_SOURCE) == 36
    for row in rows:
        if row["seed"] == 42:
            assert row["source"] == M2_SOURCE
        else:
            assert row["source"] == M3_SOURCE


@pytest.mark.parametrize("arm", ARMS)
def test_row_schema_metrics_refit_and_predictions(data, arm):
    rows = [row for row in data["rows"] if row["arm"] == arm]
    assert [row["seed"] for row in rows] == SEEDS
    for row in rows:
        seed = row["seed"]
        assert row["subset"] == "FD001"
        assert row["refit"] is True
        assert row["fold_only_preprocessing"] is True
        assert row["early_stopping_patience"] == 6
        assert row["truth_conventions"] == ["capped_125", "uncapped"]
        assert row["evaluation_rul_cap"] == 125
        assert row["cuda_op_determinism"] is True
        assert _finite(row["val_rmse"]) and row["val_rmse"] >= 0
        assert _finite(row["wall_clock_s"]) and row["wall_clock_s"] > 0

        for convention in ("metrics_capped", "metrics_uncapped"):
            block = row[convention]
            assert isinstance(block, dict)
            assert set(block.keys()) == set(METRICS)
            for metric in METRICS:
                assert block[metric] is not None
                assert _finite(block[metric]), (arm, seed, convention, metric)

        if arm == RF_ARM:
            assert row["device"] == "CPU"
            assert row["batch_size"] is None
            assert row["epoch_count"] is None
            assert row["fit_epochs_run"] is None
            assert row["refit_epochs_run"] is None
            hp = row["hyperparameters"]
            assert hp["n_estimators"] == 200
            assert hp["n_jobs"] == -1
            assert hp["random_state"] == seed
            assert hp["max_depth"] is None
            assert hp["min_samples_leaf"] == 1
            assert hp["max_features"] == 1.0
        else:
            assert row["device"] == "GPU:0"
            assert row["batch_size"] == 64
            assert isinstance(row["epoch_count"], int)
            assert 1 <= row["epoch_count"] <= 40
            assert row["fit_epochs_run"] >= row["epoch_count"]
            assert row["refit_epochs_run"] == row["epoch_count"]
            hp = row["hyperparameters"]
            assert hp["max_epochs"] == 40
            assert hp["early_stopping_patience"] == 6
            assert hp["fold_only_preprocessing"] is True
            assert hp["refit_epochs"] == "selected_epochs"

        expected_relpath = f"results/v2/predictions/fd001_seed{seed}_{arm}.json"
        assert row["per_engine_predictions_path"] == expected_relpath
        prediction_file = REPO_ROOT / expected_relpath
        assert prediction_file.is_file(), expected_relpath
        per_engine_file = json.loads(prediction_file.read_text(encoding="utf-8"))
        assert len(per_engine_file) == 100
        assert [entry["engine_id"] for entry in per_engine_file] == list(
            range(1, 101)
        )
        assert row["per_engine"] == per_engine_file
        assert len(row["per_engine"]) == 100
        for entry in row["per_engine"]:
            assert _finite(entry["predicted_rul"])
            assert entry["actual_rul_capped"] == min(
                max(entry["actual_rul"], 0), 125
            )


def test_summary_ddof1_math_matches_rows(data):
    summary = data["summary"]
    assert summary["seed_order"] == SEEDS
    assert list(summary["arms"].keys()) == ARMS

    rows = data["rows"]
    for arm in ARMS:
        arm_summary = summary["arms"][arm]
        arm_rows = [
            next(row for row in rows if row["arm"] == arm and row["seed"] == seed)
            for seed in SEEDS
        ]
        assert arm_summary["n_seeds"] == 5
        assert arm_summary["metrics_capped"].keys() == set(METRICS)
        assert arm_summary["metrics_uncapped"].keys() == set(METRICS)
        for convention in ("metrics_capped", "metrics_uncapped"):
            for metric in METRICS:
                stats = arm_summary[convention][metric]
                values = [row[convention][metric] for row in arm_rows]
                assert stats["values"] == values
                assert stats["n"] == 5
                expected_mean = round(float(statistics.fmean(values)), 4)
                expected_std = round(float(statistics.stdev(values)), 4)
                assert stats["mean"] == pytest.approx(expected_mean, abs=1e-9)
                assert stats["std_ddof1"] == pytest.approx(expected_std, abs=1e-9)
                assert stats["min"] == round(float(min(values)), 4)
                assert stats["max"] == round(float(max(values)), 4)
                assert _finite(stats["mean"]) and _finite(stats["std_ddof1"])

        epoch = arm_summary["epoch_count"]
        epoch_values = [row["epoch_count"] for row in arm_rows]
        assert epoch["values"] == epoch_values
        if arm == RF_ARM:
            assert epoch_values == [None] * 5
            assert epoch["n"] == 0
            assert epoch["mean"] is None
            assert epoch["std_ddof1"] is None
            assert epoch["min"] is None
            assert epoch["max"] is None
        else:
            assert epoch["n"] == 5
            assert epoch["mean"] == pytest.approx(
                round(float(statistics.fmean(epoch_values)), 3), abs=1e-9
            )
            assert epoch["std_ddof1"] == pytest.approx(
                round(float(statistics.stdev(epoch_values)), 3), abs=1e-9
            )
            assert epoch["min"] == round(float(min(epoch_values)), 3)
            assert epoch["max"] == round(float(max(epoch_values)), 3)

        wall = arm_summary["wall_clock_s"]
        wall_values = [row["wall_clock_s"] for row in arm_rows]
        assert wall["values"] == wall_values
        assert wall["n"] == 5
        assert wall["mean"] == pytest.approx(
            round(float(statistics.fmean(wall_values)), 3), abs=1e-9
        )
        assert wall["std_ddof1"] == pytest.approx(
            round(float(statistics.stdev(wall_values)), 3), abs=1e-9
        )
        assert wall["min"] == round(float(min(wall_values)), 3)
        assert wall["max"] == round(float(max(wall_values)), 3)
        assert wall["total"] == pytest.approx(
            round(float(sum(wall_values)), 3), abs=1e-9
        )
