"""M0 reproduction checks for the committed seed-42 BiLSTM artifacts.

These tests load the committed model and scaler, evaluate them on the official
FD001 test engines, and assert that the resulting metrics match the seed-42
values in ``model_metrics.json``. They also verify that every C-MAPSS subset
file required for the later milestones is present and readable.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# The committed model, scaler and model_metrics.json were produced with
# CPU-only TensorFlow. Evaluate them on CPU here so the rounded seed-42 numbers
# are reproduced exactly; GPU availability is checked separately by
# scripts/m0_environment.py (results/env/gpu_check_wsl.json).
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import joblib  # noqa: E402
import pytest  # noqa: E402
import tensorflow as tf  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import train_model as tm  # noqa: E402


CMAPSS_FILES = [
    "train_FD001.txt",
    "train_FD002.txt",
    "train_FD003.txt",
    "train_FD004.txt",
    "test_FD001.txt",
    "test_FD002.txt",
    "test_FD003.txt",
    "test_FD004.txt",
    "RUL_FD001.txt",
    "RUL_FD002.txt",
    "RUL_FD003.txt",
    "RUL_FD004.txt",
]


def _load_json(name: str) -> dict:
    return json.loads((REPO_ROOT / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def seed42_metrics() -> dict:
    return _load_json("model_metrics.json")


@pytest.fixture(scope="module")
def committed_predictions(seed42_metrics: dict) -> dict:
    model = tf.keras.models.load_model(REPO_ROOT / "lstm_rul_model.keras", compile=False)
    scaler = joblib.load(REPO_ROOT / "scaler.gz")
    df_test, rul_truth = tm.load_test_frame()
    evaluation = tm.evaluate_test(model, scaler, df_test, rul_truth)
    return {"capped": evaluation["capped"], "uncapped": evaluation["uncapped"]}


def test_cmapss_files_present_and_non_empty():
    missing = [name for name in CMAPSS_FILES if not (REPO_ROOT / "CMaps" / name).is_file()]
    assert missing == [], f"Missing C-MAPSS files: {missing}"
    empty = [name for name in CMAPSS_FILES if (REPO_ROOT / "CMaps" / name).stat().st_size == 0]
    assert empty == [], f"Empty C-MAPSS files: {empty}"


def test_committed_model_reproduces_seed42_metrics(seed42_metrics, committed_predictions):
    assert seed42_metrics["primary_seed"] == 42
    assert seed42_metrics["architecture"] == "bilstm"
    assert seed42_metrics["rul_cap"] == 125
    assert seed42_metrics["sequence_length"] == 30
    assert seed42_metrics["refit_on_all_engines"] is True

    # Headline seed-42 values from the plan / model_metrics.json.
    assert seed42_metrics["metrics_capped"] == {
        "rmse": 13.06,
        "mae": 9.09,
        "r2_score": 0.8938,
        "nasa_score": 269.62,
    }
    assert seed42_metrics["metrics_uncapped"]["rmse"] == 14.42
    assert seed42_metrics["metrics_uncapped"] == {
        "rmse": 14.42,
        "mae": 10.16,
        "r2_score": 0.8796,
        "nasa_score": 304.97,
    }

    # Re-evaluating the committed artifacts must reproduce the seed-42 JSON.
    assert committed_predictions["capped"] == seed42_metrics["metrics_capped"]
    assert committed_predictions["uncapped"] == seed42_metrics["metrics_uncapped"]
