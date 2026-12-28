"""Unit tests for src/evaluate.py, including a hand-computed NASA score case."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import evaluate  # noqa: E402


def test_nasa_score_hand_computed_early_and_late_error():
    # d = pred - true.  Early: 95 - 100 = -5; late: 105 - 100 = +5.
    # Early penalty = exp(5/13) - 1; late penalty = exp(5/10) - 1.
    expected_early = math.exp(5.0 / 13.0) - 1.0
    expected_late = math.exp(5.0 / 10.0) - 1.0
    score = evaluate.nasa_score([100.0, 100.0], [95.0, 105.0])
    assert score == pytest.approx(expected_early + expected_late, rel=1e-12, abs=1e-12)
    assert expected_late > expected_early


def test_nasa_score_single_branch_values_and_zero_error():
    # Hand-computed: d = -13 -> exp(13/13) - 1 = e - 1.
    assert evaluate.nasa_score([100.0], [87.0]) == pytest.approx(math.e - 1.0)
    # Hand-computed: d = +10 -> exp(10/10) - 1 = e - 1.
    assert evaluate.nasa_score([100.0], [110.0]) == pytest.approx(math.e - 1.0)
    assert evaluate.nasa_score([100.0], [100.0]) == 0.0


def test_evaluate_predictions_capped_and_uncapped_metrics_and_records(tmp_path):
    result = evaluate.evaluate_predictions([130.0, 50.0], [125.0, 55.0], rul_cap=125)
    assert result["capped"] == {
        "rmse": 3.54,
        "mae": 2.5,
        # y_true=[125, 50] has SS_tot=2812.5; SS_res=25 -> R^2=0.9911.
        "r2_score": 0.9911,
        "nasa_score": result["capped"]["nasa_score"],
    }
    assert result["uncapped"]["rmse"] == 5.0
    assert result["uncapped"]["mae"] == 5.0
    assert result["late"] == 1
    assert result["early"] == 0
    assert result["mean_bias"] == 2.5

    first, second = result["per_engine"]
    assert first["engine_id"] == 1
    assert first["actual_rul"] == 130
    assert first["actual_rul_capped"] == 125
    assert first["predicted_rul"] == 125.0
    assert first["error"] == 0.0
    assert second["engine_id"] == 2
    assert second["actual_rul"] == 50
    assert second["actual_rul_capped"] == 50
    assert second["predicted_rul"] == 55.0
    assert second["error"] == 5.0
    assert second["early_late"] == "late"

    out = tmp_path / "predictions.json"
    written = evaluate.write_per_engine_predictions(out, result["per_engine"])
    assert written == out
    assert json.loads(out.read_text(encoding="utf-8")) == result["per_engine"]
