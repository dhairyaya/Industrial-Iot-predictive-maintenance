"""Metric computation and per-engine prediction export for C-MAPSS RUL models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def nasa_score(y_true, y_pred) -> float:
    """NASA asymmetric score (Saxena et al. 2008).

    ``d = predicted - actual``.  Early (safe) predictions have ``d < 0`` and
    are penalised with ``exp(-d / 13) - 1``; late (dangerous) predictions have
    ``d >= 0`` and are penalised with ``exp(d / 10) - 1``.
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(
        np.sum(
            np.where(
                d < 0,
                np.exp(-d / 13.0) - 1.0,
                np.exp(d / 10.0) - 1.0,
            )
        )
    )


def regression_metrics(y_true, y_pred) -> dict:
    """Return RMSE, MAE, R-squared and NASA score with the project's rounding."""
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "r2_score": round(float(r2_score(y_true, y_pred)), 4),
        "nasa_score": round(nasa_score(y_true, y_pred), 2),
    }


def per_engine_predictions(
    rul_truth_uncapped,
    y_pred,
    rul_cap: int | None = 125,
) -> list[dict]:
    """Build the per-engine prediction records (truth, capped truth, error)."""
    truth_uncapped = np.asarray(rul_truth_uncapped, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    truth_capped = (
        np.clip(truth_uncapped, 0, rul_cap) if rul_cap is not None else truth_uncapped
    )
    diff = pred - truth_capped
    records = []
    for i in range(len(pred)):
        records.append(
            {
                "engine_id": int(i + 1),
                "actual_rul": int(truth_uncapped[i]),
                "actual_rul_capped": int(truth_capped[i]),
                "predicted_rul": round(float(pred[i]), 1),
                "error": round(float(diff[i]), 1),
                "early_late": "late"
                if diff[i] > 0
                else ("early" if diff[i] < 0 else "exact"),
            }
        )
    return records


def evaluate_predictions(
    rul_truth_uncapped,
    y_pred,
    rul_cap: int | None = 125,
) -> dict:
    """Evaluate predictions against both capped and uncapped truth."""
    truth_uncapped = np.asarray(rul_truth_uncapped, dtype=float)
    truth_capped = (
        np.clip(truth_uncapped, 0, rul_cap) if rul_cap is not None else truth_uncapped
    )
    pred = np.asarray(y_pred, dtype=float)
    diff = pred - truth_capped
    return {
        "capped": regression_metrics(truth_capped, pred),
        "uncapped": regression_metrics(truth_uncapped, pred),
        "per_engine": per_engine_predictions(truth_uncapped, pred, rul_cap=rul_cap),
        "predictions": pred,
        "late": int(np.sum(diff > 0)),
        "early": int(np.sum(diff < 0)),
        "mean_bias": round(float(np.mean(diff)), 2),
    }


def write_per_engine_predictions(path: str | Path, per_engine: list[dict]) -> Path:
    """Write per-engine predictions as JSON and return the written path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(per_engine, indent=2) + "\n", encoding="utf-8")
    return destination
