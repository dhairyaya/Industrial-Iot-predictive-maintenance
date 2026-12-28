"""Diagnostic: per-regime MinMaxScaler data_range_ for FD002 and FD004.

This does not change preprocessing; it only reports whether any sensor is
within-regime nearly constant with tiny non-zero noise, which MinMaxScaler
would stretch to the full [0, 1] range.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cmapss  # noqa: E402

THRESHOLD = 1e-6


def main() -> None:
    report = {
        "milestone": "M2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Per-regime MinMaxScaler data_range_ diagnostic on full training "
            "rows for FD002 and FD004. No preprocessing changes are made."
        ),
        "near_constant_threshold": THRESHOLD,
        "subsets": {},
    }
    for subset in ("FD002", "FD004"):
        prepared = cmapss.prepare_subset(subset, rul_cap=125, window_length=30)
        active = prepared.active_channels
        subset_info = {
            "regime_count": prepared.regime_count,
            "n_active_channels": len(active),
            "regimes": [],
        }
        print(f"=== {subset}: per-regime data_range_ ({len(active)} sensors) ===")
        for regime, scaler in enumerate(prepared.regime_scalers):
            data_range = np.asarray(scaler.data_range_, dtype=float)
            zero_mask = data_range == 0.0
            near_mask = (data_range > 0.0) & (data_range < THRESHOLD)
            positive = data_range[data_range > 0.0]
            zero_sensors = [
                active[i] for i in np.where(zero_mask)[0].tolist()
            ]
            near_sensors = [
                active[i] for i in np.where(near_mask)[0].tolist()
            ]
            regime_entry = {
                "regime": regime,
                "n_train_rows": int(prepared.regime_row_counts_train[regime]),
                "zero_range_count": len(zero_sensors),
                "zero_range_sensors": zero_sensors,
                "near_constant_count": len(near_sensors),
                "near_constant_sensors": near_sensors,
                "near_constant_ranges": {
                    active[i]: float(data_range[i])
                    for i in np.where(near_mask)[0].tolist()
                },
                "min_positive_range": (
                    float(positive.min()) if positive.size else None
                ),
                "max_range": float(data_range.max()),
                "data_range": {
                    column: float(value) for column, value in zip(active, data_range)
                },
            }
            subset_info["regimes"].append(regime_entry)
            print(
                f"regime {regime} (rows={regime_entry['n_train_rows']}): "
                f"zero={zero_sensors or 'none'}; "
                f"near_constant={near_sensors or 'none'}; "
                f"min_positive={regime_entry['min_positive_range']}"
            )
            if near_sensors:
                print(
                    "  near-constant ranges:",
                    {
                        s: f"{v:.3e}"
                        for s, v in regime_entry["near_constant_ranges"].items()
                    },
                )
        report["subsets"][subset] = subset_info

    out = REPO_ROOT / "results" / "v2" / "regime_data_range_diagnostic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
