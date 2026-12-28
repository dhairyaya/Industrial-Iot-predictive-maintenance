"""M1 FD001 preprocessing parity check against legacy src/train_model.py.

The legacy module is loaded from git commit 3d91c34 (the pre-M1 baseline) and
its FD001 scaling/split/window code is compared with the new cmapss + protocol
implementation.  Writes results/v2/m1_preprocessing_parity.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cmapss  # noqa: E402
import protocol  # noqa: E402

LEGACY_REV = "3d91c34"
SEED = 42
SUBSET = "FD001"
RUL_CAP = 125
WINDOW = 30
TOLERANCE = 1e-6


def load_legacy_train_model():
    source = subprocess.check_output(
        ["git", "show", f"{LEGACY_REV}:src/train_model.py"],
        cwd=REPO_ROOT,
        text=True,
    )
    module = types.ModuleType("legacy_train_model_m1_parity")
    # Make the legacy BASE_DIR resolve to this repository.
    module.__file__ = str(REPO_ROOT / "src" / "train_model.py")
    exec(compile(source, f"<git {LEGACY_REV}:src/train_model.py>", "exec"), module.__dict__)
    return module


def legacy_preprocess(legacy):
    df_train = legacy.load_train_frame()
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_scaled = df_train.copy()
    df_scaled[legacy.ACTIVE_SENSORS] = scaler.fit_transform(
        df_train[legacy.ACTIVE_SENSORS]
    )

    engine_ids = df_train["engine_id"].unique()
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=legacy.VALIDATION_FRACTION,
        random_state=SEED,
    )
    train_idx, val_idx = next(splitter.split(engine_ids, groups=engine_ids))
    train_engines = set(engine_ids[train_idx])
    val_engines = set(engine_ids[val_idx])

    df_fit = df_scaled[df_scaled["engine_id"].isin(train_engines)]
    df_val = df_scaled[df_scaled["engine_id"].isin(val_engines)]
    X_train, y_train, _ = legacy.build_sequences(
        df_fit, legacy.ACTIVE_SENSORS, legacy.SEQUENCE_LENGTH
    )
    X_val, y_val, _ = legacy.build_sequences(
        df_val, legacy.ACTIVE_SENSORS, legacy.SEQUENCE_LENGTH
    )
    X_all, y_all, _ = legacy.build_sequences(
        df_scaled, legacy.ACTIVE_SENSORS, legacy.SEQUENCE_LENGTH
    )

    df_test, rul_truth = legacy.load_test_frame()
    scaled_test = df_test.copy()
    scaled_test[legacy.ACTIVE_SENSORS] = scaler.transform(
        df_test[legacy.ACTIVE_SENSORS]
    )
    test_windows = []
    for engine_id in sorted(df_test["engine_id"].unique()):
        engine_df = scaled_test[scaled_test["engine_id"] == engine_id]
        seq_len = legacy.SEQUENCE_LENGTH
        if len(engine_df) >= seq_len:
            seq = engine_df[legacy.ACTIVE_SENSORS].tail(seq_len).values
        else:
            pad = np.repeat(
                engine_df[legacy.ACTIVE_SENSORS].iloc[0:1].values,
                seq_len - len(engine_df),
                axis=0,
            )
            seq = np.vstack([pad, engine_df[legacy.ACTIVE_SENSORS].values])
        test_windows.append(seq)
    X_test = np.asarray(test_windows, dtype=np.float32)

    return {
        "train_raw": df_train,
        "active_channels": list(legacy.ACTIVE_SENSORS),
        "all_channels": [f"s{i}" for i in range(1, 22)],
        "scaler": scaler,
        "train_engines": train_engines,
        "val_engines": val_engines,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_all": X_all,
        "y_all": y_all,
        "X_test": X_test,
        "test_rul": np.asarray(rul_truth),
    }


def max_abs_diff(a, b) -> float | None:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape:
        return None
    if arr_a.size == 0:
        return 0.0
    return float(np.max(np.abs(arr_a - arr_b)))


def compare_array(name, old_arr, new_arr):
    diff = max_abs_diff(old_arr, new_arr)
    same_shape = tuple(old_arr.shape) == tuple(new_arr.shape)
    return {
        "old_shape": list(old_arr.shape),
        "new_shape": list(new_arr.shape),
        "shape_match": same_shape,
        "max_abs_diff": diff,
        "tolerance": TOLERANCE,
        "match": bool(same_shape and diff is not None and diff <= TOLERANCE),
    }


def main() -> None:
    legacy = load_legacy_train_model()
    old = legacy_preprocess(legacy)

    prepared = cmapss.prepare_subset(SUBSET, rul_cap=RUL_CAP, window_length=WINDOW)
    # Explicit legacy flag: M2 changed the default to fold-only scaling.
    split = protocol.build_protocol_arrays(
        prepared, SEED, fold_only_preprocessing=False
    )
    new_scaler = prepared.regime_scalers[0]
    new_train_raw = prepared.train_raw

    old_dropped = [
        column for column in old["all_channels"] if column not in old["active_channels"]
    ]
    new_dropped = list(prepared.dropped_channels)
    dropped_match = old_dropped == new_dropped
    active_match = old["active_channels"] == list(prepared.active_channels)

    old_train_engines = sorted(int(e) for e in old["train_engines"])
    old_val_engines = sorted(int(e) for e in old["val_engines"])
    new_train_engines = sorted(int(e) for e in split.train_engines)
    new_val_engines = sorted(int(e) for e in split.val_engines)

    old_active = old["active_channels"]
    new_active = list(prepared.active_channels)
    scaler_stats = {
        "data_min_max_abs_diff": max_abs_diff(old["scaler"].data_min_, new_scaler.data_min_),
        "data_max_max_abs_diff": max_abs_diff(old["scaler"].data_max_, new_scaler.data_max_),
        "scale_max_abs_diff": max_abs_diff(old["scaler"].scale_, new_scaler.scale_),
        "min_offset_max_abs_diff": max_abs_diff(old["scaler"].min_, new_scaler.min_),
        # "mean/std" of the raw training features the scalers were fitted on.
        "scaler_input_mean_max_abs_diff": max_abs_diff(
            old["train_raw"][old_active].mean().to_numpy(),
            new_train_raw[new_active].mean().to_numpy(),
        ),
        "scaler_input_std_max_abs_diff": max_abs_diff(
            old["train_raw"][old_active].std().to_numpy(),
            new_train_raw[new_active].std().to_numpy(),
        ),
    }
    scaler_match = all(value == 0.0 for value in scaler_stats.values())

    arrays = {
        "X_train": compare_array("X_train", old["X_train"], split.X_train),
        "y_train": compare_array("y_train", old["y_train"], split.y_train),
        "X_val": compare_array("X_val", old["X_val"], split.X_val),
        "y_val": compare_array("y_val", old["y_val"], split.y_val),
        "X_all": compare_array("X_all", old["X_all"], split.X_all),
        "y_all": compare_array("y_all", old["y_all"], split.y_all),
        "X_test": compare_array("X_test", old["X_test"], split.X_test),
    }
    test_rul_match = bool(
        np.array_equal(old["test_rul"], np.asarray(prepared.test_rul))
    )

    all_pass = bool(
        dropped_match
        and active_match
        and scaler_match
        and old_train_engines == new_train_engines
        and old_val_engines == new_val_engines
        and all(item["match"] for item in arrays.values())
        and test_rul_match
    )
    report = {
        "milestone": "M1",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "legacy_source": f"git {LEGACY_REV}:src/train_model.py",
        "subset": SUBSET,
        "seed": SEED,
        "rul_cap": RUL_CAP,
        "window_length": WINDOW,
        "tolerance": TOLERANCE,
        "dropped_channels": {
            "old": old_dropped,
            "new": new_dropped,
            "match": dropped_match,
        },
        "active_channels": {
            "old": old_active,
            "new": new_active,
            "match": active_match,
        },
        "scaler": {
            **scaler_stats,
            "match": scaler_match,
            "note": "Mean/std are over raw training features used to fit MinMaxScaler; center/scale attributes compare data_min_, data_max_, scale_, min_.",
        },
        "split_engines": {
            "train_engines_old": old_train_engines,
            "train_engines_new": new_train_engines,
            "train_match": old_train_engines == new_train_engines,
            "val_engines_old": old_val_engines,
            "val_engines_new": new_val_engines,
            "val_match": old_val_engines == new_val_engines,
        },
        "arrays": arrays,
        "test_rul_match": test_rul_match,
        "all_pass": all_pass,
    }

    out = REPO_ROOT / "results" / "v2" / "m1_preprocessing_parity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== M1 FD001 preprocessing parity ===")
    print("dropped channels match:", dropped_match, new_dropped)
    print("active channels match:", active_match)
    print("scaler stats max abs diffs:", scaler_stats)
    print(
        "split match:",
        old_train_engines == new_train_engines,
        old_val_engines == new_val_engines,
        f"(train={len(new_train_engines)}, val={len(new_val_engines)})",
    )
    for name, item in arrays.items():
        print(
            f"{name}: shape={item['new_shape']} "
            f"max_abs_diff={item['max_abs_diff']} match={item['match']}"
        )
    print("test_rul_match:", test_rul_match)
    print("ALL_PASS:", all_pass)
    print(f"Wrote {out.relative_to(REPO_ROOT).as_posix()}")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
