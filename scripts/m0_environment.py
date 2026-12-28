"""M0 environment checks: C-MAPSS file completeness and TensorFlow GPU status.

Run this from the WSL2 Python 3.13 environment with the NVIDIA wheel libraries
on LD_LIBRARY_PATH (``bash scripts/run_m0.sh env`` does both). The script writes
machine-readable JSON under ``results/env/``; stdout is the human-readable GPU
check saved by the wrapper.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_DIR = REPO_ROOT / "results" / "env"

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
TRAIN_TEST_COLUMNS = 26
RUL_COLUMNS = 1


def _scan_cmapss_file(path: Path) -> dict:
    non_empty = 0
    columns = set()
    units = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if not parts:
                continue
            non_empty += 1
            columns.add(len(parts))
            units.add(parts[0])
    return {
        "present": True,
        "path": path.relative_to(REPO_ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "rows": non_empty,
        "columns": sorted(columns),
        "engines": len(units) if columns != {RUL_COLUMNS} else None,
    }


def check_dataset() -> dict:
    files: dict[str, dict] = {}
    missing: list[str] = []
    for subset in SUBSETS:
        for prefix, expected_columns in (
            ("train", TRAIN_TEST_COLUMNS),
            ("test", TRAIN_TEST_COLUMNS),
            ("RUL", RUL_COLUMNS),
        ):
            name = f"{prefix}_{subset}.txt"
            path = REPO_ROOT / "CMaps" / name
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(name)
                files[name] = {
                    "present": False,
                    "path": path.relative_to(REPO_ROOT).as_posix(),
                }
                continue
            info = _scan_cmapss_file(path)
            info["expected_columns"] = expected_columns
            info["columns_ok"] = info["columns"] == [expected_columns]
            files[name] = info

    subset_checks = {}
    for subset in SUBSETS:
        train = files.get(f"train_{subset}.txt", {})
        test = files.get(f"test_{subset}.txt", {})
        rul = files.get(f"RUL_{subset}.txt", {})
        rul_rows_ok = bool(
            test.get("present")
            and rul.get("present")
            and test.get("engines") == rul.get("rows")
            and rul.get("columns_ok")
        )
        subset_checks[subset] = {
            "train_engines": train.get("engines"),
            "test_engines": test.get("engines"),
            "rul_rows": rul.get("rows"),
            "test_engines_match_rul_rows": rul_rows_ok,
        }

    return {
        "milestone": "M0",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_files": [
            f"{prefix}_{subset}.txt"
            for subset in SUBSETS
            for prefix in ("train", "test", "RUL")
        ],
        "files": files,
        "subsets": subset_checks,
        "missing_files": missing,
        "all_present": len(missing) == 0,
        "all_columns_ok": all(item.get("columns_ok", False) for item in files.values()),
        "all_test_engines_match_rul_rows": all(
            check["test_engines_match_rul_rows"] for check in subset_checks.values()
        ),
    }


def check_gpu() -> dict:
    gpus = tf.config.list_physical_devices("GPU")
    details = []
    for gpu in gpus:
        try:
            details.append(tf.config.experimental.get_device_details(gpu))
        except Exception as exc:  # pragma: no cover - diagnostic only
            details.append({"error": repr(exc)})

    gpu_matmul_ok = False
    if gpus:
        with tf.device("/GPU:0"):
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
            result = tf.matmul(a, a).numpy()
        gpu_matmul_ok = bool(np.allclose(result, [[7.0, 10.0], [15.0, 22.0]]))

    try:
        build_info = {str(k): str(v) for k, v in tf.sysconfig.get_build_info().items()}
    except Exception as exc:  # pragma: no cover - diagnostic only
        build_info = {"error": repr(exc)}

    return {
        "milestone": "M0",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "tensorflow_version": tf.__version__,
        "built_with_cuda": bool(tf.test.is_built_with_cuda()),
        "gpu_devices": [device.name for device in gpus],
        "gpu_details": details,
        "gpu_available": len(gpus) > 0,
        "gpu_matmul_ok": gpu_matmul_ok,
        "tensorflow_build_info": build_info,
    }


def main() -> None:
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    dataset = check_dataset()
    (ENV_DIR / "dataset_files.json").write_text(
        json.dumps(dataset, indent=2) + "\n", encoding="utf-8"
    )

    gpu = check_gpu()
    (ENV_DIR / "gpu_check_wsl.json").write_text(
        json.dumps(gpu, indent=2) + "\n", encoding="utf-8"
    )

    print("=== M0 GPU check (WSL2, TensorFlow) ===")
    print(f"python: {gpu['python_version']}")
    print(f"tensorflow: {gpu['tensorflow_version']}")
    print(f"built_with_cuda: {gpu['built_with_cuda']}")
    print(f"list_physical_devices('GPU'): {gpu['gpu_devices']}")
    print(f"gpu_details: {gpu['gpu_details']}")
    print(f"gpu_matmul_ok: {gpu['gpu_matmul_ok']}")
    print("=== M0 C-MAPSS files ===")
    print(f"all_present: {dataset['all_present']}")
    print(f"missing_files: {dataset['missing_files']}")
    print(f"all_columns_ok: {dataset['all_columns_ok']}")
    print(f"all_test_engines_match_rul_rows: {dataset['all_test_engines_match_rul_rows']}")


if __name__ == "__main__":
    main()
