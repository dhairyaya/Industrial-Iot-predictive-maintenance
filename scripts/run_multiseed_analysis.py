#!/usr/bin/env python3
"""5-seed baselines + ablations for the NASA C-MAPSS FD001 RUL pipeline.

Reuses the training/evaluation helpers in ``src/train_model.py`` so the
protocol matches the one-seed ``model_analysis.json`` exactly:

* Baselines (``bilstm``, plain ``lstm``, ``cnn``, ``random_forest``) follow
  ``train_model.evaluate_baselines``: scaler fitted on the full training frame,
  one engine-grouped 15 % validation split selected by
  ``GroupShuffleSplit(random_state=seed)``, 40-epoch budget with early stopping,
  evaluated on the 100 NASA test engines without an all-engine refit.  The
  ``bilstm`` arm is added with the same protocol and helpers.
* Ablations (window length 20/30/50, RUL cap none/100/125/150) follow
  ``train_model.evaluate_ablations``: each arm calls
  ``train_and_evaluate(seed, epochs=..., sequence_length=... / rul_cap=...)``,
  which early-stops on the grouped split and then refits on all 100 training
  engines for the selected best-epoch count.

Every arm is run for each requested seed.  Per-seed capped/uncapped RMSE, MAE,
R2 and corrected NASA score, wall-clock seconds per run, mean +/- std,
hardware/device information and paired differences against BiLSTM are written
to ``model_analysis_5seed.json``.  The output is checkpointed after every seed
and can be resumed with ``--resume``.

Usage
-----
    python scripts/run_multiseed_analysis.py                 # seeds 42-46
    python scripts/run_multiseed_analysis.py --seeds 42 --output probe.json
    python scripts/run_multiseed_analysis.py --resume
"""

import argparse
import ctypes
import importlib.metadata
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402

import train_model as tm  # noqa: E402

METRIC_KEYS = ("rmse", "mae", "r2_score", "nasa_score")
TRUTH_KEYS = ("metrics_capped", "metrics_uncapped")
BASELINE_ARCHS = ("bilstm", "lstm", "cnn", "random_forest")
WINDOW_ARMS = (20, 30, 50)
CAP_ARMS = (None, 100, 125, 150)


# ── Hardware / environment ───────────────────────────────────────────────────
def _cpu_name():
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _ram_gb():
    """Return (total_gb, available_gb) or (None, None) if unavailable."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return round(vm.total / 1024**3, 2), round(vm.available / 1024**3, 2)
    except Exception:
        pass
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return (
                round(status.ullTotalPhys / 1024**3, 2),
                round(status.ullAvailPhys / 1024**3, 2),
            )
    try:
        mem_kb = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                mem_kb[key] = int(rest.strip().split()[0])
        return (
            round(mem_kb["MemTotal"] / 1024**2, 2),
            round(mem_kb.get("MemAvailable", 0) / 1024**2, 2),
        )
    except Exception:
        return None, None


def hardware_info():
    total_ram, avail_ram = _ram_gb()
    try:
        keras_version = importlib.metadata.version("keras")
    except Exception:
        keras_version = None
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "cpu_model": _cpu_name(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": total_ram,
        "ram_available_gb_at_start": avail_ram,
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "keras_version": keras_version,
        "tensorflow_devices": {
            "cpu": [d.name for d in tf.config.list_physical_devices("CPU")],
            "gpu": [d.name for d in tf.config.list_physical_devices("GPU")],
        },
        "tf_built_with_cuda": bool(tf.test.is_built_with_cuda()),
    }


# ── Statistics ───────────────────────────────────────────────────────────────
def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(float(arr.mean()), 4), "std": round(std, 4)}


def summarize_runs(per_seed):
    summary = {
        truth: {metric: _mean_std([r[truth][metric] for r in per_seed]) for metric in METRIC_KEYS}
        for truth in TRUTH_KEYS
    }
    summary["wall_clock_seconds"] = _mean_std([r["wall_clock_seconds"] for r in per_seed])
    summary["wall_clock_seconds_total"] = round(float(sum(r["wall_clock_seconds"] for r in per_seed)), 2)
    return summary


def paired_differences(arms, reference_runs, reference_label):
    """Per-seed paired differences (arm - reference) and their mean +/- std."""
    ref_by_seed = {int(r["seed"]): r for r in reference_runs}
    out = {"reference": reference_label, "direction": "arm minus reference", "comparisons": {}}
    for name, runs in arms.items():
        pairs = [(r, ref_by_seed[int(r["seed"])]) for r in runs if int(r["seed"]) in ref_by_seed]
        if not pairs:
            continue
        per_seed = []
        for arm_run, ref_run in pairs:
            per_seed.append(
                {
                    "seed": int(arm_run["seed"]),
                    "metrics_capped": {
                        m: round(float(arm_run["metrics_capped"][m]) - float(ref_run["metrics_capped"][m]), 4)
                        for m in METRIC_KEYS
                    },
                    "metrics_uncapped": {
                        m: round(float(arm_run["metrics_uncapped"][m]) - float(ref_run["metrics_uncapped"][m]), 4)
                        for m in METRIC_KEYS
                    },
                    "wall_clock_seconds": round(
                        float(arm_run["wall_clock_seconds"]) - float(ref_run["wall_clock_seconds"]), 2
                    ),
                }
            )
        per_seed.sort(key=lambda r: r["seed"])
        stats = {
            truth: {m: _mean_std([r[truth][m] for r in per_seed]) for m in METRIC_KEYS}
            for truth in TRUTH_KEYS
        }
        stats["wall_clock_seconds"] = _mean_std([r["wall_clock_seconds"] for r in per_seed])
        out["comparisons"][name] = {"per_seed": per_seed, "summary": stats}
    return out


# ── Baseline protocol (mirrors train_model.evaluate_baselines) ───────────────
def _summary_features(windows):
    return np.concatenate(
        [
            windows.mean(axis=1),
            windows.std(axis=1),
            windows.min(axis=1),
            windows.max(axis=1),
            windows[:, -1, :],
        ],
        axis=1,
    )


def evaluate_baselines_for_seed(seed, epochs):
    results = {}
    df_train = tm.load_train_frame()
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_train[tm.ACTIVE_SENSORS] = scaler.fit_transform(df_train[tm.ACTIVE_SENSORS])
    X, y, groups = tm.build_sequences(df_train, tm.ACTIVE_SENSORS, tm.SEQUENCE_LENGTH)
    engine_ids = df_train["engine_id"].unique()
    splitter = GroupShuffleSplit(n_splits=1, test_size=tm.VALIDATION_FRACTION, random_state=seed)
    train_idx, val_idx = next(splitter.split(engine_ids, groups=engine_ids))
    train_engines, val_engines = set(engine_ids[train_idx]), set(engine_ids[val_idx])
    train_mask = np.isin(groups, list(train_engines))
    val_mask = np.isin(groups, list(val_engines))

    df_test, rul_truth = tm.load_test_frame()
    for arch in ("bilstm", "lstm", "cnn"):
        started = time.perf_counter()
        model, _, best_epochs = tm.train_one(
            arch, X[train_mask], y[train_mask], X[val_mask], y[val_mask], seed, epochs=epochs
        )
        evaluation = tm.evaluate_test(model, scaler, df_test, rul_truth)
        wall = time.perf_counter() - started
        results[arch] = {
            "seed": int(seed),
            "metrics_capped": evaluation["capped"],
            "metrics_uncapped": evaluation["uncapped"],
            "wall_clock_seconds": round(wall, 2),
            "best_epochs": int(best_epochs),
            "validation_engines": sorted(int(e) for e in val_engines),
            "train_engines": sorted(int(e) for e in train_engines),
            "refit_on_all_engines": False,
        }

    # Classical baseline: Random Forest on per-sensor summary features.
    started = time.perf_counter()
    rf = RandomForestRegressor(n_estimators=200, max_depth=None, n_jobs=-1, random_state=seed)
    rf.fit(_summary_features(X[train_mask]), y[train_mask])
    test_scaled = df_test.copy()
    test_scaled[tm.ACTIVE_SENSORS] = scaler.transform(df_test[tm.ACTIVE_SENSORS])
    test_windows = []
    for _engine_id in sorted(df_test["engine_id"].unique()):
        engine_df = test_scaled[test_scaled["engine_id"] == _engine_id]
        if len(engine_df) >= tm.SEQUENCE_LENGTH:
            test_windows.append(engine_df[tm.ACTIVE_SENSORS].tail(tm.SEQUENCE_LENGTH).values)
        else:
            pad = np.repeat(
                engine_df[tm.ACTIVE_SENSORS].iloc[0:1].values,
                tm.SEQUENCE_LENGTH - len(engine_df),
                axis=0,
            )
            test_windows.append(np.vstack([pad, engine_df[tm.ACTIVE_SENSORS].values]))
    rf_pred = np.clip(rf.predict(_summary_features(np.asarray(test_windows))), 0, None)
    wall = time.perf_counter() - started
    results["random_forest"] = {
        "seed": int(seed),
        "metrics_capped": tm.regression_metrics(np.clip(rul_truth, 0, tm.RUL_CAP), rf_pred),
        "metrics_uncapped": tm.regression_metrics(rul_truth, rf_pred),
        "wall_clock_seconds": round(wall, 2),
        "validation_engines": sorted(int(e) for e in val_engines),
        "train_engines": sorted(int(e) for e in train_engines),
        "refit_on_all_engines": False,
    }
    return results


# ── Ablation protocol (mirrors train_model.evaluate_ablations) ───────────────
def _ablation_record(seed, produced, wall):
    return {
        "seed": int(seed),
        "metrics_capped": produced["metrics_capped"],
        "metrics_uncapped": produced["metrics_uncapped"],
        "wall_clock_seconds": round(wall, 2),
        "best_epochs": produced.get("best_epochs"),
        "sequence_length": produced.get("sequence_length"),
        "rul_cap": produced.get("rul_cap"),
        "refit_on_all_engines": produced.get("refit_on_all_engines"),
        "train_window_rmse": produced.get("train_window_rmse"),
        "validation_window_rmse": produced.get("validation_window_rmse"),
    }


def evaluate_ablations_for_seed(seed, epochs):
    results = {"window_length": {}, "rul_cap": {}}
    for window in WINDOW_ARMS:
        started = time.perf_counter()
        _, _, produced, _ = tm.train_and_evaluate(seed, epochs=epochs, sequence_length=window)
        wall = time.perf_counter() - started
        results["window_length"][str(window)] = _ablation_record(seed, produced, wall)
    for cap in CAP_ARMS:
        started = time.perf_counter()
        _, _, produced, _ = tm.train_and_evaluate(seed, epochs=epochs, rul_cap=cap)
        wall = time.perf_counter() - started
        key = "none" if cap is None else str(cap)
        results["rul_cap"][key] = _ablation_record(seed, produced, wall)
    return results


# ── Payload / persistence ────────────────────────────────────────────────────
def build_payload(seeds_requested, completed_seeds, baseline_runs, ablation_runs, hardware, epochs, started_at):
    baselines_block = {}
    for arch in BASELINE_ARCHS:
        runs = sorted(baseline_runs[arch], key=lambda r: r["seed"])
        baselines_block[arch] = {
            "per_seed": runs,
            "summary": summarize_runs(runs) if runs else {},
        }
    ablations_block = {"window_length": {}, "rul_cap": {}}
    for group, keys in (("window_length", [str(w) for w in WINDOW_ARMS]), ("rul_cap", ["100", "125", "150", "none"])):
        for key in keys:
            runs = sorted(ablation_runs[group][key], key=lambda r: r["seed"])
            ablations_block[group][key] = {
                "per_seed": runs,
                "summary": summarize_runs(runs) if runs else {},
            }

    base_arms = {arch: baseline_runs[arch] for arch in BASELINE_ARCHS if arch != "bilstm"}
    ablation_ref_runs = ablation_runs["window_length"]["30"]
    ablation_arms = {}
    for key, runs in ablation_runs["window_length"].items():
        if key != "30":
            ablation_arms[f"window_length:{key}"] = runs
    for key, runs in ablation_runs["rul_cap"].items():
        ablation_arms[f"rul_cap:{key}"] = runs

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/run_multiseed_analysis.py",
        "dataset": "NASA C-MAPSS FD001",
        "status": {
            "complete": sorted(completed_seeds) == sorted(seeds_requested),
            "completed_seeds": sorted(int(s) for s in completed_seeds),
            "requested_seeds": sorted(int(s) for s in seeds_requested),
            "elapsed_seconds": round(time.perf_counter() - started_at, 2),
        },
        "protocol": {
            "seeds": sorted(int(s) for s in seeds_requested),
            "epochs": int(epochs),
            "batch_size": int(tm.BATCH_SIZE),
            "validation_fraction": float(tm.VALIDATION_FRACTION),
            "default_sequence_length": int(tm.SEQUENCE_LENGTH),
            "default_rul_cap": int(tm.RUL_CAP),
            "split": "GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed) on engine_id",
            "baselines": (
                "train_model.evaluate_baselines protocol: MinMaxScaler fit on full training frame; one "
                "engine-grouped split; train_one(architecture, ..., seed, epochs) with EarlyStopping(patience=6); "
                "evaluate_test on 100 NASA test engines; no all-engine refit. 'bilstm' added with same protocol."
            ),
            "ablations": (
                "train_model.evaluate_ablations protocol: train_and_evaluate(seed, epochs=..., sequence_length=...) "
                "for windows 20/30/50, and train_and_evaluate(seed, epochs=..., rul_cap=...) for caps 100/125/150/none "
                "(None = no cap). Each arm early-stops on the grouped split, refits on all 100 training engines for "
                "best_epochs, then evaluates on the 100 NASA test engines."
            ),
            "metric_definitions": (
                "RMSE/MAE/R2 plus corrected Saxena et al. (2008) NASA score computed by train_model.regression_metrics; "
                "capped truth clips labels at 125, uncapped truth uses original RUL labels. std uses ddof=1."
            ),
            "paired_differences": (
                "arm minus reference per seed; baseline arms are paired against baseline bilstm (same held-out protocol); "
                "ablation arms are paired against window_length:30 (the default refit BiLSTM config)."
            ),
        },
        "hardware": hardware,
        "baselines": baselines_block,
        "ablations": ablations_block,
        "paired_differences_vs_bilstm": {
            "baselines": paired_differences(base_arms, baseline_runs["bilstm"], "bilstm (held-out split, no refit)"),
            "ablations": paired_differences(
                ablation_arms,
                ablation_ref_runs,
                "window_length:30 (default 30-cycle window, RUL cap 125, refit on all training engines)",
            ),
        },
    }
    return payload


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def restore_from_existing(path, seeds):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    baseline_runs = {arch: [] for arch in BASELINE_ARCHS}
    for arch in BASELINE_ARCHS:
        runs = data.get("baselines", {}).get(arch, {}).get("per_seed", [])
        baseline_runs[arch] = [r for r in runs if int(r["seed"]) in seeds]
    ablation_runs = {
        "window_length": {str(w): [] for w in WINDOW_ARMS},
        "rul_cap": {k: [] for k in ("100", "125", "150", "none")},
    }
    for group in ("window_length", "rul_cap"):
        for key, block in data.get("ablations", {}).get(group, {}).items():
            if key in ablation_runs[group]:
                ablation_runs[group][key] = [r for r in block.get("per_seed", []) if int(r["seed"]) in seeds]
    # A seed counts as complete only if every baseline and ablation arm has it.
    per_arm_seed_sets = [{int(r["seed"]) for r in baseline_runs[a]} for a in BASELINE_ARCHS]
    for group in ("window_length", "rul_cap"):
        for key in ablation_runs[group]:
            per_arm_seed_sets.append({int(r["seed"]) for r in ablation_runs[group][key]})
    complete = set.intersection(*per_arm_seed_sets) if per_arm_seed_sets else set()
    return baseline_runs, ablation_runs, complete


def main():
    parser = argparse.ArgumentParser(description="Run 5-seed baselines and ablations for the RUL model.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=tm.EPOCHS)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "model_analysis_5seed.json")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing partial output file.")
    args = parser.parse_args()

    started_at = time.perf_counter()
    seeds = sorted(dict.fromkeys(int(s) for s in args.seeds))
    hardware = hardware_info()

    baseline_runs = {arch: [] for arch in BASELINE_ARCHS}
    ablation_runs = {
        "window_length": {str(w): [] for w in WINDOW_ARMS},
        "rul_cap": {k: [] for k in ("100", "125", "150", "none")},
    }
    completed = set()
    if args.resume:
        restored = restore_from_existing(args.output, set(seeds))
        if restored is not None:
            baseline_runs, ablation_runs, completed = restored
            print(f"Resuming from {args.output}; seeds already complete: {sorted(completed)}", flush=True)

    for seed in seeds:
        if seed in completed:
            continue
        seed_started = time.perf_counter()
        print(f"\n=== Seed {seed} ===", flush=True)

        seed_baselines = evaluate_baselines_for_seed(seed, args.epochs)
        for arch in BASELINE_ARCHS:
            rec = seed_baselines[arch]
            baseline_runs[arch].append(rec)
            print(
                f"  baseline {arch:12s} wall={rec['wall_clock_seconds']:7.2f}s "
                f"capped RMSE={rec['metrics_capped']['rmse']:6.2f} "
                f"uncapped RMSE={rec['metrics_uncapped']['rmse']:6.2f}",
                flush=True,
            )

        seed_ablations = evaluate_ablations_for_seed(seed, args.epochs)
        for window, rec in seed_ablations["window_length"].items():
            ablation_runs["window_length"][window].append(rec)
            print(
                f"  ablation window={window:>2s}       wall={rec['wall_clock_seconds']:7.2f}s "
                f"capped RMSE={rec['metrics_capped']['rmse']:6.2f} "
                f"uncapped RMSE={rec['metrics_uncapped']['rmse']:6.2f} best_epochs={rec['best_epochs']}",
                flush=True,
            )
        for cap, rec in seed_ablations["rul_cap"].items():
            ablation_runs["rul_cap"][cap].append(rec)
            print(
                f"  ablation cap={cap:>4s}       wall={rec['wall_clock_seconds']:7.2f}s "
                f"capped RMSE={rec['metrics_capped']['rmse']:6.2f} "
                f"uncapped RMSE={rec['metrics_uncapped']['rmse']:6.2f} best_epochs={rec['best_epochs']}",
                flush=True,
            )

        completed.add(seed)
        payload = build_payload(seeds, completed, baseline_runs, ablation_runs, hardware, args.epochs, started_at)
        write_json(args.output, payload)

        elapsed = time.perf_counter() - started_at
        seed_time = time.perf_counter() - seed_started
        done = len(completed)
        print(
            f"Seed {seed} done in {seed_time:.1f}s | elapsed {elapsed:.1f}s | "
            f"{done}/{len(seeds)} seeds; checkpoint -> {args.output}",
            flush=True,
        )
        if done < len(seeds):
            remaining = (len(seeds) - done) * (elapsed / done)
            print(f"Estimated remaining: {remaining/60:.1f} min (rough linear projection)", flush=True)

    print(f"\nAll requested seeds complete. Output: {args.output}", flush=True)


if __name__ == "__main__":
    main()
