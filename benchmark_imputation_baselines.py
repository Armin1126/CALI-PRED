#!/usr/bin/env python3
"""Compare established imputers on identical synthetic masks.

This is an imputation-only benchmark: it scores reconstruction of artificially
masked input values. It does not train the CALI-PRED forecaster and must not be
reported as a downstream forecasting comparison.

PyPOTS 2.0.0 is pinned because that release provides SAITS, BRITS, and USGAN
under one consistent imputation API. The script saves per-model checkpoints,
predictions, metrics, and run configuration so completed models survive a
Colab runtime disconnect when --output-dir is on mounted Drive.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger("ImputationBaselineBenchmark")
METROPT_CHANNELS = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature",
    "Motor_current", "COMP", "DV_eletric", "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level", "Caudal_impulses",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_and_scale(path: Path, seed: int) -> tuple[np.ndarray, ...]:
    frame = pd.read_csv(path)
    absent = [c for c in METROPT_CHANNELS if c not in frame.columns]
    if absent:
        raise ValueError(f"MetroPT CSV is missing required channels: {absent}")
    raw = frame[METROPT_CHANNELS].apply(pd.to_numeric, errors="coerce")
    raw = raw.loc[raw.notna().all(axis=1)].to_numpy(dtype=np.float64)
    if len(raw) < 300:
        raise ValueError(f"Only {len(raw)} complete rows found; check the MetroPT CSV.")

    train_end = int(len(raw) * 0.70)
    val_end = int(len(raw) * 0.85)
    scaler = StandardScaler().fit(raw[:train_end])
    scaled = scaler.transform(raw).astype(np.float32)
    # Match the pipeline's chronological 70/15/15 complete-case split.
    return scaled[:train_end], scaled[train_end:val_end], scaled[val_end:]


def make_windows(series: np.ndarray, window: int, stride: int) -> np.ndarray:
    starts = range(0, len(series) - window, stride)
    windows = [series[s:s + window] for s in starts]
    if not windows:
        raise ValueError(f"Split of {len(series)} rows cannot form {window}-step windows.")
    return np.stack(windows).astype(np.float32)


def apply_shared_block_masks(
    clean: np.ndarray,
    seed: int,
    clean_fraction: float,
    max_severity: float,
    block_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply reproducible MAR-like five-step masks, shared by all methods."""
    rng = np.random.default_rng(seed)
    mask = np.ones(clean.shape, dtype=np.uint8)
    n, steps, channels = clean.shape
    for i in range(n):
        if rng.random() < clean_fraction:
            continue
        rate = rng.uniform(1e-9, max_severity)
        target_missing = int(round(rate * steps * channels))
        n_blocks = max(1, target_missing // block_size)
        weights = np.mean(np.abs(clean[i]), axis=0) + 1e-6
        weights /= weights.sum()
        selected_channels = rng.choice(channels, size=n_blocks, p=weights)
        starts = rng.integers(0, steps - block_size + 1, size=n_blocks)
        for ch, start in zip(selected_channels, starts):
            mask[i, start:start + block_size, ch] = 0
    corrupted = clean.copy()
    corrupted[mask == 0] = np.nan
    return corrupted, mask


def limit_windows(x: np.ndarray, maximum: int | None) -> np.ndarray:
    if maximum is None or len(x) <= maximum:
        return x
    # Evenly spaced windows retain coverage across the chronological split.
    idx = np.linspace(0, len(x) - 1, maximum, dtype=int)
    return x[idx]


def make_models(n_steps: int, n_features: int, epochs: int, batch_size: int,
                patience: int, device: str, save_root: Path) -> dict:
    try:
        from pypots.imputation import BRITS, SAITS, USGAN
    except ImportError as exc:
        raise RuntimeError(
            "Install the pinned baseline dependency first: pip install pypots==2.0.0"
        ) from exc

    for name in ("SAITS", "BRITS", "USGAN"):
        (save_root / name).mkdir(parents=True, exist_ok=True)
    models = {
        "SAITS": SAITS(
            n_steps=n_steps, n_features=n_features, n_layers=2, d_model=64,
            n_heads=4, d_k=16, d_v=16, d_ffn=128, dropout=0.1,
            batch_size=batch_size, epochs=epochs, patience=patience,
            device=device, saving_path=str(save_root / "SAITS"), verbose=True,
        ),
        "BRITS": BRITS(
            n_steps=n_steps, n_features=n_features, rnn_hidden_size=64,
            batch_size=batch_size, epochs=epochs, patience=patience,
            device=device, saving_path=str(save_root / "BRITS"), verbose=True,
        ),
        "USGAN": USGAN(
            n_steps=n_steps, n_features=n_features, rnn_hidden_size=64,
            lambda_mse=1.0, hint_rate=0.7, dropout=0.0, G_steps=1, D_steps=1,
            batch_size=batch_size, epochs=epochs, patience=patience,
            device=device, saving_path=str(save_root / "USGAN"), verbose=True,
        ),
    }
    return models


def score_masked(clean: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict:
    missing = mask == 0
    if not missing.any():
        raise ValueError("Evaluation mask contains no artificially masked values.")
    if pred.shape != clean.shape or not np.isfinite(pred).all():
        raise ValueError(f"Invalid prediction array: shape={pred.shape}, expected={clean.shape}.")
    error = pred[missing].astype(np.float64) - clean[missing].astype(np.float64)
    return {
        "masked_entry_count": int(missing.sum()),
        "masked_entry_fraction": float(missing.mean()),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def summarize(output_root: Path, seeds: list[int]) -> dict:
    methods = ("SAITS", "BRITS", "USGAN")
    summary: dict[str, dict] = {}
    for method in methods:
        per_seed = []
        for seed in seeds:
            file = output_root / f"seed_{seed}" / method / "metrics.json"
            if file.exists():
                per_seed.append(json.loads(file.read_text(encoding="utf-8")))
        if not per_seed:
            continue
        summary[method] = {}
        for metric in ("mae", "rmse", "masked_entry_fraction"):
            values = np.asarray([row[metric] for row in per_seed], dtype=np.float64)
            summary[method][metric] = {
                "mean": float(values.mean()),
                "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                "completed_seeds": [row["seed"] for row in per_seed],
            }
    result = {
        "dataset": "MetroPT-3",
        "evaluation": "masked-input imputation only; not downstream forecasting",
        "summary": summary,
    }
    tmp = output_root / "summary.json.tmp"
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(output_root / "summary.json")
    return result


def run_seed(args: argparse.Namespace, seed: int, device: str) -> None:
    root = Path(args.output_dir) / f"seed_{seed}"
    root.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows, test_rows = split_and_scale(Path(args.data_path), seed)
    train = make_windows(train_rows, args.window_size, args.stride)
    val = make_windows(val_rows, args.window_size, args.stride)
    test = make_windows(test_rows, args.window_size, args.stride)
    train = limit_windows(train, args.max_train_windows)
    val = limit_windows(val, args.max_val_windows)
    test = limit_windows(test, args.max_test_windows)

    train_x, _ = apply_shared_block_masks(
        train, seed + 1000, args.clean_fraction, args.max_severity, args.block_size,
    )
    val_x, val_mask = apply_shared_block_masks(
        val, seed + 2000, args.clean_fraction, args.max_severity, args.block_size,
    )
    test_x, test_mask = apply_shared_block_masks(
        test, seed + 3000, args.clean_fraction, args.max_severity, args.block_size,
    )
    val_set = {
        "X": val_x,
        "X_ori": val,
        "indicating_mask": (val_mask == 0).astype(np.float32),
    }
    config = {
        "seed": seed,
        "dataset": "MetroPT-3",
        "data_path": str(Path(args.data_path).resolve()),
        "channels": METROPT_CHANNELS,
        "split": "chronological 70/15/15 after complete-case filtering",
        "window_size": args.window_size,
        "stride": args.stride,
        "train_windows": int(len(train)),
        "validation_windows": int(len(val)),
        "test_windows": int(len(test)),
        "mask": {
            "pattern": "MAR-like contiguous blocks, block_size timesteps",
            "clean_fraction": args.clean_fraction,
            "max_severity": args.max_severity,
            "same_masks_for_all_methods": True,
        },
        "training": {
            "pypots_version": "2.0.0",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "patience": args.patience,
            "optimizer": "PyPOTS default Adam",
            "selection": "minimum validation masked reconstruction MSE",
            "parameters": {
                "SAITS": {"n_layers": 2, "d_model": 64, "n_heads": 4,
                          "d_k": 16, "d_v": 16, "d_ffn": 128, "dropout": 0.1,
                          "ORT_weight": 1, "MIT_weight": 1},
                "BRITS": {"rnn_hidden_size": 64},
                "USGAN": {"rnn_hidden_size": 64, "lambda_mse": 1.0,
                          "hint_rate": 0.7, "dropout": 0.0,
                          "G_steps": 1, "D_steps": 1},
            },
        },
        "device": device,
        "scope_warning": "Imputation reconstruction benchmark only; no forecast model is trained.",
    }
    cfg_file = root / "run_config.json"
    if cfg_file.exists():
        old = json.loads(cfg_file.read_text(encoding="utf-8"))
        if old != config:
            raise ValueError(f"Existing run configuration differs: {cfg_file}")
    else:
        cfg_file.write_text(json.dumps(config, indent=2), encoding="utf-8")

    set_seed(seed)
    methods = make_models(
        args.window_size, train.shape[-1], args.epochs, args.batch_size,
        args.patience, device, root / "checkpoints",
    )
    for name, model in methods.items():
        method_root = root / name
        method_root.mkdir(parents=True, exist_ok=True)
        metrics_path = method_root / "metrics.json"
        if args.resume and metrics_path.exists():
            LOGGER.info("Skipping completed %s for seed %d", name, seed)
            continue
        LOGGER.info(
            "Training %s | seed=%d | train=%s val=%s test=%s | device=%s",
            name, seed, train_x.shape, val_x.shape, test_x.shape, device,
        )
        set_seed(seed)
        model.fit({"X": train_x}, val_set=val_set)
        prediction = np.asarray(model.impute({"X": test_x}), dtype=np.float32)
        result = score_masked(test, prediction, test_mask)
        result.update({"seed": seed, "method": name})
        tmp_metrics = metrics_path.with_suffix(".json.tmp")
        tmp_metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
        tmp_metrics.replace(metrics_path)
        np.savez_compressed(
            method_root / "test_imputations.npz",
            y_true=test, x_corrupted=test_x, observation_mask=test_mask,
            imputation=prediction,
        )
        LOGGER.info("Completed %s seed=%d: MAE=%.6f RMSE=%.6f", name, seed, result["mae"], result["rmse"])
        del model, prediction
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summarize(Path(args.output_dir), args.seeds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True, help="MetroPT CSV path")
    parser.add_argument("--output-dir", required=True, help="Use persistent Google Drive storage")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1337])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--clean-fraction", type=float, default=0.25)
    parser.add_argument("--max-severity", type=float, default=0.45)
    parser.add_argument("--max-train-windows", type=int, default=None,
                        help="Optional smoke-run cap; omit for full benchmark")
    parser.add_argument("--max-val-windows", type=int, default=None)
    parser.add_argument("--max-test-windows", type=int, default=None,
                        help="Optional smoke-run cap; omit for full benchmark")
    parser.add_argument("--resume", action="store_true", help="Skip model-seed pairs with saved metrics")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.window_size < 2 or args.stride < 1:
        parser.error("epochs, batch size, stride, and window size must be positive")
    if not 0 <= args.clean_fraction < 1 or not 0 < args.max_severity < 1:
        parser.error("clean_fraction must be in [0,1) and max_severity in (0,1)")
    if args.block_size < 1 or args.block_size >= args.window_size:
        parser.error("block_size must be positive and smaller than window_size")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    LOGGER.info("Device: %s", device)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        run_seed(args, seed, device)
    LOGGER.info("Benchmark complete. Summary: %s", output / "summary.json")


if __name__ == "__main__":
    main()

