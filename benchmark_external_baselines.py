#!/usr/bin/env python3
"""Evaluate validation-fitted uncertainty baselines on held-out predictions.

Calibration parameters are fitted only from the saved validation predictions;
the chronological test predictions are used only for final evaluation. The
split-conformal-style interval is reported with a temporal-dependence caveat:
overlapping time-series windows are not exchangeable, so a formal coverage
guarantee does not follow from this experiment.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import norm


def _array(data, key: str) -> np.ndarray:
    if key not in data:
        raise KeyError(f"Prediction artifact is missing required array {key!r}.")
    result = np.asarray(data[key], dtype=np.float64).reshape(-1)
    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f"Prediction array {key!r} is empty or contains non-finite values.")
    return result


def _validate_targets(y_left: np.ndarray, y_right: np.ndarray, label: str) -> None:
    if y_left.shape != y_right.shape or not np.array_equal(y_left, y_right):
        raise ValueError(f"The saved CALIPRED and baseline {label} targets do not match.")


def _validation_nll_scale(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    sigma = np.clip(sigma, 1e-8, None)
    scale = float(np.sqrt(np.mean(((y - mu) / sigma) ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid validation-fitted sigma multiplier: {scale!r}.")
    return scale


def _conformal_multiplier(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, alpha: float) -> float:
    sigma = np.clip(sigma, 1e-8, None)
    scores = np.abs(y - mu) / sigma
    # Finite-sample split-conformal rank. This remains an approximate
    # diagnostic for temporally dependent, overlapping windows.
    rank = min(int(math.ceil((len(scores) + 1) * (1.0 - alpha))), len(scores))
    if rank < 1:
        raise ValueError("Validation set is too small for the requested conformal level.")
    return float(np.sort(scores)[rank - 1])


def _gaussian_metrics(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> dict:
    sigma = np.clip(sigma, 1e-8, None)
    error = y - mu
    levels = np.asarray([0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    gaps = []
    for level in levels:
        z = norm.ppf((1.0 + level) / 2.0)
        gaps.append(abs(float(level) - float(np.mean(np.abs(error) <= z * sigma))))
    z95 = norm.ppf(0.975)
    zeta = error / sigma
    crps = sigma * (
        zeta * (2.0 * norm.cdf(zeta) - 1.0)
        + 2.0 * norm.pdf(zeta)
        - 1.0 / np.sqrt(np.pi)
    )
    return {
        "n": int(y.size),
        "mae": float(np.mean(np.abs(error))),
        "interval_ece": float(np.mean(gaps)),
        "coverage_95": float(np.mean(np.abs(error) <= z95 * sigma)),
        "mean_interval_width_95": float(np.mean(2.0 * z95 * sigma)),
        "gaussian_crps": float(np.mean(crps)),
    }


def _conformal_interval_metrics(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, q: float) -> dict:
    radius = q * np.clip(sigma, 1e-8, None)
    error = np.abs(y - mu)
    return {
        "n": int(y.size),
        "mae": float(np.mean(error)),
        "coverage_95": float(np.mean(error <= radius)),
        "mean_interval_width_95": float(np.mean(2.0 * radius)),
        "normalized_residual_quantile": float(q),
        "gaussian_crps": None,
    }


def evaluate_baselines_on_predictions(npz_path: str, alpha: float = 0.05) -> dict:
    """Fit uncertainty corrections on validation arrays and score the test arrays."""
    with np.load(npz_path, allow_pickle=False) as data:
        y_val = _array(data, "val_y_true")
        y_val_base = _array(data, "val_baseline_y_true")
        _validate_targets(y_val, y_val_base, "validation")
        mu_val_base = _array(data, "val_baseline_mu")
        sigma_val_base = _array(data, "val_baseline_sigma")
        mu_val_cali = _array(data, "val_mu")
        sigma_val_cali = _array(data, "val_sigma")
        if not (y_val.shape == mu_val_base.shape == sigma_val_base.shape == mu_val_cali.shape == sigma_val_cali.shape):
            raise ValueError("Saved validation predictions have inconsistent shapes.")

        y_test = _array(data, "calipred_y_true")
        y_test_base = _array(data, "baseline_y_true")
        _validate_targets(y_test, y_test_base, "test")
        mu_test_base = _array(data, "baseline_mu")
        sigma_test_base = _array(data, "baseline_sigma")
        mu_test_cali = _array(data, "calipred_mu")
        sigma_test_cali = _array(data, "calipred_sigma")
        if not (y_test.shape == mu_test_base.shape == sigma_test_base.shape == mu_test_cali.shape == sigma_test_cali.shape):
            raise ValueError("Saved test predictions have inconsistent shapes.")

    scale = _validation_nll_scale(y_val, mu_val_base, sigma_val_base)
    q = _conformal_multiplier(y_val, mu_val_base, sigma_val_base, alpha)
    return {
        "prediction_file": str(npz_path),
        "validation_fit": {
            "n": int(y_val.size),
            "baseline_nll_sigma_scale": scale,
            "split_conformal_normalized_residual_quantile": q,
            "alpha": alpha,
        },
        "test": {
            "trust_blind_raw_gaussian": _gaussian_metrics(y_test, mu_test_base, sigma_test_base),
            "trust_blind_validation_nll_scaled": _gaussian_metrics(y_test, mu_test_base, sigma_test_base * scale),
            "trust_blind_split_conformal_interval": _conformal_interval_metrics(y_test, mu_test_base, sigma_test_base, q),
            "calipred_raw_gaussian": _gaussian_metrics(y_test, mu_test_cali, sigma_test_cali),
        },
        "caveat": (
            "Validation only was used to fit scaling and conformal parameters. "
            "Because the observations are chronological and windows may overlap, "
            "the split-conformal interval is an empirical comparator and does not "
            "carry a formal exchangeability-based coverage guarantee."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare validation-fitted calibration baselines on held-out predictions."
    )
    parser.add_argument(
        "--pred-paths", nargs="+", default=None,
        help="One or more pipeline test_predictions.npz files. Defaults to common run-artifact folders.",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="Miscoverage level for the split-conformal interval.")
    parser.add_argument("--output", type=str, default="reviewer_baseline_comparison.json")
    args = parser.parse_args()
    if not (0.0 < args.alpha < 1.0):
        parser.error("--alpha must be between 0 and 1.")

    paths = args.pred_paths or (
        glob.glob("artifacts/**/predictions/test_predictions.npz", recursive=True)
        + glob.glob("checkpoints/**/test_predictions.npz", recursive=True)
    )
    paths = sorted(set(paths))
    if not paths:
        parser.error("No test_predictions.npz files found; pass --pred-paths explicitly.")

    results = []
    for path in paths:
        print(f"Evaluating with validation-only calibration: {path}")
        results.append(evaluate_baselines_on_predictions(path, alpha=args.alpha))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump({"runs": results}, handle, indent=2)
    print(f"Saved validation-fitted baseline comparison to {output}")


if __name__ == "__main__":
    main()

