#!/usr/bin/env python3
"""Evaluate trained checkpoints under controlled industrial fault patterns.

The test target remains clean and is never passed into DQA or IRI. IRI's
self-supervised reconstruction signal is computed only on observed input
values withheld from the two imputers. Faulted input windows are used only as
model inputs; this is a controlled corruption study, not validation on
naturally occurring failure logs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

from data_loader import IndustrialDataLoader, RealCorruptionInjector, create_dataloaders
from dqa_module import UpstreamDQAEngine
from fusion_engine import TrustFusionEngine
from iri_module import ImputationReliabilityEngine
from metrics_engine import calculate_gaussian_crps, expected_calibration_curve
from predictor import CaliPredTransformer

logger = logging.getLogger("RobustnessBenchmark")


def _load_model(checkpoint_path: Path, dataset: str, feature_names: list[str], device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Checkpoint has no metadata: {checkpoint_path}")
    if metadata.get("dataset") != dataset:
        raise ValueError(f"Checkpoint dataset does not match {dataset!r}: {checkpoint_path}")
    if list(metadata.get("feature_names", [])) != feature_names:
        raise ValueError(f"Checkpoint feature order does not match the dataset: {checkpoint_path}")
    config = metadata.get("model_config")
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint model configuration is missing: {checkpoint_path}")
    model = CaliPredTransformer(
        input_dim=int(config["input_dim"]),
        output_dim=int(config["output_dim"]),
        d_model=int(config["d_model"]),
        n_heads=int(config["n_heads"]),
        n_layers=int(config["n_layers"]),
        dropout=float(config.get("dropout", 0.1)),
        max_uncertainty_inflation=float(config.get("max_inflation", 10.0)),
        alpha_init=float(config.get("alpha_init", 0.5)),
        use_temperature=bool(config.get("use_temperature", False)),
        sigma_floor=float(config.get("sigma_floor", 0.1)),
        sigma_init_bias=float(config.get("sigma_init_bias", 0.5)),
        use_trust_attention=bool(config.get("use_trust_attention", True)),
        use_uncertainty_inflation=bool(config.get("use_uncertainty_inflation", True)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, metadata


def _corrupt(injector: RealCorruptionInjector, window: np.ndarray, scenario: str, args):
    if scenario == "burst_packet_loss":
        return injector.sensor_dropout(window, duration=args.dropout_steps)
    if scenario == "communication_delay":
        return injector.communication_delay(window, delay_steps=args.delay_steps)
    if scenario == "sensor_degradation":
        return injector.gradual_degradation(
            window, drift_strength=args.drift_strength, noise_snr_db=args.degradation_snr_db,
        )
    if scenario == "stuck_at_value":
        return injector.stuck_at_value(window, duration=args.stuck_steps)
    raise ValueError(f"Unsupported fault scenario: {scenario}")


def _prepare_window(
    corrupted: np.ndarray,
    timestamps: np.ndarray,
    n_features: int,
    dqa_engine: UpstreamDQAEngine,
    iri_engine: ImputationReliabilityEngine,
    fusion_engine: TrustFusionEngine,
    baseline_corr: np.ndarray,
    iri_aggregation: str,
):
    observation_mask = np.isfinite(corrupted).astype(np.int8)
    # This fit and validation use only values actually present in the input.
    ensemble, validation, holdout_mask = iri_engine.impute_ensemble(
        corrupted, observation_mask, return_validation=True,
    )
    iri_outputs = ensemble.copy()
    heldout = holdout_mask.astype(bool)
    iri_outputs[:, heldout] = validation[:, heldout]
    observed_input = np.nan_to_num(corrupted, nan=0.0)
    iri_grid = iri_engine.compute_iri(iri_outputs, observed_input, holdout_mask)

    dqa = dqa_engine.compute_dqa_score(
        mask=observation_mask,
        timestamps=timestamps,
        inference_time=float(timestamps[-1]) + 0.5,
        X_corrupted=corrupted,
        baseline_corr_matrix=baseline_corr,
    )
    dti_grid = fusion_engine.compute_dti(dqa, iri_grid)
    if iri_aggregation == "mean":
        dti = np.mean(dti_grid, axis=1)
    elif iri_aggregation == "median":
        dti = np.median(dti_grid, axis=1)
    elif iri_aggregation == "q25":
        dti = np.quantile(dti_grid, 0.25, axis=1)
    elif iri_aggregation == "min":
        dti = np.min(dti_grid, axis=1)
    else:
        raise ValueError(f"Unsupported IRI aggregation: {iri_aggregation}")
    return ensemble.mean(axis=0).astype(np.float32), dti.astype(np.float32)


def _metrics(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    mu = np.asarray(mu, dtype=np.float64).reshape(-1)
    sigma = np.clip(np.asarray(sigma, dtype=np.float64).reshape(-1), 1e-8, None)
    if not (y.shape == mu.shape == sigma.shape):
        raise ValueError("Prediction and target arrays have different shapes.")
    _, _, ece = expected_calibration_curve(y, mu, sigma)
    return {
        "mae": float(np.mean(np.abs(y - mu))),
        "gaussian_crps": float(calculate_gaussian_crps(y, mu, sigma)),
        "interval_ece": float(ece),
        "coverage_95": float(np.mean(np.abs(y - mu) <= norm.ppf(0.975) * sigma)),
        "mean_interval_width_95": float(np.mean(2.0 * norm.ppf(0.975) * sigma)),
    }


def run(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, _, test_ds, _, _, _ = create_dataloaders(
        dataset_name=args.dataset,
        file_path=args.data_path,
        window_size=args.window_size,
        stride=args.stride,
        forecast_horizon=args.forecast_horizon,
        batch_size=1,
        random_state=args.seed,
    )
    feature_names = list(train_ds.sensor_cols)
    model_cali, meta_cali = _load_model(Path(args.calipred_checkpoint), args.dataset, feature_names, device)
    model_base, meta_base = _load_model(Path(args.baseline_checkpoint), args.dataset, feature_names, device)
    if meta_cali.get("model_config") != meta_base.get("model_config"):
        raise ValueError("CALIPRED and baseline checkpoint model configurations differ.")
    if meta_cali.get("seed") != meta_base.get("seed"):
        raise ValueError("CALIPRED and baseline checkpoint seeds differ.")

    recorded_weights = meta_cali.get("dqa_weights", (1.0 / 3.0,) * 3)
    recorded_aggregation = meta_cali.get("iri_aggregation", "mean")
    if meta_base.get("dqa_weights", list(recorded_weights)) != meta_cali.get("dqa_weights", list(recorded_weights)):
        raise ValueError("CALIPRED and baseline checkpoints use different DQA weights.")
    if meta_base.get("iri_aggregation", recorded_aggregation) != recorded_aggregation:
        raise ValueError("CALIPRED and baseline checkpoints use different IRI aggregation.")

    dqa_engine = UpstreamDQAEngine(weights=tuple(recorded_weights), freshness_tau_seconds=60.0, max_corr_mae=0.5)
    iri_engine = ImputationReliabilityEngine(
        n_features=train_ds.n_features,
        epochs=args.iri_epochs,
        holdout_frac=args.iri_holdout,
        random_state=args.seed,
    )
    fusion_engine = TrustFusionEngine(clamp_inputs=True)
    baseline_corr = np.nan_to_num(np.corrcoef(train_ds.X.T), nan=0.0)
    injector = RealCorruptionInjector(random_state=args.seed + 917)
    scenarios = args.scenarios
    window_count = len(test_ds) if args.n_windows == 0 else min(args.n_windows, len(test_ds))
    logger.info("Evaluating %d/%d held-out windows on %s (%s).", window_count, len(test_ds), args.dataset, device)

    records = []
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for scenario in scenarios:
        for idx in range(window_count):
            clean, target, ts = test_ds[idx]
            clean_np = clean.numpy()
            corrupted, _fault_mask = _corrupt(injector, clean_np, scenario, args)
            imputed, dti = _prepare_window(
                corrupted, ts.numpy(), train_ds.n_features,
                dqa_engine, iri_engine, fusion_engine, baseline_corr,
                recorded_aggregation,
            )
            x_tensor = torch.as_tensor(imputed[None, ...], dtype=torch.float32, device=device)
            dti_tensor = torch.as_tensor(dti[None, ...], dtype=torch.float32, device=device)
            ones = torch.ones_like(dti_tensor)
            target_np = target[-1].numpy()
            with torch.no_grad():
                mu_cali, sigma_cali, _ = model_cali(x_tensor, dti_tensor)
                mu_base, sigma_base, _ = model_base(x_tensor, ones)
            predictions = {
                "calipred": (mu_cali[0, -1].cpu().numpy(), sigma_cali[0, -1].cpu().numpy(), float(dti.mean())),
                "trust_blind_baseline": (mu_base[0, -1].cpu().numpy(), sigma_base[0, -1].cpu().numpy(), 1.0),
            }
            for model_name, (mu, sigma, mean_dti) in predictions.items():
                error = target_np - mu
                row = {
                    "scenario": scenario,
                    "window_index": idx,
                    "model": model_name,
                    "mean_dti": mean_dti,
                    "mae": float(np.mean(np.abs(error))),
                    "gaussian_crps": float(calculate_gaussian_crps(target_np, mu, sigma)),
                    "coverage_95": float(np.mean(np.abs(error) <= norm.ppf(0.975) * sigma)),
                    "mean_interval_width_95": float(np.mean(2.0 * norm.ppf(0.975) * sigma)),
                }
                records.append(row)
                for key, value in row.items():
                    if key not in {"scenario", "window_index", "model"}:
                        grouped[scenario][model_name][key].append(value)

    summary = {}
    for scenario, models in grouped.items():
        summary[scenario] = {}
        for model_name, metrics in models.items():
            summary[scenario][model_name] = {
                key: float(np.mean(values)) for key, values in metrics.items()
            }
            summary[scenario][model_name]["n_windows"] = int(len(metrics["mae"]))

    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "code_revision": meta_cali.get("code_revision"),
        "checkpoint_seed": meta_cali.get("seed"),
        "device": str(device),
        "window_count": int(window_count),
        "iri_epochs": int(args.iri_epochs),
        "iri_holdout_fraction": float(args.iri_holdout),
        "dqa_weights": list(recorded_weights),
        "iri_aggregation": recorded_aggregation,
        "protocol": "controlled input corruption on chronological test windows; future targets remain clean; IRI validation uses observed input holdouts only",
        "summary": summary,
        "caveat": "These injected fault patterns are controlled simulations, not naturally observed failure records. Window-level means are descriptive; no confidence intervals or significance tests are computed.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("metropt", "ai4i2020", "tep"), default="metropt")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--calipred-checkpoint", required=True)
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--forecast-horizon", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-windows", type=int, default=100,
                        help="Number of test windows; set 0 to process the full test split.")
    parser.add_argument("--iri-epochs", type=int, default=30)
    parser.add_argument("--iri-holdout", type=float, default=0.15)
    parser.add_argument("--dropout-steps", type=int, default=20)
    parser.add_argument("--delay-steps", type=int, default=3)
    parser.add_argument("--drift-strength", type=float, default=0.5)
    parser.add_argument("--degradation-snr-db", type=float, default=25.0)
    parser.add_argument("--stuck-steps", type=int, default=30)
    parser.add_argument("--scenarios", nargs="+",
                        choices=("burst_packet_loss", "communication_delay", "sensor_degradation", "stuck_at_value"),
                        default=("burst_packet_loss", "communication_delay", "sensor_degradation"))
    parser.add_argument("--output", default="artifacts/robustness/summary.json")
    args = parser.parse_args()
    if args.n_windows < 0:
        parser.error("--n-windows must be non-negative; use 0 for all test windows.")
    if not (0.0 < args.iri_holdout < 1.0):
        parser.error("--iri-holdout must be between 0 and 1.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    result = run(args)
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved robustness summary and per-window CSV under {Path(args.output).parent}.")


if __name__ == "__main__":
    main()

