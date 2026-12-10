# Reproducible CALI-PRED experiments in Colab

This branch adds controls and scripts for reviewer-requested experiments. It does not contain newly generated experimental results. Run the experiments on your data and report only the outputs that complete successfully.

## 1. Keep runs and checkpoints after a Colab reset

Mount Google Drive before training and direct both outputs and checkpoints to it. Do not train into `/content` if you need the files after a runtime disconnect. Use a fresh directory for each experimental configuration so results cannot overwrite one another.

```python
from google.colab import drive
drive.mount('/content/drive')

%cd /content
!git clone --branch codex/reviewer-experiments-colab-checkpoints https://github.com/Armin1126/CALI-PRED.git
%cd /content/CALI-PRED
```

```python
from pathlib import Path
DATA = '/content/CALI-PRED/data/metropt/MetroPT3(AirCompressor).csv'
DRIVE_ROOT = Path('/content/drive/MyDrive/CALI-PRED-runs')
RUN = DRIVE_ROOT / 'metropt_seed42_iri-observed-holdout'
RUN.mkdir(parents=True, exist_ok=True)
```

For a single training run, first create a development report on Drive, then train. The report path must exist before a full run starts.

```python
import subprocess, sys

DEV = RUN / 'development'
subprocess.run([
    sys.executable, '-u', 'pipeline.py',
    '--dataset', 'metropt', '--data-path', DATA,
    '--development', '--seed', '42', '--stride', '100',
    '--artifact-dir', str(DEV),
    '--checkpoint-dir', str(DEV / 'checkpoints'),
], check=True)
mini_report = DEV / 'run_config.json'
assert mini_report.is_file(), f'Missing development report: {mini_report}'

subprocess.run([
    sys.executable, '-u', 'pipeline.py',
    '--dataset', 'metropt', '--data-path', DATA,
    '--epochs', '30', '--iri-epochs', '30',
    '--calibration-weight', '0.2',
    '--mini-run-report', str(mini_report),
    '--artifact-dir', str(RUN),
    '--checkpoint-dir', str(RUN / 'checkpoints'),
    '--stride', '100', '--seed', '42',
], check=True)
```

The best validation-selected checkpoints are written during training. A notebook/runtime failure can still interrupt an in-progress epoch, but completed checkpoint files and artifacts remain on Drive. A fresh run should use a new `RUN` name. The multi-seed orchestrator can reuse completed matching seed artifacts and predict from matching saved checkpoints with `--resume-existing` (enabled by default); configuration mismatches are rejected.

## 2. Run a full multi-seed experiment

Run the development check above first and point `--mini-run-report` at its `run_config.json`. The orchestrator defaults to the full split; `--max-windows` is only for explicitly capped development runs. Keep outputs on Drive.

```python
MULTI = DRIVE_ROOT / 'metropt_main_10seeds_iri-observed-holdout'
subprocess.run([
    sys.executable, '-u', 'run_multiseed_pipeline.py',
    '--dataset', 'metropt', '--data-path', DATA,
    '--seeds', '42', '123', '456', '789', '1337', '2024', '2025', '2026', '31415', '27182',
    '--epochs', '30', '--iri-epochs', '30', '--stride', '100',
    '--calibration-weight', '0.2',
    '--mini-run-report', str(mini_report),
    '--artifact-dir', str(MULTI),
    '--checkpoint-dir', str(MULTI / 'checkpoints'),
    '--dqa-weights', '0.333333', '0.333333', '0.333334',
    '--iri-aggregation', 'mean',
], check=True)
```

Use the same dataset split, seed list, training settings, and model settings when comparing experimental configurations. Give each configuration a separate artifact directory. Ten seeds are a practical target, not a guarantee that the experiments will be accepted; report the seed-level values and dispersion, not only a pooled value.

## 3. DQA weight and IRI aggregation sensitivity

`run_multiseed_pipeline.py` exposes three DQA weights (completeness, freshness, consistency) and IRI channel aggregation (`mean`, `median`, `q25`, `min`). The weights must be nonnegative and sum to one. To keep the first sensitivity screen manageable, use the same fixed seed subset and training protocol for every row, then extend promising comparisons to the full seed list. Do not change multiple factors at once.

Example alternative, with its own output directory:

```python
SENS = DRIVE_ROOT / 'metropt_sensitivity_dqa-equal_iri-q25'
subprocess.run([
    sys.executable, '-u', 'run_multiseed_pipeline.py',
    '--dataset', 'metropt', '--data-path', DATA,
    '--seeds', '42', '123', '456',
    '--epochs', '30', '--iri-epochs', '30', '--stride', '100',
    '--calibration-weight', '0.2',
    '--mini-run-report', str(mini_report),
    '--artifact-dir', str(SENS), '--checkpoint-dir', str(SENS / 'checkpoints'),
    '--dqa-weights', '0.333333', '0.333333', '0.333334',
    '--iri-aggregation', 'q25',
], check=True)
```

This is a screening comparison, not a substitute for a full sensitivity study. Record the exact settings and do not select a configuration using the test set.

## 4. Controlled fault-pattern evaluation

After a full run, evaluate its checkpoints under burst packet loss, delayed/stale readings, gradual degradation, and stuck-at values. The test target is retained as the forecast target; injected corruptions affect only the model input. This is a controlled simulation, not evidence from naturally recorded sensor faults.

```python
CHECKPOINTS = RUN / 'checkpoints'
subprocess.run([
    sys.executable, '-u', 'robustness_benchmark.py',
    '--dataset', 'metropt', '--data-path', DATA,
    '--calipred-checkpoint', str(CHECKPOINTS / 'best_model_calipred.pt'),
    '--baseline-checkpoint', str(CHECKPOINTS / 'best_model_baseline.pt'),
    '--seed', '42', '--stride', '100', '--iri-epochs', '30',
    '--n-windows', '0',
    '--scenarios', 'burst_packet_loss', 'communication_delay', 'sensor_degradation', 'stuck_at_value',
    '--output', str(RUN / 'robustness' / 'summary.json'),
], check=True)
```

The output JSON and CSV contain per-scenario forecasting MAE, Gaussian CRPS, empirical 95% interval coverage, and interval width for CALI-PRED and a trust-blind baseline. The current summary is descriptive and does not calculate confidence intervals or significance tests.

## 5. Validation-fitted uncertainty comparisons

The pipeline saves validation and test prediction arrays in `predictions/test_predictions.npz`. Calibration parameters in `benchmark_external_baselines.py` are fitted using validation predictions only. Test predictions are used only for reporting. The normalized-residual interval is an empirical split-conformal comparator; overlapping time-series windows violate the usual exchangeability assumption, so do not claim a formal coverage guarantee from it.

```python
subprocess.run([
    sys.executable, '-u', 'benchmark_external_baselines.py',
    '--pred-paths', str(RUN / 'predictions' / 'test_predictions.npz'),
    '--output', str(RUN / 'reviewer_uncertainty_comparison.json'),
], check=True)
```

## 6. Download checkpoints from Colab

Drive is the persistent copy. To also download a portable ZIP through the Colab browser:

```python
subprocess.run([
    sys.executable, 'colab_checkpoint_tools.py',
    '--run-dir', str(RUN), '--output', str(DRIVE_ROOT / f'{RUN.name}_checkpoints.zip'),
], check=True)
from google.colab import files
files.download(str(DRIVE_ROOT / f'{RUN.name}_checkpoints.zip'))
```

The ZIP contains checkpoint weights, run configuration, metrics, training history, and logs when present. Prediction arrays and cached data are kept separately on Drive to avoid a very large download. Copy the ZIP to Drive before starting its browser download; the browser transfer itself can be interrupted for large files.

## Scope and interpretation

The revised IRI reconstruction validation deliberately withholds observed input values from both imputers and computes its error only on those withheld observations. It must not use clean pre-corruption values that would be unavailable at deployment. This changes the evaluated method; previous metrics and five-seed results do not establish results for this code revision. Re-run the baselines and CALI-PRED under the same updated pipeline before reporting comparisons.

This branch adds controlled fault simulations, DQA/IRI sensitivity controls, and validation-only uncertainty comparisons. It does not implement or run BRITS/SAITS/GAN forecasting baselines, Monte Carlo Dropout, conformal prediction with guaranteed coverage, or validation on AI4I/TEP. Those remain substantial experiments unless you already have compatible data and compute. The repository accepts AI4I/TEP CSVs, but their results must be generated and checked separately before being described as evidence.

