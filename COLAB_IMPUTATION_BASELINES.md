# Imputation baseline benchmark (MetroPT)

This experiment compares PyPOTS implementations of SAITS, BRITS, and USGAN on the same chronologically split MetroPT windows and the same synthetic block masks per seed. Metrics (MAE and RMSE) are calculated only at artificially masked input entries. Checkpoints, predictions, per-seed metrics, and an aggregate JSON summary are written under the requested output directory; use Google Drive for persistence.

**Scope:** this is a masked-value imputation benchmark. It does not train or evaluate the downstream CALI-PRED forecasting model, so it cannot support claims that one imputer improves forecast accuracy. A downstream comparison would require training the same forecasting head separately on each imputer's outputs. CALI-PRED's existing IRI components are SAITS-style/BRITS-style variants, not these canonical baseline implementations.

The script pins PyPOTS 2.0.0 because this version exposes SAITS, BRITS, and USGAN through the same imputation API. PyPOTS documents these models as imputers with `fit()` and `impute()` methods, and documents USGAN as its adversarial imputation model.

## Colab

Clone the experimental branch and install the optional dependency:

```python
%cd /content
!git clone --branch codex/reviewer-imputation-baselines https://github.com/Armin1126/CALI-PRED.git CALI-PRED-baselines
%cd /content/CALI-PRED-baselines
!pip install -r requirements-imputation-baselines.txt
```

First run a short smoke configuration. It is only for checking dependency, path, and artifact behavior; do not report its metrics as final results:

```python
from pathlib import Path
import subprocess, sys

DATA = "/content/drive/MyDrive/CALI-PRED-data/MetroPT3(AirCompressor).csv"
OUT = Path("/content/drive/MyDrive/CALI-PRED-runs/metropt_imputation_baselines_smoke")
OUT.mkdir(parents=True, exist_ok=True)
subprocess.run([
    sys.executable, "-u", "benchmark_imputation_baselines.py",
    "--data-path", DATA,
    "--output-dir", str(OUT),
    "--seeds", "42",
    "--epochs", "2", "--patience", "2",
    "--max-train-windows", "128",
    "--max-val-windows", "64",
    "--max-test-windows", "64",
], check=True)
```

After the smoke run completes, run all five seeds with full train, validation, and test windows. Leave the output directory on Drive; `--resume` skips already completed model/seed pairs:

```python
OUT = Path("/content/drive/MyDrive/CALI-PRED-runs/metropt_imputation_baselines_full")
OUT.mkdir(parents=True, exist_ok=True)
subprocess.run([
    sys.executable, "-u", "benchmark_imputation_baselines.py",
    "--data-path", DATA,
    "--output-dir", str(OUT),
    "--seeds", "42", "123", "456", "789", "1337",
    "--epochs", "30", "--patience", "7", "--batch-size", "32",
    "--resume",
], check=True)
```

The final aggregate is `summary.json`; each model/seed has `metrics.json`, `test_imputations.npz`, and a checkpoint directory. Use the five-seed aggregate as descriptive mean and sample SD only. The overlapping windows are dependent, and this script does not run significance tests.

PyPOTS references: [SAITS, BRITS, and imputation API](https://docs.pypots.com/en/latest/pypots.imputation.html); [USGAN API](https://docs.pypots.com/en/latest/_modules/pypots/imputation/usgan/model.html).

