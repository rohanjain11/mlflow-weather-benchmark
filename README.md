# MLflow Weather Benchmark

A production-style ML benchmarking pipeline for weather forecast bias correction. The project fetches real hourly weather data from the free [Open-Meteo API](https://open-meteo.com/) (Boulder, CO — no API key required), engineers temporal features, trains five regression models to predict temperature and humidity, logs every experiment to MLflow, and enforces an automated quality gate that rejects models failing to beat a pre-ML baseline.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌───────────┐     ┌────────┐     ┌──────────────┐     ┌─────────────────────┐
│ Open-Meteo  │────▶│ data_loader  │────▶│  train.py │────▶│ MLflow │────▶│ quality_gate │────▶│ data/ + artifacts/  │
│    API      │     │  (features)  │     │ (5 models)│     │tracking│     │  (MAE check) │     │ mlflow.db + plots   │
└─────────────┘     └──────────────┘     └───────────┘     └────────┘     └──────────────┘     └─────────────────────┘
                           │
                           ▼
                    data/raw_weather.csv
                    data/engineered_weather.csv
```

## Project Structure

```
mlflow-weather-benchmark/
├── data/                        # Cached weather CSVs (gitignored)
├── artifacts/                   # Local plots + results_summary.csv
├── mlflow.db                    # MLflow experiment tracking (SQLite)
├── mlartifacts/                 # Models and plots logged by MLflow
├── src/
│   ├── data_loader.py           # API fetch, feature engineering, caching
│   ├── models.py                # 5 model definitions + hyperparameter grids
│   ├── quality_gate.py          # Baseline comparison gate
│   ├── train.py                 # Main training + MLflow logging
│   ├── evaluate.py              # Comparison and scatter plots
│   └── mlflow_config.py         # Shared tracking URI config
├── scripts/
│   └── mlflow_ui.sh             # Start MLflow UI (auto-picks free port)
├── .github/workflows/ci.yml     # GitHub Actions quality gate
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Fetch data and verify pipeline (writes data/*.csv)
python src/data_loader.py

# 3. Train all 5 models × 2 targets, log to MLflow
python src/train.py

# 4. Generate comparison plots in artifacts/
python src/evaluate.py

# 5. Browse experiments (prints URL — port may vary)
bash scripts/mlflow_ui.sh
```

Open the URL printed by the script (e.g. `http://127.0.0.1:5001`). Port 5001 is tried first; if busy, a free port is chosen automatically.

## How It Works

### 1. Data (`src/data_loader.py`)

Fetches 90 days of hourly weather for Boulder, Colorado:

- `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `precipitation`

Engineers eight features: hour of day, wind, precipitation, temperature/humidity lags, and 6-hour rolling means. Rows with NaN (from lags) are dropped (~960 usable rows from ~2,184 raw hours).

Data is cached locally:

| File | Description |
|------|-------------|
| `data/raw_weather.csv` | Raw API response |
| `data/engineered_weather.csv` | Features + targets, ready for training |

`train.py` loads from cache by default. Use `--refresh-data` to re-fetch from the API.

### 2. Models (`src/models.py`)

Five regressors, each tuned with `RandomizedSearchCV` (`n_iter=10`, `cv=3`, `random_state=42`):

| Model | Hyperparameters searched |
|-------|--------------------------|
| Random Forest | `n_estimators`, `max_depth`, `min_samples_split` |
| Gradient Boosting | `n_estimators`, `learning_rate`, `max_depth` |
| XGBoost | `n_estimators`, `max_depth`, `learning_rate`, `subsample` |
| MLP | `hidden_layer_sizes`, `alpha` |
| SVR | `C`, `epsilon` (RBF kernel) |

### 3. Training (`src/train.py`)

For each model and target (10 runs total):

1. Compute **baseline MAE** — predict training-set mean for every test sample
2. Fit model with hyperparameter search
3. Evaluate test MAE and MSE
4. Run quality gate (pass only if `test_mae < baseline_mae`)
5. Log params, metrics, tags, plots, and saved model to MLflow
6. Print ranked summary table and save `artifacts/results_summary.csv`

### 4. Quality Gate (`src/quality_gate.py`)

A model **passes** only when its test MAE beats the mean-prediction baseline:

```
test_mae < baseline_mae
improvement_pct = (baseline_mae - test_mae) / baseline_mae × 100
```

Failed models are tagged `REJECTED` in MLflow with a rejection reason.

### 5. Evaluation (`src/evaluate.py`)

Generates from `artifacts/results_summary.csv`:

- Horizontal bar charts comparing all models vs baseline per target
- Predicted vs actual scatter plots with 1:1 reference line

## CLI Options

```bash
# Re-fetch weather from API instead of using cached CSVs
python src/train.py --refresh-data

# Fast CI-style smoke test (Random Forest, temperature only, n_iter=2)
python src/train.py --smoke-test

# Force a specific MLflow UI port
MLFLOW_PORT=5002 bash scripts/mlflow_ui.sh
```

## What MLflow Tracks

Experiment: **`weather-bias-correction`**

| Category | Logged per run |
|----------|----------------|
| **Params** | `model_name`, `target_variable`, best hyperparameters |
| **Metrics** | `train_mae`, `test_mae`, `train_mse`, `test_mse`, `baseline_mae` |
| **Tags** | `quality_gate_status`, `quality_gate_improvement_pct`, rejection reason |
| **Artifacts** | Saved model, feature importance (tree models), pred vs actual plot |

A final `summary` run logs `artifacts/results_summary.csv`.

Tracking store: `mlflow.db` (SQLite). Artifacts: `mlartifacts/`.

## Results

From a full run on Boulder hourly data (baseline temperature MAE = 5.71°C, humidity MAE = 18.63%):

### Temperature (`temperature_2m`)

| Model | Test MAE | Baseline MAE | Improvement | Status |
|-------|----------|--------------|-------------|--------|
| MLP | 0.87 | 5.71 | 84.8% | PASSED |
| SVR | 0.88 | 5.71 | 84.7% | PASSED |
| XGBoost | 0.91 | 5.71 | 84.0% | PASSED |
| Gradient Boosting | 0.92 | 5.71 | 84.0% | PASSED |
| Random Forest | 1.00 | 5.71 | 82.5% | PASSED |

### Humidity (`relative_humidity_2m`)

| Model | Test MAE | Baseline MAE | Improvement | Status |
|-------|----------|--------------|-------------|--------|
| SVR | 3.76 | 18.63 | 79.8% | PASSED |
| MLP | 3.90 | 18.63 | 79.1% | PASSED |
| Random Forest | 4.13 | 18.63 | 77.8% | PASSED |
| XGBoost | 4.14 | 18.63 | 77.8% | PASSED |
| Gradient Boosting | 4.19 | 18.63 | 77.5% | PASSED |

All 10 models passed the quality gate.

## CI

![CI](https://github.com/YOUR_USERNAME/mlflow-weather-benchmark/actions/workflows/ci.yml/badge.svg)

GitHub Actions runs on every push and pull request to `main`:

1. Python syntax check (`py_compile`)
2. Data loader smoke test (live API fetch)
3. Quality gate unit test
4. Training smoke test (`python src/train.py --smoke-test`)

## Requirements

- Python 3.10+
- See `requirements.txt` for pinned dependencies: `mlflow`, `scikit-learn`, `xgboost`, `pandas`, `numpy`, `matplotlib`, `requests`
