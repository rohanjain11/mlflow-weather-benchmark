# MLflow Weather Benchmark

![CI](https://github.com/rohanjain11/mlflow-weather-benchmark/actions/workflows/ci.yml/badge.svg)

Production-style ML benchmarking pipeline for **weather forecast bias correction**. Fetches real hourly weather from the free [Open-Meteo API](https://open-meteo.com/) (Boulder, CO — no API key), engineers temporal features, trains five regression models on temperature and humidity, logs every experiment to MLflow, and enforces an automated quality gate that rejects models failing to beat a pre-ML baseline.

**Repo:** [github.com/rohanjain11/mlflow-weather-benchmark](https://github.com/rohanjain11/mlflow-weather-benchmark)

## Highlights

- 5 models × 2 targets = **10 MLflow experiment runs** with full param/metric/artifact logging
- **Automated quality gate** — models must beat a mean-prediction baseline on test MAE
- **GitHub Actions CI** — syntax check, live API smoke test, quality gate unit test, training smoke test
- **EDA notebook** — distributions, diurnal patterns, correlation heatmap, feature importance
- All models achieved **77–85% MAE improvement** over baseline on real weather data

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
├── artifacts/                   # Plots, results_summary.csv, EDA outputs (gitignored)
├── mlflow.db                    # MLflow tracking store — SQLite (gitignored)
├── mlartifacts/                 # MLflow model + plot artifacts (gitignored)
├── src/
│   ├── data_loader.py           # API fetch, feature engineering, caching
│   ├── models.py                # 5 model definitions + hyperparameter grids
│   ├── quality_gate.py          # Baseline comparison gate
│   ├── train.py                 # Main training + MLflow logging
│   ├── evaluate.py              # Comparison and scatter plots
│   └── mlflow_config.py         # Shared MLflow tracking URI
├── notebooks/
│   └── weather_eda.ipynb        # EDA notebook
├── scripts/
│   └── mlflow_ui.sh             # Start MLflow UI (auto-picks free port)
├── .github/workflows/ci.yml     # GitHub Actions CI
├── requirements.txt
└── README.md
```

## Quick Start

```bash
git clone https://github.com/rohanjain11/mlflow-weather-benchmark.git
cd mlflow-weather-benchmark

# Install dependencies (use conda base or a venv — not system Python)
pip install -r requirements.txt

# Fetch data and verify pipeline (writes data/*.csv)
python src/data_loader.py

# Train all 5 models × 2 targets, log to MLflow
python src/train.py

# Generate model comparison plots
python src/evaluate.py

# Browse experiments in browser (prints URL — port may vary)
bash scripts/mlflow_ui.sh
```

Open the URL printed by the script (e.g. `http://127.0.0.1:5001`). Port 5001 is tried first; if busy, a free port is chosen automatically.

## EDA Notebook

`notebooks/weather_eda.ipynb` covers:

- Summary statistics
- Variable distributions (temperature, humidity, wind, precipitation)
- Diurnal temperature pattern by hour of day
- Feature correlation heatmap
- Random Forest feature importance for both targets

### Setup

```bash
pip install -r requirements.txt
python src/data_loader.py

# Register Jupyter kernel (one time)
python -m ipykernel install --user --name mlflow-weather --display-name "Python (mlflow-weather)"

# Launch
jupyter notebook notebooks/weather_eda.ipynb
```

**In Cursor / VS Code:** select kernel **`Python (mlflow-weather)`** or your **conda `base`** env — the same Python where you installed requirements. Do **not** use system `/usr/bin/python3`.

EDA plots are saved to `artifacts/`:

- `eda_distributions.png`
- `eda_diurnal_temperature.png`
- `eda_correlation_heatmap.png`
- `eda_feature_importance_temperature_2m.png`
- `eda_feature_importance_relative_humidity_2m.png`

## How It Works

### Data (`src/data_loader.py`)

Fetches 90 days of hourly Boulder weather: `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `precipitation`.

Eight engineered features: hour of day, wind, precipitation, 1h/3h temperature lags, 1h humidity lag, 6h rolling means. ~960 usable rows after dropping NaN from lags (~2,184 raw hours).

| File | Description |
|------|-------------|
| `data/raw_weather.csv` | Raw API response |
| `data/engineered_weather.csv` | Features + targets |

`train.py` loads from cache by default. Use `--refresh-data` to re-fetch from the API.

### Models (`src/models.py`)

| Model | Hyperparameters (RandomizedSearchCV) |
|-------|--------------------------------------|
| Random Forest | `n_estimators`, `max_depth`, `min_samples_split` |
| Gradient Boosting | `n_estimators`, `learning_rate`, `max_depth` |
| XGBoost | `n_estimators`, `max_depth`, `learning_rate`, `subsample` |
| MLP | `hidden_layer_sizes`, `alpha` |
| SVR | `C`, `epsilon` (RBF kernel) |

Search: `n_iter=10`, `cv=3`, `random_state=42`, scoring=`neg_mean_absolute_error`.

### Training (`src/train.py`)

Per model and target (10 runs):

1. Compute baseline MAE (predict training-set mean on test set)
2. Hyperparameter search + fit
3. Evaluate test MAE / MSE
4. Quality gate: pass only if `test_mae < baseline_mae`
5. Log params, metrics, tags, plots, model to MLflow
6. Save ranked summary to `artifacts/results_summary.csv`

### Quality Gate (`src/quality_gate.py`)

```
test_mae < baseline_mae
improvement_pct = (baseline_mae - test_mae) / baseline_mae × 100
```

Failed models are tagged `REJECTED` in MLflow.

## CLI Options

```bash
python src/train.py --refresh-data   # Re-fetch from Open-Meteo API
python src/train.py --smoke-test     # Fast test: RF on temperature, n_iter=2
MLFLOW_PORT=5002 bash scripts/mlflow_ui.sh
```

## MLflow Tracking

**Experiment:** `weather-bias-correction`

| Category | Logged per run |
|----------|----------------|
| Params | `model_name`, `target_variable`, best hyperparameters |
| Metrics | `train_mae`, `test_mae`, `train_mse`, `test_mse`, `baseline_mae` |
| Tags | `quality_gate_status`, `quality_gate_improvement_pct` |
| Artifacts | Model, feature importance (trees), pred vs actual plot |

Tracking: `mlflow.db` (SQLite). Artifacts: `mlartifacts/`.

## Results

Boulder hourly data — baseline temperature MAE = **5.71°C**, humidity MAE = **18.63%**.

### Temperature (`temperature_2m`)

| Model | Test MAE | Baseline | Improvement | Status |
|-------|----------|----------|-------------|--------|
| MLP | 0.87 | 5.71 | 84.8% | PASSED |
| SVR | 0.88 | 5.71 | 84.7% | PASSED |
| XGBoost | 0.91 | 5.71 | 84.0% | PASSED |
| Gradient Boosting | 0.92 | 5.71 | 84.0% | PASSED |
| Random Forest | 1.00 | 5.71 | 82.5% | PASSED |

### Humidity (`relative_humidity_2m`)

| Model | Test MAE | Baseline | Improvement | Status |
|-------|----------|----------|-------------|--------|
| SVR | 3.76 | 18.63 | 79.8% | PASSED |
| MLP | 3.90 | 18.63 | 79.1% | PASSED |
| Random Forest | 4.13 | 18.63 | 77.8% | PASSED |
| XGBoost | 4.14 | 18.63 | 77.8% | PASSED |
| Gradient Boosting | 4.19 | 18.63 | 77.5% | PASSED |

**10/10 models passed** the quality gate.

## CI

GitHub Actions on every push/PR to `main`:

1. `python -m py_compile src/*.py`
2. `python src/data_loader.py` (live API)
3. Quality gate unit test
4. `python src/train.py --smoke-test`

## Requirements

- Python 3.10+
- `mlflow`, `scikit-learn`, `xgboost`, `pandas`, `numpy`, `matplotlib`, `requests`, `jupyter`, `seaborn`, `pytest`

Install: `pip install -r requirements.txt`

## Local Files (gitignored)

These are generated at runtime and not committed:

| Path | Created by |
|------|------------|
| `data/*.csv` | `data_loader.py` |
| `artifacts/` | `train.py`, `evaluate.py`, EDA notebook |
| `mlflow.db` | `train.py` |
| `mlartifacts/` | `train.py` |
| `mlruns/` | legacy MLflow runs (if any) |
