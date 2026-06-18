"""Training pipeline with MLflow experiment tracking and quality gates."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (  # noqa: E402
    TARGET_COLUMNS,
    get_feature_data,
    get_train_test_split,
)
from src.mlflow_config import ARTIFACT_ROOT, TRACKING_URI  # noqa: E402
from src.models import build_search, get_models  # noqa: E402
from src.quality_gate import check_quality, log_quality_result  # noqa: E402

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EXPERIMENT_NAME = "weather-bias-correction"
RANDOM_STATE = 42


def compute_baseline_mae(y_train: pd.Series, y_test: pd.Series) -> float:
    """Compute MAE for a mean-prediction baseline on the test set.

    Args:
        y_train: Training targets used to compute the mean.
        y_test: Test targets to evaluate against.

    Returns:
        Baseline mean absolute error.
    """
    baseline_pred = np.full(shape=len(y_test), fill_value=y_train.mean())
    return float(mean_absolute_error(y_test, baseline_pred))


def log_feature_importance(
    model,
    feature_names: list[str],
    model_name: str,
    target: str,
) -> Path:
    """Create and save a feature importance bar chart for tree-based models.

    Args:
        model: Fitted estimator with ``feature_importances_``.
        feature_names: Names of input features.
        model_name: Model identifier.
        target: Target variable name.

    Returns:
        Path to the saved PNG file.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    importances = model.feature_importances_
    order = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i] for i in order],
        importances[order],
        color="teal",
    )
    ax.set_title(f"Feature Importance — {model_name} ({target})")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()

    output_path = ARTIFACTS_DIR / f"feature_importance_{model_name}_{target}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def log_pred_vs_actual_plot(
    y_test: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    target: str,
    test_mae: float,
) -> Path:
    """Create and save a predicted-vs-actual scatter plot.

    Args:
        y_test: Ground-truth test targets.
        y_pred: Model predictions.
        model_name: Model identifier.
        target: Target variable name.
        test_mae: Test MAE to annotate on the plot.

    Returns:
        Path to the saved PNG file.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.5, edgecolors="none", s=20)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="1:1 line")

    ax.set_title(f"Predicted vs Actual — {model_name} ({target})")
    ax.set_xlabel(f"Actual {target}")
    ax.set_ylabel(f"Predicted {target}")
    ax.annotate(f"MAE = {test_mae:.3f}", xy=(0.05, 0.95), xycoords="axes fraction", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_path = ARTIFACTS_DIR / f"pred_vs_actual_{model_name}_{target}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def train_and_log(
    model_config: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    target: str,
    baseline_mae: float,
    n_iter: int,
) -> dict:
    """Train a single model, log to MLflow, and return summary metrics.

    Args:
        model_config: Model configuration from :func:`get_models`.
        X_train: Training features.
        X_test: Test features.
        y_train: Training targets.
        y_test: Test targets.
        target: Target variable name.
        baseline_mae: Pre-ML baseline MAE for quality gate comparison.
        n_iter: Number of RandomizedSearchCV iterations.

    Returns:
        Dict with run summary metrics and predictions for the results table.
    """
    model_name = model_config["name"]
    run_name = f"{model_name}_{target}"
    print(f"\nTraining {run_name}...")

    search = build_search(model_config, n_iter=n_iter)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    train_mae = float(mean_absolute_error(y_train, y_train_pred))
    test_mae = float(mean_absolute_error(y_test, y_test_pred))
    train_mse = float(mean_squared_error(y_train, y_train_pred))
    test_mse = float(mean_squared_error(y_test, y_test_pred))

    quality_result = check_quality(model_name, test_mae, baseline_mae)
    status = "PASSED" if quality_result["passed"] else "REJECTED"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("target_variable", target)
        for param_name, param_value in search.best_params_.items():
            mlflow.log_param(param_name, param_value)

        mlflow.log_metric("train_mae", train_mae)
        mlflow.log_metric("test_mae", test_mae)
        mlflow.log_metric("train_mse", train_mse)
        mlflow.log_metric("test_mse", test_mse)
        mlflow.log_metric("baseline_mae", baseline_mae)

        mlflow.set_tag("target_variable", target)
        mlflow.set_tag("quality_gate_status", status)
        log_quality_result(run, quality_result)

        if model_config["is_tree"]:
            fi_path = log_feature_importance(
                best_model,
                list(X_train.columns),
                model_name,
                target,
            )
            mlflow.log_artifact(str(fi_path))

        scatter_path = log_pred_vs_actual_plot(
            y_test, y_test_pred, model_name, target, test_mae
        )
        mlflow.log_artifact(str(scatter_path))

        if model_config["mlflow_flavor"] == "xgboost":
            mlflow.xgboost.log_model(best_model, artifact_path="model")
        else:
            mlflow.sklearn.log_model(
                best_model,
                artifact_path="model",
                serialization_format="pickle",
            )

    print(
        f"  {model_name} | {target} | test MAE={test_mae:.4f} | "
        f"baseline={baseline_mae:.4f} | {status}"
    )

    return {
        "model_name": model_name,
        "target": target,
        "test_mae": test_mae,
        "baseline_mae": baseline_mae,
        "improvement_pct": quality_result["improvement_pct"],
        "status": status,
        "y_test_values": json.dumps(y_test.tolist()),
        "y_pred_values": json.dumps(y_test_pred.tolist()),
    }


def print_ranked_summary(results: list[dict]) -> pd.DataFrame:
    """Print and return a ranked summary table grouped by target.

    Args:
        results: List of per-run result dicts.

    Returns:
        Summary DataFrame sorted by target and test MAE.
    """
    summary_df = pd.DataFrame(results)
    display_cols = ["model_name", "target", "test_mae", "baseline_mae", "improvement_pct", "status"]
    summary_df = summary_df.sort_values(["target", "test_mae"]).reset_index(drop=True)

    print("\n" + "=" * 80)
    print("RANKED SUMMARY (sorted by test MAE within each target)")
    print("=" * 80)

    for target in summary_df["target"].unique():
        print(f"\n--- {target} ---")
        target_df = summary_df[summary_df["target"] == target][display_cols]
        print(target_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return summary_df


def run_training(smoke_test: bool = False, n_iter: int | None = None, refresh_data: bool = False) -> pd.DataFrame:
    """Execute the full training pipeline.

    Args:
        smoke_test: If True, train only Random Forest on temperature with n_iter=2.
        n_iter: Override RandomizedSearchCV iterations (defaults to 10, or 2 in smoke test).
        refresh_data: If True, re-fetch from the API instead of using cached CSVs in data/.

    Returns:
        Summary DataFrame of all training runs.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)

    client = mlflow.tracking.MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT_NAME) is None:
        client.create_experiment(EXPERIMENT_NAME, artifact_location=ARTIFACT_ROOT.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("=" * 60)
    print("Weather Bias Correction Training Pipeline")
    print("=" * 60)

    print("\n[1/4] Loading and engineering data...")
    feature_df = get_feature_data(refresh=refresh_data)

    targets = TARGET_COLUMNS
    models = get_models()
    search_iter = 2 if smoke_test else (n_iter if n_iter is not None else 10)

    if smoke_test:
        print("\nSmoke test mode: RandomForest on temperature_2m only, n_iter=2")
        targets = ["temperature_2m"]
        models = [m for m in models if m["name"] == "RandomForest"]

    print("\n[2/4] Preparing train/test splits and baselines...")
    data_splits: dict[str, dict] = {}
    baselines: dict[str, float] = {}

    for target in targets:
        X_train, X_test, y_train, y_test = get_train_test_split(
            feature_df, target, random_state=RANDOM_STATE
        )
        baseline_mae = compute_baseline_mae(y_train, y_test)
        data_splits[target] = {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        }
        baselines[target] = baseline_mae
        print(f"  {target}: baseline MAE = {baseline_mae:.4f}")

    print(f"\n[3/4] Training {len(models)} model(s) x {len(targets)} target(s)...")
    all_results: list[dict] = []

    for target in targets:
        split = data_splits[target]
        for model_config in models:
            result = train_and_log(
                model_config=model_config,
                X_train=split["X_train"],
                X_test=split["X_test"],
                y_train=split["y_train"],
                y_test=split["y_test"],
                target=target,
                baseline_mae=baselines[target],
                n_iter=search_iter,
            )
            all_results.append(result)

    print("\n[4/4] Building summary table...")
    summary_df = print_ranked_summary(all_results)

    csv_path = ARTIFACTS_DIR / "results_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    print(f"\nSaved summary CSV to {csv_path}")

    with mlflow.start_run(run_name="summary"):
        mlflow.log_artifact(str(csv_path))
        mlflow.set_tag("run_type", "summary")

    print("\nTraining pipeline completed successfully.")
    return summary_df


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the training script."""
    parser = argparse.ArgumentParser(description="Train weather bias correction models.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Fast CI smoke test: RandomForest on temperature only, n_iter=2.",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=None,
        help="Override RandomizedSearchCV n_iter (default: 10, or 2 with --smoke-test).",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Re-fetch weather data from the API instead of using cached data/*.csv files.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the training pipeline."""
    args = parse_args()
    run_training(smoke_test=args.smoke_test, n_iter=args.n_iter, refresh_data=args.refresh_data)


if __name__ == "__main__":
    main()
