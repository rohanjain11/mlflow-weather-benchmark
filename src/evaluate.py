"""Evaluation plots and report generation for weather bias correction models."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_CSV = ARTIFACTS_DIR / "results_summary.csv"


def plot_model_comparison(results_df: pd.DataFrame, target: str) -> Path:
    """Generate a horizontal bar chart comparing model test MAE against baseline.

    Args:
        results_df: Summary DataFrame with model results.
        target: Target variable name to filter on.

    Returns:
        Path to the saved PNG file.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    subset = results_df[results_df["target"] == target].copy()
    if subset.empty:
        raise ValueError(f"No results found for target '{target}'.")

    subset = subset.sort_values("test_mae", ascending=True)
    baseline_mae = subset["baseline_mae"].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(subset["model_name"], subset["test_mae"], color="steelblue", label="Model MAE")
    ax.axvline(baseline_mae, color="crimson", linestyle="--", linewidth=2, label=f"Baseline ({baseline_mae:.3f})")

    for bar, status in zip(bars, subset["status"]):
        color = "green" if status == "PASSED" else "red"
        ax.text(
            bar.get_width() + 0.01 * baseline_mae,
            bar.get_y() + bar.get_height() / 2,
            status,
            va="center",
            fontsize=9,
            color=color,
        )

    ax.set_title(f"Model Comparison — {target}")
    ax.set_xlabel("Test MAE")
    ax.set_ylabel("Model")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_path = ARTIFACTS_DIR / f"comparison_{target}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison plot: {output_path}")
    return output_path


def plot_predicted_vs_actual(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    target: str,
) -> Path:
    """Generate a scatter plot of predicted vs actual values with a 1:1 reference line.

    Args:
        y_test: Ground-truth test targets.
        y_pred: Model predictions on the test set.
        model_name: Name of the model.
        target: Target variable name.

    Returns:
        Path to the saved PNG file.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mae = float(np.mean(np.abs(y_test - y_pred)))

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.5, edgecolors="none", s=20)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="1:1 line")

    ax.set_title(f"Predicted vs Actual — {model_name} ({target})")
    ax.set_xlabel(f"Actual {target}")
    ax.set_ylabel(f"Predicted {target}")
    ax.annotate(f"MAE = {mae:.3f}", xy=(0.05, 0.95), xycoords="axes fraction", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    safe_name = model_name.replace(" ", "_")
    output_path = ARTIFACTS_DIR / f"pred_vs_actual_{safe_name}_{target}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved predicted vs actual plot: {output_path}")
    return output_path


def generate_full_report(results_df: pd.DataFrame | None = None) -> list[Path]:
    """Generate comparison and per-model plots for all targets and models.

    Args:
        results_df: Optional results DataFrame. Loads from CSV if not provided.

    Returns:
        List of paths to all generated plot files.
    """
    if results_df is None:
        if not RESULTS_CSV.exists():
            raise FileNotFoundError(
                f"Results file not found at {RESULTS_CSV}. Run train.py first."
            )
        results_df = pd.read_csv(RESULTS_CSV)

    print("Generating full evaluation report...")
    generated_paths: list[Path] = []

    targets = results_df["target"].unique()
    for target in targets:
        generated_paths.append(plot_model_comparison(results_df, target))

    for _, row in results_df.iterrows():
        y_test = np.array(json.loads(row["y_test_values"]))
        y_pred = np.array(json.loads(row["y_pred_values"]))
        path = plot_predicted_vs_actual(
            y_test,
            y_pred,
            row["model_name"],
            row["target"],
        )
        generated_paths.append(path)

    print(f"\nGenerated {len(generated_paths)} plot files:")
    for path in generated_paths:
        print(f"  {path}")

    return generated_paths


def main() -> None:
    """Entry point for generating evaluation artifacts from saved results."""
    generate_full_report()


if __name__ == "__main__":
    main()
