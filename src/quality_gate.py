"""Quality gate for model acceptance against a pre-ML baseline."""

from typing import Any

import mlflow


def check_quality(model_name: str, model_mae: float, baseline_mae: float) -> dict[str, Any]:
    """Evaluate whether a model beats the pre-ML baseline MAE.

    A model passes only when its test MAE is strictly lower than the baseline MAE.

    Args:
        model_name: Name of the model being evaluated.
        model_mae: Test-set mean absolute error of the model.
        baseline_mae: Test-set mean absolute error of the mean-prediction baseline.

    Returns:
        Dict with keys ``passed``, ``model_name``, ``model_mae``, ``baseline_mae``,
        ``improvement_pct``, and ``rejection_reason``.
    """
    if baseline_mae <= 0:
        raise ValueError(f"baseline_mae must be positive, got {baseline_mae}")

    improvement_pct = ((baseline_mae - model_mae) / baseline_mae) * 100.0
    passed = model_mae < baseline_mae

    rejection_reason = None
    if not passed:
        rejection_reason = (
            f"{model_name} test MAE ({model_mae:.4f}) does not beat "
            f"baseline MAE ({baseline_mae:.4f})"
        )

    return {
        "passed": passed,
        "model_name": model_name,
        "model_mae": model_mae,
        "baseline_mae": baseline_mae,
        "improvement_pct": improvement_pct,
        "rejection_reason": rejection_reason,
    }


def log_quality_result(mlflow_run, result_dict: dict[str, Any]) -> None:
    """Log quality gate outcome as MLflow tags on an active run.

    Args:
        mlflow_run: Active MLflow run object (from ``mlflow.start_run``).
        result_dict: Result dict returned by :func:`check_quality`.
    """
    _ = mlflow_run  # run context is active; tags are set on the current run
    status = "PASSED" if result_dict["passed"] else "REJECTED"
    mlflow.set_tag("quality_gate_status", status)
    mlflow.set_tag(
        "quality_gate_improvement_pct",
        f"{result_dict['improvement_pct']:.2f}",
    )
    if result_dict["rejection_reason"]:
        mlflow.set_tag("quality_gate_rejection_reason", result_dict["rejection_reason"])
