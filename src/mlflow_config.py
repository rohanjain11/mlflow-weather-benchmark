"""Shared MLflow tracking configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
TRACKING_URI = f"sqlite:///{MLFLOW_DB}"
ARTIFACT_ROOT = PROJECT_ROOT / "mlartifacts"
