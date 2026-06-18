"""Data loading and feature engineering for weather forecast bias correction."""

from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw_weather.csv"
ENGINEERED_DATA_PATH = DATA_DIR / "engineered_weather.csv"
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=40.015&longitude=-105.27"
    "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
    "&past_days=90&forecast_days=1"
)

FEATURE_COLUMNS = [
    "valid_hour",
    "wind_speed_10m",
    "precipitation",
    "temp_lag_1h",
    "temp_lag_3h",
    "humidity_lag_1h",
    "temp_rolling_6h",
    "humidity_rolling_6h",
]

TARGET_COLUMNS = ["temperature_2m", "relative_humidity_2m"]


def _ensure_data_dir() -> None:
    """Create the data directory if it does not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def save_raw_data(df: pd.DataFrame) -> Path:
    """Persist raw weather data to the local data directory.

    Args:
        df: Raw weather DataFrame.

    Returns:
        Path to the saved CSV file.
    """
    _ensure_data_dir()
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Saved raw data to {RAW_DATA_PATH}")
    return RAW_DATA_PATH


def save_engineered_data(df: pd.DataFrame) -> Path:
    """Persist feature-engineered weather data to the local data directory.

    Args:
        df: Feature-engineered DataFrame.

    Returns:
        Path to the saved CSV file.
    """
    _ensure_data_dir()
    df.to_csv(ENGINEERED_DATA_PATH, index=False)
    print(f"Saved engineered data to {ENGINEERED_DATA_PATH}")
    return ENGINEERED_DATA_PATH


def load_raw_data() -> pd.DataFrame:
    """Load previously saved raw weather data from disk.

    Returns:
        Raw weather DataFrame.

    Raises:
        FileNotFoundError: If the cached raw data file does not exist.
    """
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"No cached raw data at {RAW_DATA_PATH}. Run fetch_weather_data() first."
        )
    df = pd.read_csv(RAW_DATA_PATH, parse_dates=["time"])
    print(f"Loaded {len(df)} raw records from {RAW_DATA_PATH}")
    return df


def load_engineered_data() -> pd.DataFrame:
    """Load previously saved feature-engineered data from disk.

    Returns:
        Feature-engineered DataFrame.

    Raises:
        FileNotFoundError: If the cached engineered data file does not exist.
    """
    if not ENGINEERED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"No cached engineered data at {ENGINEERED_DATA_PATH}. "
            "Run engineer_features() first."
        )
    df = pd.read_csv(ENGINEERED_DATA_PATH, parse_dates=["time"])
    print(f"Loaded {len(df)} engineered records from {ENGINEERED_DATA_PATH}")
    return df


def get_feature_data(refresh: bool = False) -> pd.DataFrame:
    """Load feature-engineered data from cache or fetch fresh from the API.

    Args:
        refresh: If True, always fetch from the API and overwrite cached files.
            If False, load from ``data/engineered_weather.csv`` when it exists.

    Returns:
        Feature-engineered DataFrame ready for training.
    """
    if not refresh and ENGINEERED_DATA_PATH.exists():
        return load_engineered_data()

    raw_df = fetch_weather_data()
    save_raw_data(raw_df)
    feature_df = engineer_features(raw_df, save=False)
    save_engineered_data(feature_df)
    return feature_df


def fetch_weather_data() -> pd.DataFrame:
    """Fetch hourly weather data from the Open-Meteo API.

    Returns:
        Raw DataFrame with a ``time`` column and all weather variables.

    Raises:
        RuntimeError: If the API request fails or returns invalid data.
    """
    print("Fetching weather data from Open-Meteo API...")
    try:
        response = requests.get(OPEN_METEO_URL, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to fetch weather data from Open-Meteo: {exc}") from exc

    payload = response.json()
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise RuntimeError("Open-Meteo response missing expected 'hourly' data.")

    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    print(f"Fetched {len(df)} hourly records spanning {df['time'].min()} to {df['time'].max()}.")
    save_raw_data(df)
    return df


def engineer_features(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Engineer model features from raw hourly weather data.

    Args:
        df: Raw weather DataFrame from :func:`fetch_weather_data`.
        save: If True, persist the result to ``data/engineered_weather.csv``.

    Returns:
        Feature-engineered DataFrame with NaN rows removed.
    """
    print("Engineering features...")
    engineered = df.copy()
    engineered["valid_hour"] = engineered["time"].dt.hour
    engineered["temp_lag_1h"] = engineered["temperature_2m"].shift(1)
    engineered["temp_lag_3h"] = engineered["temperature_2m"].shift(3)
    engineered["humidity_lag_1h"] = engineered["relative_humidity_2m"].shift(1)
    engineered["temp_rolling_6h"] = engineered["temperature_2m"].rolling(window=6).mean()
    engineered["humidity_rolling_6h"] = engineered["relative_humidity_2m"].rolling(window=6).mean()

    before_drop = len(engineered)
    engineered = engineered.dropna().reset_index(drop=True)
    print(f"Dropped {before_drop - len(engineered)} rows with NaN; {len(engineered)} rows remain.")
    if save:
        save_engineered_data(engineered)
    return engineered


def get_train_test_split(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split feature matrix and target into train and test sets.

    Args:
        df: Feature-engineered DataFrame.
        target_col: Name of the target column.
        test_size: Fraction of data held out for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) with feature names preserved.

    Raises:
        ValueError: If the target column is missing or features are invalid.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    X = df[FEATURE_COLUMNS].copy()
    y = df[target_col].copy()
    validate_data(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    print(
        f"Train/test split for '{target_col}': "
        f"X_train={X_train.shape}, X_test={X_test.shape}"
    )
    return X_train, X_test, y_train, y_test


def validate_data(X: pd.DataFrame, y: pd.Series) -> None:
    """Validate feature matrix and target vector before training.

    Args:
        X: Feature matrix.
        y: Target vector.

    Raises:
        ValueError: If any validation check fails.
    """
    if X.empty or y.empty:
        raise ValueError("Feature matrix X and target y must not be empty.")

    if len(X) != len(y):
        raise ValueError(
            f"X and y must have the same number of rows (got {len(X)} vs {len(y)})."
        )

    if X.isna().any().any():
        nan_cols = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Feature matrix X contains NaN values in columns: {nan_cols}")

    if y.isna().any():
        raise ValueError("Target vector y contains NaN values.")


def main() -> None:
    """Run the full data pipeline end to end and print train/test shapes."""
    print("=" * 60)
    print("Data Loader Pipeline")
    print("=" * 60)

    raw_df = fetch_weather_data()
    print(f"Raw data shape: {raw_df.shape}")

    feature_df = engineer_features(raw_df)
    print(f"Engineered data shape: {feature_df.shape}")

    for target in TARGET_COLUMNS:
        print(f"\n--- Target: {target} ---")
        X_train, X_test, y_train, y_test = get_train_test_split(feature_df, target)
        print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
        print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")

    print("\nData loader pipeline completed successfully.")


if __name__ == "__main__":
    main()
