"""Model definitions and hyperparameter search spaces."""

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

RANDOM_STATE = 42
N_ITER = 10
CV_FOLDS = 3


def get_models() -> list[dict]:
    """Return model configurations for RandomizedSearchCV.

    Returns:
        List of dicts with keys ``name``, ``model``, ``param_grid``, and ``is_tree``.
    """
    return [
        {
            "name": "RandomForest",
            "model": RandomForestRegressor(random_state=RANDOM_STATE),
            "param_grid": {
                "n_estimators": [100, 200, 300],
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [2, 5, 10],
            },
            "is_tree": True,
            "mlflow_flavor": "sklearn",
        },
        {
            "name": "GradientBoosting",
            "model": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "param_grid": {
                "n_estimators": [100, 200],
                "learning_rate": [0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
            },
            "is_tree": True,
            "mlflow_flavor": "sklearn",
        },
        {
            "name": "XGBoost",
            "model": XGBRegressor(
                random_state=RANDOM_STATE,
                objective="reg:squarederror",
                n_jobs=-1,
            ),
            "param_grid": {
                "n_estimators": [100, 200, 300],
                "max_depth": [3, 6, 9],
                "learning_rate": [0.05, 0.1, 0.2],
                "subsample": [0.8, 1.0],
            },
            "is_tree": True,
            "mlflow_flavor": "xgboost",
        },
        {
            "name": "MLP",
            "model": MLPRegressor(random_state=RANDOM_STATE, max_iter=500),
            "param_grid": {
                "hidden_layer_sizes": [(64, 32), (128, 64), (64, 64, 32)],
                "alpha": [0.0001, 0.001, 0.01],
            },
            "is_tree": False,
            "mlflow_flavor": "sklearn",
        },
        {
            "name": "SVR",
            "model": SVR(kernel="rbf"),
            "param_grid": {
                "C": [0.1, 1, 10, 100],
                "epsilon": [0.01, 0.1, 0.5],
            },
            "is_tree": False,
            "mlflow_flavor": "sklearn",
        },
    ]


def build_search(model_config: dict, n_iter: int = N_ITER) -> RandomizedSearchCV:
    """Wrap a model config in a RandomizedSearchCV estimator.

    Args:
        model_config: Dict returned by :func:`get_models`.
        n_iter: Number of hyperparameter combinations to sample.

    Returns:
        Configured RandomizedSearchCV instance.
    """
    return RandomizedSearchCV(
        estimator=model_config["model"],
        param_distributions=model_config["param_grid"],
        n_iter=n_iter,
        cv=CV_FOLDS,
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
