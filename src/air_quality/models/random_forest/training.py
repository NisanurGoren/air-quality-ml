"""Random Forest training and validation helpers."""

from collections.abc import Mapping
from math import sqrt
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from .model import build_model


def _validate_target(
    values: ArrayLike,
    name: str,
    *,
    min_samples: int,
) -> NDArray[np.float64]:
    target = np.asarray(values, dtype=np.float64)
    if target.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if target.size < min_samples:
        raise ValueError(f"{name} must contain at least {min_samples} samples.")
    if not np.isfinite(target).all():
        raise ValueError(f"{name} must contain only finite values.")
    if np.any(target < 0.0):
        raise ValueError(f"{name} must not contain negative values.")
    return target


def train_and_validate(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_val: ArrayLike,
    y_val: ArrayLike,
    *,
    model_params: Mapping[str, Any] | None = None,
    preprocessor: BaseEstimator | None = None,
) -> tuple[RandomForestRegressor | Pipeline, NDArray[np.float64], dict[str, float]]:
    """Fit on training data and return clipped validation predictions and metrics."""
    train_target = _validate_target(y_train, "y_train", min_samples=1)
    val_target = _validate_target(y_val, "y_val", min_samples=2)

    if len(X_train) != train_target.size:
        raise ValueError("X_train and y_train must contain the same number of samples.")
    if len(X_val) != val_target.size:
        raise ValueError("X_val and y_val must contain the same number of samples.")

    estimator = build_model(**dict(model_params or {}))
    if preprocessor is None:
        model = estimator
    else:
        model = Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                ("model", estimator),
            ]
        )

    start = perf_counter()
    model.fit(X_train, train_target)
    training_seconds = perf_counter() - start

    start = perf_counter()
    predictions = np.asarray(model.predict(X_val), dtype=np.float64)
    prediction_seconds = perf_counter() - start

    if not np.isfinite(predictions).all():
        raise ValueError("Validation predictions must contain only finite values.")
    predictions = np.clip(predictions, 0.0, None)

    mse = float(mean_squared_error(val_target, predictions))
    metrics = {
        "rmse": float(sqrt(mse)),
        "mae": float(mean_absolute_error(val_target, predictions)),
        "mse": mse,
        "r2": float(r2_score(val_target, predictions)),
        "training_seconds": float(training_seconds),
        "prediction_seconds": float(prediction_seconds),
    }
    return model, predictions, metrics
