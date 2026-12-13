"""Random Forest hyperparameter search with hourly chronological CV."""

from collections.abc import Mapping
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_consistent_length

from .cv import hourly_time_splits
from .model import build_model
from .training import _validate_target


DEFAULT_PARAM_DISTRIBUTIONS = {
    "n_estimators": [80, 120, 160],
    "max_depth": [12, 18, 24],
    "min_samples_leaf": [2, 5, 10],
    "min_samples_split": [2, 5, 10],
    "max_features": [0.5, 0.7, 1.0],
    "max_samples": [0.7, 0.85, None],
}


def _clipped_rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    predictions = np.asarray(y_pred, dtype=np.float64)
    if not np.isfinite(predictions).all():
        raise ValueError("Scorer predictions must contain only finite values.")
    clipped_predictions = np.clip(predictions, 0.0, None)
    return float(sqrt(mean_squared_error(y_true, clipped_predictions)))


def _distribution_values(
    value: Any,
    name: str,
) -> tuple[Any, list[Any] | None]:
    if hasattr(value, "rvs"):
        return value, None
    if isinstance(value, (str, bytes)):
        raise ValueError(f"Search values for {name!r} must be a non-empty sequence.")
    try:
        values = list(value)
    except TypeError as error:
        raise ValueError(
            f"Search values for {name!r} must be a non-empty sequence or distribution."
        ) from error
    if not values:
        raise ValueError(f"Search values for {name!r} must not be empty.")
    return values, values


def _is_disabled(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_)) and not bool(value)


def _validate_bootstrap_combinations(
    search_values: dict[str, list[Any] | None],
    model_params: Mapping[str, Any],
) -> None:
    bootstrap_values = search_values.get(
        "bootstrap",
        [model_params.get("bootstrap", True)],
    )
    max_sample_values = search_values.get(
        "max_samples",
        [model_params.get("max_samples")],
    )

    if bootstrap_values is None:
        if max_sample_values is None or any(value is not None for value in max_sample_values):
            raise ValueError(
                "Cannot guarantee max_samples compatibility with sampled bootstrap values."
            )
        return
    if max_sample_values is None:
        if any(_is_disabled(value) for value in bootstrap_values):
            raise ValueError(
                "A bootstrap=False candidate cannot be combined with sampled max_samples."
            )
        return
    if any(
        _is_disabled(bootstrap) and max_samples is not None
        for bootstrap in bootstrap_values
        for max_samples in max_sample_values
    ):
        raise ValueError("max_samples requires bootstrap=True.")


def _validate_cv_splits(
    cv_splits: Any,
    timestamps: Any,
    n_samples: int,
    *,
    n_splits: int,
    gap_hours: int,
    manifest_hours: Any,
    train_manifest: Any,
) -> list[tuple[np.ndarray, np.ndarray]]:
    canonical = hourly_time_splits(
        timestamps,
        manifest_hours=manifest_hours,
        train_manifest=train_manifest,
        n_splits=n_splits,
        gap_hours=gap_hours,
    )
    if isinstance(cv_splits, (str, bytes, Mapping)):
        raise ValueError("cv_splits must be a sequence of train/validation index pairs.")
    try:
        supplied_folds = list(cv_splits)
    except TypeError as error:
        raise ValueError(
            "cv_splits must be a sequence of train/validation index pairs."
        ) from error
    if len(supplied_folds) != n_splits:
        raise ValueError("cv_splits must contain exactly n_splits folds.")

    times = pd.DatetimeIndex(pd.to_datetime(timestamps, errors="raise"))
    validated = []
    for fold_number, fold in enumerate(supplied_folds, start=1):
        if not isinstance(fold, (tuple, list)) or len(fold) != 2:
            raise ValueError(f"CV fold {fold_number} must contain two index arrays.")
        partitions = []
        for partition_name, values in zip(
            ("train", "validation"), fold, strict=True
        ):
            if isinstance(values, (str, bytes)):
                raise ValueError(
                    f"CV fold {fold_number} {partition_name} indices must be integers."
                )
            try:
                indices_list = list(values)
            except TypeError as error:
                raise ValueError(
                    f"CV fold {fold_number} {partition_name} indices must be a sequence."
                ) from error
            if not indices_list:
                raise ValueError(f"CV fold {fold_number} has an empty partition.")
            if any(
                isinstance(index, (bool, np.bool_))
                or not isinstance(index, (int, np.integer))
                for index in indices_list
            ):
                raise ValueError(
                    f"CV fold {fold_number} {partition_name} indices must be integers."
                )
            try:
                indices = np.asarray(indices_list, dtype=np.int64)
            except (OverflowError, ValueError) as error:
                raise ValueError(
                    f"CV fold {fold_number} {partition_name} indices are invalid."
                ) from error
            if (indices < 0).any() or (indices >= n_samples).any():
                raise ValueError(
                    f"CV fold {fold_number} {partition_name} index is out of range."
                )
            if np.unique(indices).size != indices.size:
                raise ValueError(
                    f"CV fold {fold_number} {partition_name} indices must be unique."
                )
            if (np.diff(indices) < 0).any():
                raise ValueError(
                    f"CV fold {fold_number} {partition_name} indices must be ordered."
                )
            partitions.append(indices)

        train_indices, validation_indices = partitions
        if np.intersect1d(train_indices, validation_indices).size:
            raise ValueError(f"CV fold {fold_number} train/validation indices overlap.")
        train_times = times.take(train_indices)
        validation_times = times.take(validation_indices)
        if np.intersect1d(train_times.asi8, validation_times.asi8).size:
            raise ValueError(
                f"CV fold {fold_number} splits rows from the same hour."
            )
        if train_times.max() >= validation_times.min():
            raise ValueError(f"CV fold {fold_number} is not chronological.")
        if train_times.max() >= (
            validation_times.min() - pd.Timedelta(int(gap_hours), unit="h")
        ):
            raise ValueError(f"CV fold {fold_number} does not honor gap_hours.")
        validated.append((train_indices, validation_indices))

    if manifest_hours is not None or train_manifest is not None:
        for fold_number, (provided, expected) in enumerate(
            zip(validated, canonical, strict=True), start=1
        ):
            if not all(
                np.array_equal(provided_part, expected_part)
                for provided_part, expected_part in zip(
                    provided, expected, strict=True
                )
            ):
                raise ValueError(
                    f"CV fold {fold_number} differs from the full-manifest protocol."
                )
    return validated


def tune_model(
    X_train: ArrayLike,
    y_train: ArrayLike,
    timestamps: Any,
    *,
    manifest_hours: Any = None,
    train_manifest: Any = None,
    preprocessor: BaseEstimator | None = None,
    model_params: Mapping[str, Any] | None = None,
    param_distributions: Mapping[str, Any] | None = None,
    n_iter: int = 8,
    n_splits: int = 3,
    gap_hours: int = 0,
    cv_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    random_state: int = 42,
    n_jobs: int = 1,
    verbose: int = 0,
) -> RandomizedSearchCV:
    """Search Random Forest parameters using only chronological training folds."""
    if model_params is None:
        fixed_model_params: dict[str, Any] = {}
    elif isinstance(model_params, Mapping):
        fixed_model_params = dict(model_params)
    else:
        raise TypeError("model_params must be a mapping or None.")

    if (
        "random_state" in fixed_model_params
        and fixed_model_params["random_state"] != random_state
    ):
        raise ValueError("model_params random_state must match random_state.")
    if "n_jobs" in fixed_model_params and fixed_model_params["n_jobs"] != 1:
        raise ValueError("The Random Forest estimator must use n_jobs=1.")
    fixed_model_params["random_state"] = random_state
    fixed_model_params["n_jobs"] = 1
    estimator = build_model(**fixed_model_params)

    y_target = _validate_target(y_train, "y_train", min_samples=1)
    check_consistent_length(X_train, y_target, timestamps)
    if cv_splits is None:
        cv = hourly_time_splits(
            timestamps,
            manifest_hours=manifest_hours,
            train_manifest=train_manifest,
            n_splits=n_splits,
            gap_hours=gap_hours,
        )
    else:
        cv = _validate_cv_splits(
            cv_splits,
            timestamps,
            len(X_train),
            n_splits=n_splits,
            gap_hours=gap_hours,
            manifest_hours=manifest_hours,
            train_manifest=train_manifest,
        )

    if param_distributions is None:
        requested_space: Mapping[str, Any] = DEFAULT_PARAM_DISTRIBUTIONS
    elif isinstance(param_distributions, Mapping):
        requested_space = param_distributions
    else:
        raise TypeError("param_distributions must be a mapping or None.")
    if not requested_space:
        raise ValueError("param_distributions must not be empty.")

    allowed_parameters = estimator.get_params().keys()
    forbidden = {"random_state", "n_jobs"}
    unknown = set(requested_space) - allowed_parameters
    if unknown:
        raise ValueError(
            "Unknown Random Forest search parameters: "
            f"{', '.join(sorted(map(str, unknown)))}."
        )
    if forbidden.intersection(requested_space):
        raise ValueError("random_state and n_jobs cannot be search parameters.")

    search_space: dict[str, Any] = {}
    search_values: dict[str, list[Any] | None] = {}
    for name, value in requested_space.items():
        normalized_value, known_values = _distribution_values(value, name)
        search_space[f"model__{name}"] = normalized_value
        search_values[name] = known_values
    _validate_bootstrap_combinations(search_values, fixed_model_params)

    pipeline = Pipeline(
        [
            (
                "preprocessor",
                "passthrough" if preprocessor is None else clone(preprocessor),
            ),
            ("model", estimator),
        ]
    )
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=search_space,
        n_iter=n_iter,
        scoring=make_scorer(_clipped_rmse, greater_is_better=False),
        cv=cv,
        refit=True,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
        error_score="raise",
        return_train_score=False,
        pre_dispatch="n_jobs",
    )
    return search.fit(X_train, y_target)
