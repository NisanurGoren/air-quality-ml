"""Dry-run and controlled Random Forest validation runner."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from air_quality.features.fold_preprocessor import FoldPreprocessor
from air_quality.models.random_forest.data_integration import (
    DATA_VERSION,
    RandomForestDataBundle,
    feature_order_hash,
    load_random_forest_data,
    preprocessing_metadata,
    validate_cv_splits,
)
from air_quality.models.random_forest.exports import (
    _ensure_new_paths,
    _validate_run_id,
    save_run_outputs,
)
from air_quality.models.random_forest.model import build_model
from air_quality.models.random_forest.training import (
    _validate_target,
    train_and_validate,
)
from air_quality.models.random_forest.tuning import (
    DEFAULT_PARAM_DISTRIBUTIONS,
    tune_model,
)


DEFAULT_DATA_DIR = "artifacts/s1_s2_modeling/02_preprocessed_data"
TRAINING_BLOCK_MESSAGE = (
    "Gerçek model eğitimi ve tuning ekip kararları kesinleşene kadar kapalıdır. "
    "Veri ve plan doğrulaması için --dry-run kullanın."
)


def _dependency_versions() -> dict[str, str | None]:
    packages = ["numpy", "pandas", "scikit-learn", "joblib", "pyarrow"]
    versions = {
        "python": platform.python_version(),
        "numpy": None,
        "pandas": None,
        "scikit_learn": None,
    }
    for package in packages:
        try:
            value = version(package)
        except PackageNotFoundError:
            value = None
        key = "scikit_learn" if package == "scikit-learn" else package
        versions[key] = value
    return versions


def _validate_options(
    n_iter: int,
    n_splits: int,
    gap_hours: int,
    n_jobs: int,
    random_state: int,
    verbose: int,
) -> None:
    for name, value in (
        ("n_iter", n_iter),
        ("n_splits", n_splits),
        ("gap_hours", gap_hours),
        ("n_jobs", n_jobs),
        ("random_state", random_state),
        ("verbose", verbose),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} bir tam sayı olmalı.")
    if n_iter < 1:
        raise ValueError("n_iter en az 1 olmalı.")
    if n_splits < 2:
        raise ValueError("n_splits en az 2 olmalı.")
    if gap_hours < 0:
        raise ValueError("gap_hours negatif olamaz.")
    if n_jobs < 1:
        raise ValueError("n_jobs en az 1 olmalı.")
    if not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state 0 ile 2**32-1 arasında olmalı.")
    if verbose < 0:
        raise ValueError("verbose negatif olamaz.")


def _validate_mode_parallelism(mode: str, n_jobs: int) -> None:
    if mode == "baseline" and n_jobs != 1:
        raise ValueError(
            "Baseline mode supports only --n-jobs=1; use tune mode for parallel search."
        )


def _json_search_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _json_search_value(value.item())
    if isinstance(value, dict):
        return {str(key): _json_search_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [_json_search_value(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_search_value(item) for item in value]
    if (
        value is None
        or isinstance(value, (str, bool, int, float))
    ):
        return value
    if hasattr(value, "dist") and hasattr(value, "args") and hasattr(value, "kwds"):
        return {
            "distribution": value.dist.name,
            "args": _json_search_value(value.args),
            "kwargs": _json_search_value(value.kwds),
        }
    if hasattr(value, "rvs"):
        return {
            "distribution": (
                f"{type(value).__module__}.{type(value).__qualname__}"
            ),
            "repr": repr(value),
        }
    raise TypeError(
        f"Search parameter value is not JSON serializable: {type(value).__name__}."
    )


def _search_metadata(search: RandomizedSearchCV) -> dict[str, Any]:
    candidates = len(search.cv_results_["params"])
    cv_splits = len(search.cv)
    estimator = search.estimator.named_steps["model"]
    return {
        "algorithm": "sklearn.model_selection.RandomizedSearchCV",
        "param_distributions": _json_search_value(search.param_distributions),
        "n_iter_requested": search.n_iter,
        "n_candidates_evaluated": candidates,
        "cv_splits": cv_splits,
        "cv_fit_count": candidates * cv_splits,
        "refit_count": int(bool(search.refit)),
        "random_state": search.random_state,
        "n_jobs": search.n_jobs,
        "model_n_jobs": estimator.n_jobs,
        "optimization_metric": "negative clipped RMSE",
        "best_params": _json_search_value(search.best_params_),
        "best_cv_rmse": float(-search.best_score_),
    }


def _planned_search_metadata(
    param_distributions: dict[str, Any],
    *,
    n_iter: int,
    n_splits: int,
    n_jobs: int,
    random_state: int,
) -> dict[str, Any]:
    effective_space = {
        f"model__{name}": _json_search_value(values)
        for name, values in param_distributions.items()
    }
    finite_candidates = 1
    for values in param_distributions.values():
        if hasattr(values, "rvs"):
            finite_candidates = n_iter
            break
        finite_candidates *= len(values)
    candidates = min(n_iter, finite_candidates)
    return {
        "algorithm": "sklearn.model_selection.RandomizedSearchCV",
        "param_distributions": effective_space,
        "n_iter_requested": n_iter,
        "n_candidates_evaluated": candidates,
        "cv_splits": n_splits,
        "cv_fit_count": candidates * n_splits,
        "refit_count": 1,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "model_n_jobs": 1,
        "optimization_metric": "negative clipped RMSE",
    }


def _validate_bundle_pair(
    train: RandomForestDataBundle,
    validation: RandomForestDataBundle,
    scenario: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if scenario not in ("S1", "S2"):
        raise ValueError("Yalnızca S1/S2 senaryoları desteklenir.")
    if not isinstance(train, RandomForestDataBundle) or not isinstance(
        validation, RandomForestDataBundle
    ):
        raise TypeError("Train ve validation RandomForestDataBundle olmalı.")
    if train.manifest != validation.manifest:
        raise ValueError("Train ve validation farklı veri sözleşmelerine ait.")
    manifest = train.manifest
    if manifest.get("data_version") != DATA_VERSION:
        raise ValueError("Beklenmeyen veri sürümü.")

    prefix = scenario.lower()
    features = list(manifest[f"{prefix}_pretransform_feature_order"])
    expected_hash = manifest[f"{prefix}_feature_order_sha256"]
    if feature_order_hash(features) != expected_hash:
        raise ValueError("Manifest özellik sırası hash değeri uyuşmuyor.")
    forbidden = {"PM2.5", "target_observed", "quality_flags"}
    if forbidden.intersection(features):
        raise ValueError("Hedef ve kalite sütunları model girdisi olamaz.")
    for bundle, split in ((train, "train"), (validation, "validation")):
        if bundle.X.columns.tolist() != features:
            raise ValueError(f"{split} özellik sırası senaryo manifestiyle uyuşmuyor.")
        if not isinstance(bundle.preprocessor, FoldPreprocessor):
            raise TypeError(f"{split} ortak FoldPreprocessor kullanmalı.")
        if list(bundle.preprocessor.feature_list) != features or bundle.preprocessor.scale:
            raise ValueError(f"{split} preprocessor sözleşmesi uyuşmuyor.")
        if len(bundle.X) != len(bundle.y) or len(bundle.X) != len(bundle.keys):
            raise ValueError(f"{split} X/y/keys satır sayıları uyuşmuyor.")
        if len(bundle.timestamps) != len(bundle.keys):
            raise ValueError(f"{split} timestamp sayısı keys ile uyuşmuyor.")
        key_times = pd.DatetimeIndex(pd.to_datetime(bundle.keys["datetime"], errors="raise"))
        if not key_times.equals(bundle.timestamps):
            raise ValueError(f"{split} timestamp sırası keys ile uyuşmuyor.")
        if (
            not key_times.is_monotonic_increasing
            or key_times.hasnans
            or key_times.tz is not None
            or not key_times.equals(key_times.floor("h"))
        ):
            raise ValueError(f"{split} timestamp'leri geçerli ve sıralı olmalı.")
        if "station" not in bundle.keys or pd.MultiIndex.from_arrays(
            [bundle.keys["station"], key_times]
        ).has_duplicates:
            raise ValueError(f"{split} istasyon-saat anahtarları benzersiz olmalı.")
        if "split" in bundle.keys and not bundle.keys["split"].eq(split).all():
            raise ValueError(f"{split} keys yanlış split etiketi içeriyor.")
    if train.train_manifest_hours is not None and (
        train.train_manifest_hours.hasnans
        or train.train_manifest_hours.tz is not None
        or not train.train_manifest_hours.equals(
            train.train_manifest_hours.floor("h")
        )
    ):
        raise ValueError("Eğitim manifestosu saatleri geçerli tam saatler olmalı.")

    y_train = _validate_target(train.y, "y_train", min_samples=1)
    y_validation = _validate_target(validation.y, "y_validation", min_samples=2)
    if train.timestamps.max() >= validation.timestamps.min():
        raise ValueError("Train dönemi validation döneminden önce bitmeli.")
    return y_train, y_validation, features


def _required_train_manifest_hours(
    train: RandomForestDataBundle,
) -> pd.DatetimeIndex:
    if train.train_manifest_hours is None:
        raise ValueError(
            "Random Forest tuning requires the complete train manifest hours."
        )
    return train.train_manifest_hours


def _experiment_metadata(
    train: RandomForestDataBundle,
    validation: RandomForestDataBundle,
    scenario: str,
    mode: str,
    features: list[str],
    *,
    model_params: dict[str, Any] | None,
    cv: dict[str, Any] | None,
    run_id: str | None = None,
    random_state: int = 42,
    n_iter: int | None = None,
    n_jobs: int = 1,
    verbose: int = 0,
    source_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = source_metadata or preprocessing_metadata(scenario, train.manifest)
    payload = {
        **metadata,
        "model_name": "RandomForestRegressor",
        "scenario": scenario,
        "mode": mode,
        "feature_order": features,
        "preprocessing_feature_count": len(features),
        "train_rows": len(train.X),
        "validation_rows": len(validation.X),
        "model_params": model_params,
        "random_state": random_state,
        "n_iter": n_iter,
        "n_jobs": n_jobs,
        "verbose": verbose,
        "cv": cv,
        "versions": _dependency_versions(),
        "input_sha256": {
            "train": dict(train.source_sha256 or {}),
            "validation": dict(validation.source_sha256 or {}),
        },
        "negative_prediction_policy": "np.clip(y_pred, 0.0, None)",
    }
    if run_id is not None:
        payload["run_id"] = run_id
    return payload


def _validation_metrics(y_true: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    if predictions.ndim != 1 or len(predictions) != len(y_true):
        raise ValueError("Validation predictions must align with the target rows.")
    if not np.isfinite(predictions).all():
        raise ValueError("Validation predictions must contain only finite values.")
    clipped = np.clip(predictions, 0.0, None)
    mse = float(mean_squared_error(y_true, clipped))
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, clipped)),
        "mse": mse,
        "r2": float(r2_score(y_true, clipped)),
    }


def _result(
    model: BaseEstimator | Pipeline,
    predictions: np.ndarray,
    y_true: np.ndarray,
    validation: RandomForestDataBundle,
    metrics: dict[str, float],
    metadata: dict[str, Any],
    *,
    search: RandomizedSearchCV | None = None,
) -> dict[str, Any]:
    return {
        "model": model,
        "predictions": predictions,
        "y_true": y_true,
        "validation_keys": validation.keys.copy(),
        "metrics": metrics,
        "metadata": metadata,
        "search": search,
        "cv_results": None if search is None else search.cv_results_,
    }


def run_baseline(
    train: RandomForestDataBundle,
    validation: RandomForestDataBundle,
    scenario: str,
    *,
    model_params: dict[str, Any] | None = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    """Train on train bundle only and evaluate aligned validation rows."""
    y_train, y_validation, features = _validate_bundle_pair(train, validation, scenario)
    params = dict(model_params or {})
    if random_state is None:
        random_state = params.get("random_state", 42)
    if isinstance(random_state, bool) or not isinstance(random_state, Integral):
        raise ValueError("random_state must be an integer.")
    if "random_state" in params and params["random_state"] != random_state:
        raise ValueError("model_params random_state must match random_state.")
    if "n_jobs" in params and params["n_jobs"] != 1:
        raise ValueError("Baseline Random Forest n_jobs must be 1.")
    params["random_state"] = random_state
    params["n_jobs"] = 1
    source_metadata = preprocessing_metadata(scenario, train.manifest)
    model, predictions, metrics = train_and_validate(
        train.X,
        y_train,
        validation.X,
        y_validation,
        model_params=params,
        preprocessor=train.preprocessor,
    )
    estimator = model.named_steps["model"] if isinstance(model, Pipeline) else model
    metadata = _experiment_metadata(
        train,
        validation,
        scenario,
        "baseline",
        features,
        model_params=estimator.get_params(),
        cv=None,
        random_state=random_state,
        n_jobs=1,
        source_metadata=source_metadata,
    )
    metadata["timings"] = {
        "training_seconds": metrics["training_seconds"],
        "prediction_seconds": metrics["prediction_seconds"],
        "search_seconds": None,
    }
    return _result(
        model,
        predictions,
        y_validation,
        validation,
        metrics,
        metadata,
    )


def run_tuning(
    train: RandomForestDataBundle,
    validation: RandomForestDataBundle,
    scenario: str,
    *,
    model_params: dict[str, Any] | None = None,
    param_distributions: dict[str, Any] | None = None,
    n_iter: int = 8,
    n_splits: int = 3,
    gap_hours: int = 0,
    n_jobs: int = 1,
    random_state: int = 42,
    verbose: int = 0,
) -> dict[str, Any]:
    """Tune on chronological train folds, then evaluate the refitted best model."""
    y_train, y_validation, features = _validate_bundle_pair(train, validation, scenario)
    train_manifest_hours = _required_train_manifest_hours(train)
    cv_splits, cv_folds = validate_cv_splits(
        train.timestamps,
        n_splits=n_splits,
        gap_hours=gap_hours,
        manifest_hours=train_manifest_hours,
        return_metadata=True,
    )
    source_metadata = preprocessing_metadata(scenario, train.manifest)
    search_started = perf_counter()
    search = tune_model(
        train.X,
        y_train,
        train.timestamps,
        manifest_hours=train_manifest_hours,
        cv_splits=cv_splits,
        preprocessor=train.preprocessor,
        model_params=model_params,
        param_distributions=param_distributions,
        n_iter=n_iter,
        n_splits=n_splits,
        gap_hours=gap_hours,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    search_seconds = float(perf_counter() - search_started)
    model = search.best_estimator_
    prediction_started = perf_counter()
    predictions = np.asarray(model.predict(validation.X), dtype=np.float64)
    prediction_seconds = float(perf_counter() - prediction_started)
    metrics = _validation_metrics(y_validation, predictions)
    metrics["training_seconds"] = float(search.refit_time_)
    metrics["prediction_seconds"] = prediction_seconds
    cv = {
        "cv_method": "TimeSeriesSplit_on_full_train_manifest",
        "manifest_axis": "train_split_manifest_datetime",
        "n_splits": n_splits,
        "gap_hours": gap_hours,
        "random_state": random_state,
        "total_manifest_hours": int(len(train_manifest_hours)),
        "behavior": "full_training_manifest_hours_mapped_to_observed_rows",
        "folds": cv_folds,
        "cv_rmse": float(-search.best_score_),
    }
    estimator = model.named_steps["model"]
    metadata = _experiment_metadata(
        train,
        validation,
        scenario,
        "tuning",
        features,
        model_params=estimator.get_params(),
        cv=cv,
        random_state=random_state,
        n_iter=n_iter,
        n_jobs=n_jobs,
        verbose=verbose,
        source_metadata=source_metadata,
    )
    metadata.update({
        "requested_model_params": dict(model_params or {}),
        "best_params": dict(search.best_params_),
        "cv_rmse": float(-search.best_score_),
        "search": _search_metadata(search),
        "n_iter": n_iter,
        "n_jobs": n_jobs,
        "timings": {
            "training_seconds": float(search.refit_time_),
            "prediction_seconds": prediction_seconds,
            "search_seconds": search_seconds,
        },
    })
    return _result(
        model,
        np.clip(predictions, 0.0, None),
        y_validation,
        validation,
        metrics,
        metadata,
        search=search,
    )


def _planned_output_paths(
    run_id: str,
    scenario: str,
    mode: str,
    output_dir: str | Path,
) -> dict[str, Path]:
    if mode not in ("baseline", "tune"):
        raise ValueError("mode must be 'baseline' or 'tune'.")
    _validate_run_id(run_id, scenario)
    root = Path(output_dir).resolve()
    if root.exists() and not root.is_dir():
        raise FileExistsError(f"Output path is not a directory: {root}")
    writable_parent = root
    while not writable_parent.exists():
        writable_parent = writable_parent.parent
    if not os.access(writable_parent, os.W_OK):
        raise PermissionError(f"Output directory is not writable: {writable_parent}")
    artifact_dir = root / "artifacts" / run_id
    paths = {
        "artifact_directory": artifact_dir,
        "pipeline": artifact_dir / "pipeline.joblib",
        "metadata": artifact_dir / "metadata.json",
        "metrics": root / "results" / "metrics" / f"{run_id}_validation.json",
        "predictions": root / "results" / "predictions" / f"{run_id}_validation.csv",
    }
    if mode == "tune":
        paths["cv_results"] = artifact_dir / "cv_results.csv"
    _ensure_new_paths(root, paths)
    return paths


def run_experiment(
    train: RandomForestDataBundle,
    validation: RandomForestDataBundle,
    scenario: str,
    mode: str,
    run_id: str,
    *,
    output_dir: str | Path = ".",
    model_params: dict[str, Any] | None = None,
    param_distributions: dict[str, Any] | None = None,
    n_iter: int = 8,
    n_splits: int = 3,
    gap_hours: int = 0,
    n_jobs: int = 1,
    random_state: int = 42,
    verbose: int = 0,
) -> dict[str, Any]:
    """Train and export one baseline or tuning experiment."""
    _validate_options(n_iter, n_splits, gap_hours, n_jobs, random_state, verbose)
    _validate_run_id(run_id, scenario)
    if mode not in ("baseline", "tune"):
        raise ValueError("mode must be 'baseline' or 'tune'.")
    _validate_mode_parallelism(mode, n_jobs)
    _planned_output_paths(run_id, scenario, mode, output_dir)
    if mode == "baseline":
        baseline_random_state = random_state
        if model_params is not None and "random_state" in model_params:
            if random_state == 42:
                baseline_random_state = model_params["random_state"]
            elif model_params["random_state"] != random_state:
                raise ValueError("model_params random_state must match random_state.")
        result = run_baseline(
            train,
            validation,
            scenario,
            model_params=model_params,
            random_state=baseline_random_state,
        )
    else:
        result = run_tuning(
            train,
            validation,
            scenario,
            model_params=model_params,
            param_distributions=param_distributions,
            n_iter=n_iter,
            n_splits=n_splits,
            gap_hours=gap_hours,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )
    result["metadata"]["run_id"] = run_id
    result["output_paths"] = save_run_outputs(
        result,
        run_id,
        output_dir=output_dir,
    )
    return result


def dry_run(
    data_dir: str,
    scenario: str,
    mode: str,
    *,
    n_iter: int = 8,
    n_splits: int = 3,
    gap_hours: int = 0,
    random_state: int = 42,
    n_jobs: int = 1,
    model_params: dict[str, Any] | None = None,
    run_id: str | None = None,
    output_dir: str | Path = ".",
    verbose: int = 0,
) -> dict[str, Any]:
    """Validate inputs and report the plan without fitting or predicting."""
    _validate_options(n_iter, n_splits, gap_hours, n_jobs, random_state, verbose)
    if mode not in ("baseline", "tune"):
        raise ValueError("mode must be 'baseline' or 'tune'.")
    _validate_mode_parallelism(mode, n_jobs)
    if run_id is not None:
        _validate_run_id(run_id, scenario)
    output_paths = None
    if run_id is not None:
        output_paths = {
            name: str(path)
            for name, path in _planned_output_paths(
                run_id,
                scenario,
                mode,
                output_dir,
            ).items()
            if name != "artifact_directory"
        }

    train = load_random_forest_data(data_dir, scenario, "train")
    validation = load_random_forest_data(data_dir, scenario, "validation")
    _, _, features = _validate_bundle_pair(train, validation, scenario)

    cv = None
    if mode == "tune":
        train_manifest_hours = _required_train_manifest_hours(train)
        if (
            model_params is not None
            and "random_state" in model_params
            and model_params["random_state"] != random_state
        ):
            raise ValueError("model_params random_state must match random_state.")
        _, cv_folds = validate_cv_splits(
            train.timestamps,
            n_splits=n_splits,
            gap_hours=gap_hours,
            manifest_hours=train_manifest_hours,
            return_metadata=True,
        )
        cv = {
            "cv_method": "TimeSeriesSplit_on_full_train_manifest",
            "manifest_axis": "train_split_manifest_datetime",
            "n_splits": n_splits,
            "gap_hours": gap_hours,
            "random_state": random_state,
            "total_manifest_hours": int(len(train_manifest_hours)),
            "behavior": "full_training_manifest_hours_mapped_to_observed_rows",
            "folds": cv_folds,
        }

    planned_model_params = dict(model_params or {})
    if "random_state" in planned_model_params and planned_model_params["random_state"] != random_state:
        raise ValueError("model_params random_state must match random_state.")
    if "n_jobs" in planned_model_params and planned_model_params["n_jobs"] != 1:
        raise ValueError("Random Forest n_jobs must be 1.")
    planned_model_params["random_state"] = random_state
    planned_model_params["n_jobs"] = 1
    planned_model_params = build_model(**planned_model_params).get_params()
    metadata = _experiment_metadata(
        train,
        validation,
        scenario,
        mode,
        features,
        model_params=planned_model_params,
        cv=cv,
        run_id=run_id,
        random_state=random_state,
        n_iter=n_iter if mode == "tune" else None,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    search_plan = None
    if mode == "tune":
        search_plan = _planned_search_metadata(
            DEFAULT_PARAM_DISTRIBUTIONS,
            n_iter=n_iter,
            n_splits=n_splits,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        metadata["search"] = search_plan
    plan = {
        "dry_run": True,
        "training_started": False,
        "data_dir": str(data_dir),
        "run_id": run_id,
        "output_dir": str(Path(output_dir).resolve()),
        "planned_output_paths": output_paths,
        "train_rows": len(train.X),
        "validation_rows": len(validation.X),
        "pretransform_features": train.X.shape[1],
        "n_iter": n_iter if mode == "tune" else None,
        "param_distributions": (
            search_plan["param_distributions"] if search_plan is not None else None
        ),
        "n_jobs": n_jobs,
        "search": search_plan,
        "metadata": metadata,
    }
    return plan


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _split_count(value: str) -> int:
    parsed = int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("must be at least 2")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _random_state(value: str) -> int:
    parsed = int(value)
    if not 0 <= parsed <= 2**32 - 1:
        raise argparse.ArgumentTypeError("must be between 0 and 4294967295")
    return parsed


def _verbose(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _jobs(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("S1", "S2"), default="S1")
    parser.add_argument("--mode", choices=("baseline", "tune"), default="baseline")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--n-iter", type=_positive_int, default=8)
    parser.add_argument("--n-splits", type=_split_count, default=3)
    parser.add_argument("--gap-hours", type=_nonnegative_int, default=0)
    parser.add_argument("--n-jobs", type=_jobs, default=1)
    parser.add_argument("--random-state", type=_random_state, default=42)
    parser.add_argument("--verbose", type=_verbose, default=0)
    parser.add_argument("--run-id")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _validate_options(
            args.n_iter,
            args.n_splits,
            args.gap_hours,
            args.n_jobs,
            args.random_state,
            args.verbose,
        )
        if args.run_id is not None:
            _validate_run_id(args.run_id, args.scenario)
        _validate_mode_parallelism(args.mode, args.n_jobs)
        if args.dry_run:
            plan = dry_run(
                args.data_dir,
                args.scenario,
                args.mode,
                n_iter=args.n_iter,
                n_splits=args.n_splits,
                gap_hours=args.gap_hours,
                n_jobs=args.n_jobs,
                random_state=args.random_state,
                verbose=args.verbose,
                run_id=args.run_id,
                output_dir=args.output_dir,
            )
            print(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False))
            return plan
        if args.run_id is None:
            parser.error("Gerçek baseline/tune çalışması için --run-id zorunludur.")

        print(
            f"{args.scenario} / {args.mode} — run_id={args.run_id} — "
            "gerçek eğitim başlıyor.",
            flush=True,
        )
        train = load_random_forest_data(args.data_dir, args.scenario, "train")
        validation = load_random_forest_data(args.data_dir, args.scenario, "validation")
        params = {"random_state": args.random_state, "n_jobs": 1}
        result = run_experiment(
            train,
            validation,
            args.scenario,
            args.mode,
            args.run_id,
            output_dir=args.output_dir,
            model_params=params,
            n_iter=args.n_iter,
            n_splits=args.n_splits,
            gap_hours=args.gap_hours,
            n_jobs=args.n_jobs,
            random_state=args.random_state,
            verbose=args.verbose,
        )
        print(
            json.dumps(
                {
                    "run_id": args.run_id,
                    "scenario": args.scenario,
                    "mode": args.mode,
                    "metrics": result["metrics"],
                    "output_paths": {
                        name: str(path) for name, path in result["output_paths"].items()
                    },
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        return result
    except (OSError, ValueError, TypeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
