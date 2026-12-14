"""Export and reload fitted Random Forest experiments."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from air_quality.features.fold_preprocessor import FoldPreprocessor
from air_quality.models.random_forest.data_integration import feature_order_hash

_PREPROCESSOR_MODULE = "air_quality.features.fold_preprocessor.FoldPreprocessor"

_RUN_ID = re.compile(r"random_forest_(S1|S2)_[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_METRIC_NAMES = {
    "rmse",
    "mae",
    "mse",
    "r2",
    "training_seconds",
    "prediction_seconds",
}


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported JSON metadata value: {type(value).__name__}")


def _json_text(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        _json_value(payload),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ) + "\n"


def _number(value: Any, name: str, *, minimum: float | None = None) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (Real, np.integer, np.floating))
        or not np.isfinite(float(value))
        or (minimum is not None and float(value) < minimum)
    ):
        raise ValueError(f"{name} must be a finite valid number.")
    return float(value)


def _validate_pipeline(pipeline: Any, metadata: Mapping[str, Any] | None = None) -> None:
    if not isinstance(pipeline, Pipeline):
        raise TypeError("The saved estimator must be an sklearn Pipeline.")
    if [name for name, _ in pipeline.steps] != ["preprocessor", "model"]:
        raise ValueError("Pipeline steps must be named preprocessor and model.")
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    if not isinstance(preprocessor, FoldPreprocessor):
        raise TypeError("Pipeline preprocessor must be the shared FoldPreprocessor.")
    if not isinstance(model, RandomForestRegressor):
        raise TypeError("Pipeline model must be a RandomForestRegressor.")
    check_is_fitted(preprocessor)
    check_is_fitted(model)

    if metadata is not None:
        features = metadata.get("feature_order")
        if not isinstance(features, list) or list(preprocessor.feature_list) != features:
            raise ValueError("Pipeline preprocessor features differ from experiment metadata.")
        if feature_order_hash(features) != metadata.get("feature_order_sha256"):
            raise ValueError("Metadata feature-order hash does not match its feature list.")
        if metadata.get("scale") is not preprocessor.scale:
            raise ValueError("Pipeline scaling setting differs from experiment metadata.")
        if metadata.get("model_name") != "RandomForestRegressor":
            raise ValueError("Experiment metadata does not describe a RandomForestRegressor.")
        if metadata.get("preprocessor_module") != _PREPROCESSOR_MODULE:
            raise ValueError("Experiment metadata does not identify the shared FoldPreprocessor.")
        recorded_params = metadata.get("model_params")
        if not isinstance(recorded_params, Mapping):
            raise ValueError("Experiment metadata must include model parameters.")
        if _json_value(model.get_params()) != _json_value(recorded_params):
            raise ValueError("Model parameters differ from experiment metadata.")
        names = [str(name) for name in preprocessor.get_feature_names_out()]
        recorded_names = metadata.get("transformed_feature_names")
        if recorded_names is not None and recorded_names != names:
            raise ValueError("Transformed feature names differ from the fitted preprocessor.")


def _validate_run_id(run_id: str, scenario: str) -> None:
    match = _RUN_ID.fullmatch(run_id) if isinstance(run_id, str) else None
    if match is None:
        raise ValueError(
            "run_id must use a safe form such as random_forest_S1_baseline_v1."
        )
    if match.group(1) != scenario:
        raise ValueError("run_id scenario must match experiment metadata.")


def _validate_result(result: Mapping[str, Any], run_id: str) -> tuple[
    dict[str, Any],
    pd.DataFrame,
    dict[str, float],
    pd.DataFrame | None,
]:
    if not isinstance(result, Mapping):
        raise TypeError("Experiment result must be a mapping.")
    required = {"model", "predictions", "y_true", "validation_keys", "metrics", "metadata"}
    missing = required - set(result)
    if missing:
        raise ValueError(f"Experiment result is missing: {', '.join(sorted(missing))}.")

    metadata_value = result["metadata"]
    if not isinstance(metadata_value, Mapping):
        raise ValueError("Experiment metadata must be a mapping.")
    metadata = dict(metadata_value)
    scenario = metadata.get("scenario")
    _validate_run_id(run_id, scenario)
    if metadata.get("run_id", run_id) != run_id:
        raise ValueError("Experiment metadata run_id differs from the requested output name.")
    mode = metadata.get("mode")
    if mode not in ("baseline", "tuning"):
        raise ValueError("Experiment mode must be baseline or tuning.")
    if not isinstance(metadata.get("data_version"), str) or not metadata["data_version"]:
        raise ValueError("Experiment metadata must include a data version.")
    for field in ("git_commit", "fold_preprocessor_sha256"):
        if not isinstance(metadata.get(field), str) or not metadata[field]:
            raise ValueError(f"Experiment metadata must include {field}.")
    if not re.fullmatch(r"[0-9a-f]{40,64}", metadata["git_commit"]):
        raise ValueError("git_commit must be a full hexadecimal Git commit identifier.")
    if not re.fullmatch(r"[0-9a-f]{64}", metadata["fold_preprocessor_sha256"]):
        raise ValueError("fold_preprocessor_sha256 must be a SHA-256 hex digest.")
    if "feature_order_sha256" not in metadata:
        raise ValueError("Experiment metadata must include feature_order_sha256.")
    if not isinstance(metadata.get("random_state"), int) or isinstance(metadata["random_state"], bool):
        raise ValueError("Experiment metadata must include a valid random_state.")
    model_params = metadata.get("model_params")
    if not isinstance(model_params, Mapping):
        raise ValueError("Experiment metadata must include model parameters.")
    if model_params.get("random_state") != metadata["random_state"]:
        raise ValueError("Model random_state differs from experiment metadata.")
    if model_params.get("n_jobs") != 1:
        raise ValueError("Random Forest model n_jobs must be 1.")
    if "versions" not in metadata or not isinstance(metadata["versions"], Mapping):
        raise ValueError("Experiment metadata must include dependency versions.")

    pipeline = result["model"]
    _validate_pipeline(pipeline, metadata)

    metrics_value = result["metrics"]
    if not isinstance(metrics_value, Mapping) or set(metrics_value) != _METRIC_NAMES:
        raise ValueError("Validation metrics must contain the six runner metrics.")
    metrics = {
        name: _number(
            value,
            name,
            minimum=None if name == "r2" else 0.0,
        )
        for name, value in metrics_value.items()
    }

    keys = result["validation_keys"]
    if not isinstance(keys, pd.DataFrame) or not {"station", "datetime"}.issubset(keys.columns):
        raise ValueError("validation_keys must contain station and datetime columns.")
    truth = np.asarray(result["y_true"], dtype=np.float64)
    predictions = np.asarray(result["predictions"], dtype=np.float64)
    if truth.ndim != 1 or predictions.ndim != 1:
        raise ValueError("Validation targets and predictions must be one-dimensional.")
    if len(keys) == 0 or not (len(keys) == len(truth) == len(predictions)):
        raise ValueError("Validation keys, targets, and predictions must have equal non-zero lengths.")
    if metadata.get("validation_rows") != len(keys):
        raise ValueError("Validation row count differs from experiment metadata.")
    if not np.isfinite(truth).all() or not np.isfinite(predictions).all():
        raise ValueError("Validation targets and predictions must be finite.")
    if np.any(truth < 0.0) or np.any(predictions < 0.0):
        raise ValueError("Validation PM2.5 targets and clipped predictions cannot be negative.")

    frame = keys.loc[:, ["station", "datetime"]].copy()
    if frame.isna().any().any():
        raise ValueError("Validation station and datetime values cannot be missing.")
    if not frame["station"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError("Validation station keys must be non-empty strings.")
    try:
        timestamps = pd.to_datetime(frame["datetime"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Validation datetime keys must be valid timestamps.") from error
    if timestamps.isna().any():
        raise ValueError("Validation datetime keys cannot be missing.")
    frame["timestamp"] = timestamps
    frame = frame.drop(columns="datetime").reset_index(drop=True)
    if frame.duplicated(["station", "timestamp"]).any():
        raise ValueError("Validation station-timestamp keys must be unique.")
    frame["y_true"] = truth
    frame["y_pred"] = predictions

    search = result.get("search")
    cv_results = None
    timings = metadata.get("timings")
    if not isinstance(timings, Mapping):
        raise ValueError("Experiment metadata must include timings.")
    for name in ("training_seconds", "prediction_seconds"):
        if name not in timings or _number(timings[name], name, minimum=0.0) != metrics[name]:
            raise ValueError(f"Metadata {name} must match the returned validation metrics.")

    if mode == "baseline":
        if search is not None or result.get("cv_results") is not None:
            raise ValueError("Baseline results must not include hyperparameter search output.")
        if timings.get("search_seconds") is not None:
            raise ValueError("Baseline results cannot include a search duration.")
    else:
        from sklearn.model_selection import RandomizedSearchCV

        if not isinstance(search, RandomizedSearchCV):
            raise ValueError("Tuning results must include the fitted RandomizedSearchCV.")
        if pipeline is not search.best_estimator_:
            raise ValueError("Tuning pipeline must be search.best_estimator_.")
        cv_results = result.get("cv_results")
        if not isinstance(cv_results, Mapping) or set(cv_results) != set(search.cv_results_):
            raise ValueError("Tuning results must preserve the fitted search cv_results_.")
        search_seconds = _number(timings.get("search_seconds"), "search_seconds", minimum=0.0)
        cv_rmse = _number(metadata.get("cv_rmse"), "cv_rmse", minimum=0.0)
        if cv_rmse != float(-search.best_score_):
            raise ValueError("Metadata CV RMSE differs from the fitted search score.")
        if _json_value(metadata.get("best_params")) != _json_value(search.best_params_):
            raise ValueError("Metadata best parameters differ from the fitted search.")
        cv_metadata = metadata.get("cv")
        if (
            not isinstance(cv_metadata, Mapping)
            or cv_metadata.get("n_splits") != len(search.cv)
            or cv_metadata.get("cv_rmse") != cv_rmse
            or not isinstance(cv_metadata.get("folds"), list)
            or len(cv_metadata["folds"]) != len(search.cv)
        ):
            raise ValueError("CV parameters and fold boundaries must match the fitted search.")
        metadata["timings"] = dict(timings)
        metadata["timings"]["search_seconds"] = search_seconds
        if not pd.DataFrame(cv_results).equals(pd.DataFrame(search.cv_results_)):
            raise ValueError("Returned cv_results differ from the fitted RandomizedSearchCV.")

    metadata["run_id"] = run_id
    metadata["n_samples"] = len(frame)
    metadata["validation_metrics"] = metrics
    metadata["transformed_feature_names"] = [
        str(name) for name in pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]
    metadata["transformed_feature_count"] = len(metadata["transformed_feature_names"])
    metadata["negative_prediction_policy"] = "np.clip(y_pred, 0.0, None)"
    versions = dict(metadata["versions"])
    versions.setdefault("joblib", joblib.__version__)
    versions.setdefault("pyarrow", pyarrow.__version__)
    metadata["versions"] = versions
    if mode == "tuning":
        metadata["cv_scoring"] = "negative clipped RMSE; raw sklearn scores remain negative"

    _json_text(metadata)
    _json_text({
        "run_id": run_id,
        "model": metadata["model_name"],
        "scenario": scenario,
        "mode": mode,
        "split": "validation",
        "n_samples": len(frame),
        "metrics": metrics,
        "cv_rmse": metadata.get("cv_rmse"),
        "search_seconds": metadata["timings"].get("search_seconds"),
    })

    cv_frame = None
    if cv_results is not None:
        cv_frame = pd.DataFrame(cv_results)
        score_columns = [
            column for column in cv_frame.columns
            if re.fullmatch(r"(?:mean|split\d+)_test_score", str(column))
        ]
        if "params" not in cv_frame or "rank_test_score" not in cv_frame or not score_columns:
            raise ValueError("cv_results must preserve candidate parameters, ranks, and test scores.")
        for column in score_columns:
            scores = pd.to_numeric(cv_frame[column], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(scores).all():
                raise ValueError(f"{column} contains invalid search scores.")
            cv_frame[column.replace("_test_score", "_test_rmse")] = -scores
        for column in (
            "rank_test_score",
            "mean_fit_time",
            "std_fit_time",
            "mean_score_time",
            "std_score_time",
        ):
            if column in cv_frame:
                values = pd.to_numeric(cv_frame[column], errors="coerce").to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"{column} contains invalid search results.")

    return metadata, frame, metrics, cv_frame


def _ensure_new_paths(root: Path, paths: Mapping[str, Path]) -> None:
    resolved_root = root.resolve()
    for path in paths.values():
        if not path.resolve().is_relative_to(resolved_root):
            raise ValueError(f"Output path resolves outside the selected root: {path}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}")


def _publish(files: tuple[tuple[Path, Path], ...], root: Path) -> None:
    created_directories: list[Path] = []
    published: list[Path] = []
    try:
        for _, target in files:
            missing = []
            parent = target.parent
            while parent != root and not parent.exists():
                missing.append(parent)
                parent = parent.parent
            target.parent.mkdir(parents=True, exist_ok=True)
            created_directories.extend(reversed(missing))
        for staged, target in files:
            os.link(staged, target)
            published.append(target)
    except BaseException:
        for target in reversed(published):
            target.unlink(missing_ok=True)
        for directory in reversed(created_directories):
            try:
                directory.rmdir()
            except OSError:
                pass
        raise


def save_run_outputs(
    result: Mapping[str, Any],
    run_id: str,
    *,
    output_dir: str | Path = ".",
) -> dict[str, Path]:
    """Atomically save a fitted pipeline, metadata, metrics, predictions, and optional CV results."""
    root = Path(output_dir).resolve()
    metadata, predictions, metrics, cv_frame = _validate_result(result, run_id)
    artifact_dir = root / "artifacts" / run_id
    paths = {
        "artifact_directory": artifact_dir,
        "pipeline": artifact_dir / "pipeline.joblib",
        "metadata": artifact_dir / "metadata.json",
        "metrics": root / "results" / "metrics" / f"{run_id}_validation.json",
        "predictions": root / "results" / "predictions" / f"{run_id}_validation.csv",
        "cv_results": artifact_dir / "cv_results.csv",
    }
    _ensure_new_paths(root, paths)
    root.mkdir(parents=True, exist_ok=True)

    metrics_payload = {
        "run_id": run_id,
        "model": metadata["model_name"],
        "scenario": metadata["scenario"],
        "mode": metadata["mode"],
        "split": "validation",
        "n_samples": len(predictions),
        "metrics": metrics,
        "cv_rmse": metadata.get("cv_rmse"),
        "search_seconds": metadata["timings"].get("search_seconds"),
    }
    metadata_text = _json_text(metadata)
    metrics_text = _json_text(metrics_payload)
    files = [
        ("pipeline", paths["pipeline"]),
        ("metadata", paths["metadata"]),
        ("metrics", paths["metrics"]),
        ("predictions", paths["predictions"]),
    ]
    if cv_frame is not None:
        files.append(("cv_results", paths["cv_results"]))

    with TemporaryDirectory(dir=root) as staging_name:
        staging = Path(staging_name)
        staged_paths = {}
        joblib.dump(result["model"], staging / "pipeline.joblib")
        staged_paths["pipeline"] = staging / "pipeline.joblib"
        (staging / "metadata.json").write_text(metadata_text, encoding="utf-8")
        staged_paths["metadata"] = staging / "metadata.json"
        (staging / "metrics.json").write_text(metrics_text, encoding="utf-8")
        staged_paths["metrics"] = staging / "metrics.json"
        predictions.to_csv(
            staging / "predictions.csv",
            index=False,
            encoding="utf-8",
            date_format="%Y-%m-%d %H:%M:%S",
        )
        staged_paths["predictions"] = staging / "predictions.csv"
        if cv_frame is not None:
            cv_frame.to_csv(staging / "cv_results.csv", index=False, encoding="utf-8")
            staged_paths["cv_results"] = staging / "cv_results.csv"
        _publish(
            tuple((staged_paths[name], target) for name, target in files),
            root,
        )

    return {
        name: path for name, path in paths.items()
        if name != "artifact_directory"
        and (name != "cv_results" or cv_frame is not None)
    }


def load_pipeline(
    run_id: str,
    *,
    output_dir: str | Path = ".",
) -> Pipeline:
    """Load and validate a trusted, previously exported fitted pipeline."""
    match = _RUN_ID.fullmatch(run_id) if isinstance(run_id, str) else None
    if match is None:
        raise ValueError("run_id must use a safe Random Forest experiment name.")
    root = Path(output_dir).resolve()
    artifact_dir = root / "artifacts" / run_id
    pipeline_path = artifact_dir / "pipeline.joblib"
    metadata_path = artifact_dir / "metadata.json"
    for path in (pipeline_path, metadata_path):
        if not path.resolve().is_relative_to(root):
            raise ValueError("Pipeline artifact resolves outside the selected root.")
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if (
        metadata.get("scenario") != match.group(1)
        or metadata.get("run_id") != run_id
    ):
        raise ValueError("Saved metadata identifiers differ from run_id.")
    pipeline = joblib.load(pipeline_path)
    _validate_pipeline(pipeline, metadata)
    return pipeline
