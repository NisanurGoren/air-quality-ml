"""Build validation comparisons from saved Random Forest experiment outputs."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from air_quality.models.random_forest.data_integration import (
    DATA_VERSION,
    feature_order_hash,
)


SCENARIOS = ("S1", "S2")
MODES = ("baseline", "tuned")
METRICS = ("rmse", "mae", "mse", "r2")
EXPECTED_ROWS = {"train": 288369, "validation": 61823}
EXPECTED_FEATURES = {
    "S1": {"raw": 35, "transformed": 62},
    "S2": {"raw": 73, "transformed": 100},
}
DEFAULT_OUTPUT_DIR = "results/figures/random_forest_common_validation_v1"
DEFAULT_STATION = "Aotizhongxin"
EXPECTED_SEARCH_SPACE = {
    "model__n_estimators": [80, 120, 160],
    "model__max_depth": [12, 18, 24],
    "model__min_samples_leaf": [2, 5, 10],
    "model__min_samples_split": [2, 5, 10],
    "model__max_features": [0.5, 0.7, 1.0],
    "model__max_samples": [0.7, 0.85, None],
}
EXPECTED_CV_FOLD_BOUNDARIES = (
    {
        "fold": 1,
        "train_start": "2013-03-01T00:00:00",
        "train_end": "2013-11-11T15:00:00",
        "validation_start": "2013-11-11T16:00:00",
        "validation_end": "2014-07-25T07:00:00",
        "time_axis": "training_manifest_hours",
        "manifest_train_start": "2013-03-01T00:00:00",
        "manifest_train_end": "2013-11-11T15:00:00",
        "manifest_train_hour_count": 6136,
        "manifest_validation_start": "2013-11-11T16:00:00",
        "manifest_validation_end": "2014-07-25T07:00:00",
        "manifest_validation_hour_count": 6136,
    },
    {
        "fold": 2,
        "train_start": "2013-03-01T00:00:00",
        "train_end": "2014-07-25T07:00:00",
        "validation_start": "2014-07-25T08:00:00",
        "validation_end": "2015-04-06T23:00:00",
        "time_axis": "training_manifest_hours",
        "manifest_train_start": "2013-03-01T00:00:00",
        "manifest_train_end": "2014-07-25T07:00:00",
        "manifest_train_hour_count": 12272,
        "manifest_validation_start": "2014-07-25T08:00:00",
        "manifest_validation_end": "2015-04-06T23:00:00",
        "manifest_validation_hour_count": 6136,
    },
    {
        "fold": 3,
        "train_start": "2013-03-01T00:00:00",
        "train_end": "2015-04-06T23:00:00",
        "validation_start": "2015-04-07T00:00:00",
        "validation_end": "2015-12-18T15:00:00",
        "time_axis": "training_manifest_hours",
        "manifest_train_start": "2013-03-01T00:00:00",
        "manifest_train_end": "2015-04-06T23:00:00",
        "manifest_train_hour_count": 18408,
        "manifest_validation_start": "2015-04-07T00:00:00",
        "manifest_validation_end": "2015-12-18T15:00:00",
        "manifest_validation_hour_count": 6136,
    },
)
COMMON_HASH_NAMES = {
    "train": (
        "tuning_contract_manifest.json",
        "split_manifest.csv",
        "y_train.parquet",
        "keys_train.parquet",
    ),
    "validation": (
        "tuning_contract_manifest.json",
        "split_manifest.csv",
        "y_val.parquet",
        "keys_val.parquet",
    ),
}
_RUN_IDS = {
    (scenario, mode): f"random_forest_{scenario}_common_{mode}_v1"
    for scenario in SCENARIOS
    for mode in MODES
}
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_PREPROCESSOR_PATH = (
    _PROJECT_ROOT / "src" / "air_quality" / "features" / "fold_preprocessor.py"
)


@dataclass
class ValidationInputs:
    comparison: pd.DataFrame
    predictions: dict[str, pd.DataFrame]
    metadata: dict[str, dict[str, Any]]
    cv_results: dict[str, pd.DataFrame]
    source_files: list[Path]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON input: {path.name}.") from error
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must contain an object: {path.name}.")
    return payload


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _same_number(left: Any, right: Any, name: str) -> None:
    try:
        left_number = float(left)
        right_number = float(right)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be numeric.") from error
    if not np.isfinite([left_number, right_number]).all() or not np.isclose(
        left_number, right_number, rtol=1e-10, atol=1e-10
    ):
        raise ValueError(f"{name} does not match the recorded value.")


def _feature_hash(features: list[str]) -> str:
    payload = json.dumps(features, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _valid_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _metadata_path(artifact_dir: Path, run_id: str) -> Path:
    return artifact_dir / run_id / "metadata.json"


def _validate_metadata(
    run_id: str,
    scenario: str,
    mode: str,
    metadata: dict[str, Any],
    metric_payload: dict[str, Any],
    preprocessor_hash: str,
) -> None:
    expected_mode = "tuning" if mode == "tuned" else "baseline"
    _require(metadata.get("run_id") == run_id, f"{run_id}: metadata run_id mismatch.")
    _require(metadata.get("scenario") == scenario, f"{run_id}: scenario mismatch.")
    _require(metadata.get("mode") == expected_mode, f"{run_id}: mode mismatch.")
    _require(metric_payload.get("run_id") == run_id, f"{run_id}: metrics run_id mismatch.")
    _require(metric_payload.get("scenario") == scenario, f"{run_id}: metrics scenario mismatch.")
    _require(metric_payload.get("mode") == expected_mode, f"{run_id}: metrics mode mismatch.")
    _require(metric_payload.get("split") == "validation", f"{run_id}: metrics split mismatch.")
    _require(metadata.get("data_version") == DATA_VERSION, f"{run_id}: data version mismatch.")
    _require(metadata.get("scale") is False, f"{run_id}: scale must be false.")
    _require(
        metadata.get("fold_preprocessor_sha256") == preprocessor_hash,
        f"{run_id}: FoldPreprocessor source hash mismatch.",
    )
    _require(metadata.get("random_state") == 42, f"{run_id}: random state must be 42.")
    _require(metadata.get("train_rows") == EXPECTED_ROWS["train"], f"{run_id}: train row count mismatch.")
    _require(
        metadata.get("validation_rows") == EXPECTED_ROWS["validation"],
        f"{run_id}: validation row count mismatch.",
    )
    _require(
        metadata.get("n_samples") == EXPECTED_ROWS["validation"]
        and metric_payload.get("n_samples") == EXPECTED_ROWS["validation"],
        f"{run_id}: validation sample count mismatch.",
    )
    _require(
        metric_payload.get("model") == "RandomForestRegressor",
        f"{run_id}: metrics model family mismatch.",
    )

    feature_count = EXPECTED_FEATURES[scenario]
    features = metadata.get("feature_order")
    transformed_names = metadata.get("transformed_feature_names")
    _require(
        isinstance(features, list)
        and len(features) == feature_count["raw"]
        and all(isinstance(name, str) for name in features),
        f"{run_id}: raw feature order/count mismatch.",
    )
    _require(
        metadata.get("preprocessing_feature_count") == feature_count["raw"]
        and metadata.get("transformed_feature_count") == feature_count["transformed"]
        and isinstance(transformed_names, list)
        and len(transformed_names) == feature_count["transformed"],
        f"{run_id}: transformed feature count mismatch.",
    )
    digest = _feature_hash(features)
    _require(
        digest == metadata.get("feature_order_sha256"),
        f"{run_id}: feature order hash mismatch.",
    )
    model_params = metadata.get("model_params")
    _require(
        isinstance(model_params, dict)
        and model_params.get("random_state") == 42
        and model_params.get("n_jobs") == 1,
        f"{run_id}: model random state or internal parallelism mismatch.",
    )
    source_commit = metadata.get("git_commit")
    _require(
        isinstance(source_commit, str)
        and len(source_commit) in (40, 64)
        and all(character in "0123456789abcdef" for character in source_commit.lower()),
        f"{run_id}: invalid source commit.",
    )
    hashes = metadata.get("input_sha256")
    _require(
        isinstance(hashes, dict)
        and isinstance(hashes.get("train"), dict)
        and isinstance(hashes.get("validation"), dict),
        f"{run_id}: input SHA-256 metadata is missing.",
    )
    for split in ("train", "validation"):
        _require(
            hashes[split]
            and all(_valid_sha256(value) for value in hashes[split].values()),
            f"{run_id}: invalid {split} input SHA-256 metadata.",
        )

    values = metric_payload.get("metrics")
    recorded = metadata.get("validation_metrics")
    timings = metadata.get("timings")
    _require(
        isinstance(values, dict) and isinstance(recorded, dict) and isinstance(timings, dict),
        f"{run_id}: metric metadata is incomplete.",
    )
    for key in METRICS:
        _require(key in values and key in recorded, f"{run_id}: missing {key} metric.")
    for key in ("training_seconds", "prediction_seconds"):
        _require(key in values and key in recorded, f"{run_id}: missing {key} timing.")
        _same_number(values[key], recorded[key], f"{run_id} {key}")
        _same_number(values[key], timings.get(key), f"{run_id} timing {key}")

    if mode == "baseline":
        _require(metadata.get("cv") is None, f"{run_id}: baseline must not include CV metadata.")
        _require(
            metric_payload.get("cv_rmse") is None
            and metric_payload.get("search_seconds") is None
            and timings.get("search_seconds") is None,
            f"{run_id}: baseline must not include tuning metrics.",
        )
    else:
        _validate_tuning_metadata(run_id, metadata, metric_payload)


def _validate_tuning_metadata(
    run_id: str,
    metadata: dict[str, Any],
    metric_payload: dict[str, Any],
) -> None:
    cv = metadata.get("cv")
    search = metadata.get("search")
    _require(isinstance(cv, dict), f"{run_id}: CV metadata is missing.")
    _require(isinstance(search, dict), f"{run_id}: search metadata is missing.")
    _require(
        search.get("algorithm") == "sklearn.model_selection.RandomizedSearchCV",
        f"{run_id}: unexpected search algorithm.",
    )
    _require(
        search.get("param_distributions") == EXPECTED_SEARCH_SPACE,
        f"{run_id}: effective search space mismatch.",
    )
    for key, expected in (
        ("n_iter_requested", 12),
        ("n_candidates_evaluated", 12),
        ("cv_splits", 3),
        ("cv_fit_count", 36),
        ("refit_count", 1),
        ("random_state", 42),
        ("n_jobs", 2),
        ("model_n_jobs", 1),
    ):
        _require(search.get(key) == expected, f"{run_id}: search {key} mismatch.")
    _require(
        search.get("optimization_metric") == "negative clipped RMSE",
        f"{run_id}: tuning optimization metric mismatch.",
    )
    _require(
        metadata.get("n_iter") == 12
        and metadata.get("n_jobs") == 2
        and metadata.get("random_state") == 42,
        f"{run_id}: requested search parameters mismatch.",
    )
    _require(
        cv.get("cv_method") == "TimeSeriesSplit_on_full_train_manifest"
        and cv.get("manifest_axis") == "train_split_manifest_datetime"
        and cv.get("n_splits") == 3
        and cv.get("gap_hours") == 0
        and cv.get("random_state") == 42
        and cv.get("total_manifest_hours") == 24544
        and len(cv.get("folds", [])) == 3,
        f"{run_id}: chronological train CV contract mismatch.",
    )
    for actual_fold, expected_fold in zip(cv["folds"], EXPECTED_CV_FOLD_BOUNDARIES, strict=True):
        for field, expected_value in expected_fold.items():
            _require(
                actual_fold.get(field) == expected_value,
                f"{run_id}: fold {expected_fold['fold']} {field} differs from the full train manifest protocol.",
            )
    best_params = metadata.get("best_params")
    _require(
        isinstance(best_params, dict)
        and search.get("best_params") == best_params,
        f"{run_id}: best parameter metadata mismatch.",
    )
    model_params = metadata.get("model_params")
    _require(
        isinstance(model_params, dict)
        and all(
            name.startswith("model__")
            and model_params.get(name[len("model__"):]) == value
            for name, value in best_params.items()
        ),
        f"{run_id}: fitted model parameters differ from best search parameters.",
    )
    best_cv_rmse = metadata.get("cv_rmse")
    _same_number(best_cv_rmse, cv.get("cv_rmse"), f"{run_id} CV RMSE")
    _same_number(best_cv_rmse, search.get("best_cv_rmse"), f"{run_id} best CV RMSE")
    _same_number(best_cv_rmse, metric_payload.get("cv_rmse"), f"{run_id} metrics CV RMSE")
    _same_number(
        metadata.get("timings", {}).get("search_seconds"),
        metric_payload.get("search_seconds"),
        f"{run_id} search duration",
    )


def _load_prediction(path: Path, run_id: str) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    expected_columns = ["station", "timestamp", "y_true", "y_pred"]
    _require(
        frame.columns.tolist() == expected_columns,
        f"{run_id}: prediction columns mismatch.",
    )
    _require(len(frame) == EXPECTED_ROWS["validation"], f"{run_id}: prediction row count mismatch.")
    if frame["station"].isna().any():
        raise ValueError(f"{run_id}: station key cannot be missing.")
    frame["station"] = frame["station"].astype(str)
    _require(
        frame["station"].str.strip().ne("").all(),
        f"{run_id}: station key cannot be empty.",
    )
    try:
        timestamps = pd.to_datetime(frame["timestamp"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{run_id}: invalid prediction timestamps.") from error
    _require(not timestamps.isna().any(), f"{run_id}: timestamp key cannot be missing.")
    if getattr(timestamps.dt, "tz", None) is not None:
        raise ValueError(f"{run_id}: timestamps must be timezone-naive.")
    frame["timestamp"] = timestamps
    if frame.duplicated(["station", "timestamp"]).any():
        raise ValueError(f"{run_id}: repeated station/timestamp keys.")
    try:
        values = frame[["y_true", "y_pred"]].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{run_id}: targets and predictions must be numeric.") from error
    if not np.isfinite(values).all():
        raise ValueError(f"{run_id}: targets and predictions must be finite.")
    if (values < 0.0).any():
        raise ValueError(f"{run_id}: PM2.5 targets and predictions cannot be negative.")
    frame = frame.sort_values(["station", "timestamp"], kind="mergesort").reset_index(drop=True)
    return frame


def _recomputed_metrics(frame: pd.DataFrame) -> dict[str, float]:
    truth = frame["y_true"].to_numpy(dtype=np.float64)
    predicted = frame["y_pred"].to_numpy(dtype=np.float64)
    mse = float(mean_squared_error(truth, predicted))
    result = {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(truth, predicted)),
        "mse": mse,
        "r2": float(r2_score(truth, predicted)),
    }
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Recomputed validation metrics must be finite.")
    return result


def _validate_common_hashes(metadata: dict[str, dict[str, Any]]) -> None:
    reference: dict[str, str] = {}
    for run_id, payload in metadata.items():
        for split in ("train", "validation"):
            hashes = payload["input_sha256"][split]
            for name in COMMON_HASH_NAMES[split]:
                _require(name in hashes, f"{run_id}: missing common input hash {name}.")
                key = f"{split}/{name}"
                value = hashes[name]
                if key in reference and reference[key] != value:
                    raise ValueError(f"Experiments disagree on common input hash: {key}.")
                reference[key] = value
    for scenario in SCENARIOS:
        baseline = metadata[_RUN_IDS[(scenario, "baseline")]]
        tuned = metadata[_RUN_IDS[(scenario, "tuned")]]
        _require(
            baseline["feature_order"] == tuned["feature_order"]
            and baseline["feature_order_sha256"] == tuned["feature_order_sha256"],
            f"{scenario}: baseline and tuned feature orders differ.",
        )
        _require(
            baseline["input_sha256"] == tuned["input_sha256"],
            f"{scenario}: baseline and tuned data input hashes differ.",
        )
    _require(
        metadata[_RUN_IDS[("S1", "baseline")]]["feature_order_sha256"]
        != metadata[_RUN_IDS[("S2", "baseline")]]["feature_order_sha256"],
        "S1 and S2 feature-order hashes should differ.",
    )


def _validate_cv_results(
    run_id: str,
    metadata: dict[str, Any],
    frame: pd.DataFrame,
) -> None:
    _require(len(frame) == 12, f"{run_id}: cv_results must contain 12 candidates.")
    required = {
        "params",
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_test_rmse",
        "split0_test_score",
        "split1_test_score",
        "split2_test_score",
        "split0_test_rmse",
        "split1_test_rmse",
        "split2_test_rmse",
    }
    _require(required.issubset(frame.columns), f"{run_id}: cv_results columns are incomplete.")
    numeric_columns = sorted(required - {"params"})
    numbers = frame[numeric_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numbers).all():
        raise ValueError(f"{run_id}: CV result values must be finite.")

    split_rmse = frame[
        ["split0_test_rmse", "split1_test_rmse", "split2_test_rmse"]
    ].to_numpy(dtype=float)
    if (split_rmse < 0.0).any():
        raise ValueError(f"{run_id}: fold RMSE values cannot be negative.")
    means = split_rmse.mean(axis=1)
    standard_deviations = split_rmse.std(axis=1, ddof=0)
    if not np.allclose(frame["mean_test_rmse"], means, rtol=1e-10, atol=1e-10):
        raise ValueError(f"{run_id}: mean CV RMSE does not match fold scores.")
    if not np.allclose(frame["std_test_score"], standard_deviations, rtol=1e-10, atol=1e-10):
        raise ValueError(f"{run_id}: CV standard deviation does not match fold scores.")
    if not np.allclose(frame["mean_test_score"], -means, rtol=1e-10, atol=1e-10):
        raise ValueError(f"{run_id}: sklearn CV scores do not match positive RMSE.")
    expected_ranks = pd.Series(means).rank(method="min").to_numpy(dtype=int)
    if not np.array_equal(
        frame["rank_test_score"].to_numpy(dtype=float),
        expected_ranks.astype(float),
    ):
        raise ValueError(f"{run_id}: candidate ranks do not match mean CV RMSE.")
    for fold in range(3):
        if not np.allclose(
            frame[f"split{fold}_test_score"],
            -frame[f"split{fold}_test_rmse"],
            rtol=1e-10,
            atol=1e-10,
        ):
            raise ValueError(f"{run_id}: fold {fold + 1} score/RMSE mismatch.")

    expected_best_params = metadata["best_params"]
    best_position = None
    candidate_signatures = set()
    for position, raw_params in enumerate(frame["params"]):
        try:
            candidate = ast.literal_eval(raw_params)
        except (ValueError, SyntaxError) as error:
            raise ValueError(f"{run_id}: invalid candidate parameter record.") from error
        if not isinstance(candidate, dict) or set(candidate) != set(EXPECTED_SEARCH_SPACE):
            raise ValueError(f"{run_id}: candidate parameter keys mismatch.")
        for key, value in candidate.items():
            _require(value in EXPECTED_SEARCH_SPACE[key], f"{run_id}: invalid CV candidate {key}.")
        candidate_signatures.add(tuple(sorted(candidate.items())))
        if candidate == expected_best_params:
            best_position = position
    _require(
        len(candidate_signatures) == 12,
        f"{run_id}: cv_results contains duplicate candidate parameter sets.",
    )
    if best_position is None:
        raise ValueError(f"{run_id}: metadata best parameters are absent from cv_results.")
    best_rmse = float(frame.iloc[best_position]["mean_test_rmse"])
    _same_number(best_rmse, metadata["cv_rmse"], f"{run_id} best candidate CV RMSE")
    _same_number(
        best_rmse,
        float(means.min()),
        f"{run_id} metadata best candidate is not the minimum mean CV RMSE",
    )
    _require(
        int(frame.iloc[best_position]["rank_test_score"]) == 1,
        f"{run_id}: metadata best candidate does not rank first.",
    )


def _resolve_path(path: str | Path, project_root: Path) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (project_root / candidate).resolve()


def load_validation_results(
    results_dir: str | Path = "results",
    artifacts_dir: str | Path = "artifacts",
    *,
    project_root: str | Path | None = None,
) -> ValidationInputs:
    """Load and validate the four recorded validation experiments without fitting."""
    root = Path(project_root).resolve() if project_root is not None else _PROJECT_ROOT
    results_root = _resolve_path(results_dir, root)
    artifacts_root = _resolve_path(artifacts_dir, root)
    preprocessor_hash = _sha256(_PREPROCESSOR_PATH)
    metadata: dict[str, dict[str, Any]] = {}
    predictions: dict[str, pd.DataFrame] = {}
    cv_results: dict[str, pd.DataFrame] = {}
    records: list[dict[str, Any]] = []
    sources: list[Path] = [_PREPROCESSOR_PATH]

    for scenario in SCENARIOS:
        scenario_frames: dict[str, pd.DataFrame] = {}
        for mode in MODES:
            run_id = _RUN_IDS[(scenario, mode)]
            metadata_path = _metadata_path(artifacts_root, run_id)
            metrics_path = results_root / "metrics" / f"{run_id}_validation.json"
            prediction_path = results_root / "predictions" / f"{run_id}_validation.csv"
            artifact_path = artifacts_root / run_id / "pipeline.joblib"
            for required_path in (metadata_path, metrics_path, prediction_path, artifact_path):
                if not required_path.is_file():
                    raise FileNotFoundError(f"Required experiment input is missing: {required_path.name}.")

            run_metadata = _read_json(metadata_path)
            metric_payload = _read_json(metrics_path)
            _validate_metadata(
                run_id,
                scenario,
                mode,
                run_metadata,
                metric_payload,
                preprocessor_hash,
            )
            frame = _load_prediction(prediction_path, run_id)
            recomputed = _recomputed_metrics(frame)
            for metric in METRICS:
                _same_number(
                    recomputed[metric],
                    metric_payload["metrics"].get(metric),
                    f"{run_id} metrics JSON {metric}",
                )
                _same_number(
                    recomputed[metric],
                    run_metadata["validation_metrics"].get(metric),
                    f"{run_id} metadata {metric}",
                )

            size_bytes = artifact_path.stat().st_size
            _require(size_bytes > 0, f"{run_id}: pipeline artifact is empty.")
            search_seconds = metric_payload.get("search_seconds")
            best_cv_rmse = run_metadata.get("cv_rmse")
            records.append({
                "run_id": run_id,
                "scenario": scenario,
                "mode": mode,
                **recomputed,
                "training_seconds": float(metric_payload["metrics"]["training_seconds"]),
                "prediction_seconds": float(metric_payload["metrics"]["prediction_seconds"]),
                "search_seconds": None if search_seconds is None else float(search_seconds),
                "best_cv_rmse": None if best_cv_rmse is None else float(best_cv_rmse),
                "model_size_bytes": int(size_bytes),
                "selected": False,
            })
            metadata[run_id] = run_metadata
            predictions[run_id] = frame
            scenario_frames[mode] = frame
            sources.extend((metadata_path, metrics_path, prediction_path, artifact_path))

            if mode == "tuned":
                cv_path = artifacts_root / run_id / "cv_results.csv"
                if not cv_path.is_file():
                    raise FileNotFoundError(f"Required CV input is missing: {cv_path.name}.")
                cv_frame = pd.read_csv(cv_path, float_precision="round_trip")
                _validate_cv_results(run_id, run_metadata, cv_frame)
                cv_results[scenario] = cv_frame
                sources.append(cv_path)

        reference = scenario_frames["baseline"][["station", "timestamp", "y_true"]]
        tuned = scenario_frames["tuned"][["station", "timestamp", "y_true"]]
        if not reference.equals(tuned):
            raise ValueError(f"{scenario}: baseline/tuned keys or y_true values differ.")

    _validate_common_hashes(metadata)
    s1_cv_folds = metadata[_RUN_IDS[("S1", "tuned")]]["cv"]["folds"]
    s2_cv_folds = metadata[_RUN_IDS[("S2", "tuned")]]["cv"]["folds"]
    if s1_cv_folds != s2_cv_folds:
        raise ValueError("S1 and S2 tuning CV fold boundaries differ.")
    for scenario in SCENARIOS:
        for mode in MODES:
            expected_run = _RUN_IDS[(scenario, mode)]
            cv_run = metadata[expected_run]
            if mode == "tuned":
                _require(
                    len(cv_results[scenario]) == cv_run["search"]["n_candidates_evaluated"],
                    f"{expected_run}: candidate count differs from metadata.",
                )

    for run_id, frame in predictions.items():
        reference = predictions[_RUN_IDS[("S1", "baseline")]][
            ["station", "timestamp", "y_true"]
        ]
        if not frame[["station", "timestamp", "y_true"]].equals(reference):
            raise ValueError(f"{run_id}: validation keys or y_true values differ.")

    return ValidationInputs(
        comparison=pd.DataFrame(records),
        predictions=predictions,
        metadata=metadata,
        cv_results=cv_results,
        source_files=sources,
    )


def _choose_models(comparison: pd.DataFrame) -> dict[str, dict[str, Any]]:
    selections: dict[str, dict[str, Any]] = {}
    for scenario in SCENARIOS:
        candidates = comparison[comparison["scenario"].eq(scenario)]
        ordered = candidates.sort_values(
            ["rmse", "mode"],
            key=lambda values: values.map({"baseline": 0, "tuned": 1})
            if values.name == "mode"
            else values,
            kind="mergesort",
        )
        selected = ordered.iloc[0]
        alternative = ordered.iloc[1]
        selections[scenario] = {
            "selected_run_id": selected["run_id"],
            "selected_rmse": float(selected["rmse"]),
            "alternative_run_id": alternative["run_id"],
            "alternative_rmse": float(alternative["rmse"]),
            "alternative_minus_selected_rmse": float(
                alternative["rmse"] - selected["rmse"]
            ),
        }
    return selections


def _selection_payload(
    inputs: ValidationInputs,
    selections: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    scenarios = {}
    for scenario, selected in selections.items():
        run_id = selected["selected_run_id"]
        selected_metadata = inputs.metadata[run_id]
        scenarios[scenario] = {
            **selected,
            "source_commit": selected_metadata["git_commit"],
            "data_version": selected_metadata["data_version"],
            "feature_order_sha256": selected_metadata["feature_order_sha256"],
            "fold_preprocessor_sha256": selected_metadata["fold_preprocessor_sha256"],
            "input_sha256": selected_metadata["input_sha256"],
            "selected_pipeline": f"artifacts/{run_id}/pipeline.joblib",
            "selected_model_params": selected_metadata["model_params"],
            "best_search_params": selected_metadata.get("best_params"),
        }
    return {
        "selection_metric": "rmse",
        "selection_split": "validation",
        "selection_rule": (
            "Choose the lowest full-precision external validation RMSE per scenario; "
            "prefer baseline for an exact tie."
        ),
        "scenarios": scenarios,
        "test_data_used": False,
        "selected_parameters_must_be_preserved_for_final_evaluation": True,
    }


def _relative_path(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(project_root.resolve())
    except ValueError:
        location_hash = hashlib.sha256(
            os.path.normcase(str(resolved)).encode("utf-8")
        ).hexdigest()[:16]
        return (Path("external_inputs") / location_hash / path.name).as_posix()
    return relative.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _save_figure(figure: Any, path: Path, plt: Any) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _plot_validation_comparison(
    comparison: pd.DataFrame,
    selections: dict[str, dict[str, Any]],
    destination: Path,
    plt: Any,
) -> None:
    from matplotlib.patches import Patch

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    colors = {"baseline": "#4C7899", "tuned": "#D88955"}
    for axis, metric in zip(axes, ("rmse", "mae", "r2"), strict=True):
        positions = np.arange(2, dtype=float)
        width = 0.34
        for offset, mode in ((-width / 2, "baseline"), (width / 2, "tuned")):
            rows = comparison[comparison["mode"].eq(mode)].set_index("scenario")
            values = [float(rows.loc[scenario, metric]) for scenario in SCENARIOS]
            bars = axis.bar(
                positions + offset,
                values,
                width=width,
                color=colors[mode],
                label=mode.capitalize(),
            )
            axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
            for scenario_index, scenario in enumerate(SCENARIOS):
                run_id = rows.loc[scenario, "run_id"]
                if selections[scenario]["selected_run_id"] == run_id:
                    bars[scenario_index].set_hatch("///")
                    bars[scenario_index].set_edgecolor("#222222")
                    bars[scenario_index].set_linewidth(1.1)
        axis.set_xticks(positions, SCENARIOS)
        axis.set_title(f"Validation {metric.upper()}")
        axis.set_ylabel("R²" if metric == "r2" else f"{metric.upper()} (µg/m³)")
        axis.margins(y=0.24)
        axis.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(
        handles + [Patch(facecolor="white", edgecolor="#222222", hatch="///")],
        labels + ["Selected"],
        frameon=False,
    )
    _save_figure(figure, destination / "01_validation_comparison.png", plt)


def _plot_observed_predicted(
    inputs: ValidationInputs,
    selections: dict[str, dict[str, Any]],
    destination: Path,
    plt: Any,
) -> None:
    selected_frames = {
        scenario: inputs.predictions[selections[scenario]["selected_run_id"]]
        for scenario in SCENARIOS
    }
    common = selected_frames["S1"][["station", "timestamp", "y_true", "y_pred"]].merge(
        selected_frames["S2"][["station", "timestamp", "y_true", "y_pred"]],
        on=["station", "timestamp"],
        how="inner",
        suffixes=("_s1", "_s2"),
        validate="one_to_one",
    )
    if not np.array_equal(common["y_true_s1"], common["y_true_s2"]):
        raise ValueError("Selected S1/S2 observations do not share identical validation targets.")
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(common), size=min(5000, len(common)), replace=False)
    sample = common.iloc[sample_indices]
    upper = float(
        common[
            ["y_true_s1", "y_pred_s1", "y_pred_s2"]
        ].to_numpy(dtype=float).max()
    )
    upper = max(upper, 1.0)
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharex=True, sharey=True)
    for axis, scenario, suffix, color in (
        (axes[0], "S1", "s1", "#4C7899"),
        (axes[1], "S2", "s2", "#D88955"),
    ):
        axis.scatter(
            sample[f"y_true_{suffix}"],
            sample[f"y_pred_{suffix}"],
            s=7,
            alpha=0.28,
            color=color,
            rasterized=True,
        )
        axis.plot([0, upper], [0, upper], "--", color="#333333", linewidth=1)
        axis.set(
            title=f"{scenario}: {selections[scenario]['selected_run_id']}",
            xlabel="Observed PM2.5 (µg/m³)",
            ylabel="Predicted PM2.5 (µg/m³)",
            xlim=(0, upper),
            ylim=(0, upper),
        )
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.2)
    figure.suptitle("Validation: common-key sample (seed=42, n≤5,000)", y=1.02)
    _save_figure(figure, destination / "02_observed_predicted.png", plt)


def _plot_error_distribution(
    inputs: ValidationInputs,
    selections: dict[str, dict[str, Any]],
    destination: Path,
    plt: Any,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for axis, scenario, color in zip(
        axes, SCENARIOS, ("#4C7899", "#D88955"), strict=True
    ):
        run_id = selections[scenario]["selected_run_id"]
        frame = inputs.predictions[run_id]
        residuals = (frame["y_pred"] - frame["y_true"]).to_numpy(dtype=np.float64)
        axis.hist(residuals, bins=70, color=color, alpha=0.85)
        axis.axvline(0.0, color="#333333", linestyle="--", linewidth=1)
        axis.set(
            title=f"{scenario}: {run_id}",
            xlabel="Residual = prediction − observation (µg/m³)",
            ylabel="Validation observations",
        )
        axis.grid(axis="y", alpha=0.2)
    _save_figure(figure, destination / "03_error_distribution.png", plt)


def _plot_station_time_series(
    inputs: ValidationInputs,
    selections: dict[str, dict[str, Any]],
    station: str,
    destination: Path,
    plt: Any,
) -> None:
    selected = {
        scenario: inputs.predictions[selections[scenario]["selected_run_id"]]
        for scenario in SCENARIOS
    }
    series = {}
    for scenario, frame in selected.items():
        subset = frame.loc[frame["station"].eq(station), ["timestamp", "y_true", "y_pred"]]
        if subset.empty:
            raise ValueError(f"Station not found in validation predictions: {station}.")
        series[scenario] = subset.set_index("timestamp").sort_index()
    end = pd.Timestamp(min(series[scenario].index.max() for scenario in SCENARIOS))
    start = end - timedelta(days=7) + timedelta(hours=1)
    hourly_index = pd.date_range(start, end, freq="h")
    figure, axis = plt.subplots(figsize=(13, 4.8))
    colors = {"S1": "#4C7899", "S2": "#D88955"}
    observed = None
    for scenario in SCENARIOS:
        subset = series[scenario].reindex(hourly_index)
        if observed is None:
            observed = subset["y_true"]
        elif not np.array_equal(
            observed.to_numpy(dtype=float),
            subset["y_true"].to_numpy(dtype=float),
            equal_nan=True,
        ):
            raise ValueError("Selected S1/S2 observed station series do not match.")
        axis.plot(
            hourly_index,
            subset["y_pred"],
            label=f"{scenario} predicted ({selections[scenario]['selected_run_id']})",
            color=colors[scenario],
            linewidth=1,
            alpha=0.9,
        )
    axis.plot(
        hourly_index,
        observed,
        label="Observed",
        color="#222222",
        linewidth=1.3,
    )
    axis.set(
        title=f"{station}: final seven validation days",
        xlabel="Timestamp",
        ylabel="PM2.5 (µg/m³)",
    )
    axis.legend(frameon=False, ncol=1)
    axis.grid(alpha=0.25)
    figure.autofmt_xdate()
    _save_figure(figure, destination / "04_station_time_series.png", plt)


def _plot_cv_candidates(
    inputs: ValidationInputs,
    selections: dict[str, dict[str, Any]],
    destination: Path,
    plt: Any,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, scenario, color in zip(
        axes, SCENARIOS, ("#4C7899", "#D88955"), strict=True
    ):
        frame = inputs.cv_results[scenario]
        means = frame["mean_test_rmse"].to_numpy(dtype=float)
        deviations = frame["std_test_score"].to_numpy(dtype=float)
        best_index = int(np.argmin(means))
        positions = np.arange(1, len(frame) + 1)
        axis.errorbar(
            positions,
            means,
            yerr=deviations,
            fmt="o",
            color=color,
            ecolor="#777777",
            capsize=3,
            markersize=5,
            label="Mean ± fold standard deviation",
        )
        axis.scatter(
            [positions[best_index]],
            [means[best_index]],
            s=90,
            marker="*",
            color="#B33A3A",
            zorder=3,
            label=f"Best candidate {best_index + 1}",
        )
        axis.set(
            title=f"{scenario} tuning: chronological train CV",
            xlabel="RandomizedSearchCV candidate",
            ylabel="Mean clipped CV RMSE (µg/m³)",
            xticks=positions,
        )
        axis.legend(frameon=False)
        axis.grid(axis="y", alpha=0.25)
    _save_figure(figure, destination / "05_cv_candidate_comparison.png", plt)


def _write_report_sources(
    path: Path,
    source_files: list[Path],
    project_root: Path,
) -> None:
    entries = {}
    for source in source_files:
        entries[_relative_path(source, project_root)] = {
            "sha256": _sha256(source),
            "size_bytes": source.stat().st_size,
        }
    _write_json(
        path,
        {
            "source_files": entries,
            "validation_split_only": True,
            "test_data_opened": False,
            "models_loaded": False,
            "model_predictions_run": False,
        },
    )


def generate_report(
    results_dir: str | Path = "results",
    artifacts_dir: str | Path = "artifacts",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    station: str = DEFAULT_STATION,
) -> Path:
    """Validate recorded experiments, select per scenario, then create plots and records."""
    project_root = _PROJECT_ROOT
    destination = _resolve_path(output_dir, project_root)
    if destination.exists():
        raise FileExistsError(f"Report output already exists: {destination}.")
    inputs = load_validation_results(
        results_dir,
        artifacts_dir,
        project_root=project_root,
    )
    station = str(station).strip()
    if not station:
        raise ValueError("station must be a non-empty name.")
    available = set(inputs.predictions[_RUN_IDS[("S1", "baseline")]]["station"])
    if station not in available:
        raise ValueError(f"Station not found in validation predictions: {station}.")

    selections = _choose_models(inputs.comparison)
    selected_run_ids = {value["selected_run_id"] for value in selections.values()}
    comparison = inputs.comparison.copy()
    comparison["selected"] = comparison["run_id"].isin(selected_run_ids)
    selection = _selection_payload(inputs, selections)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.",
        dir=destination.parent,
    ) as staging_dir:
        staging = Path(staging_dir)
        _plot_validation_comparison(comparison, selections, staging, plt)
        _plot_observed_predicted(inputs, selections, staging, plt)
        _plot_error_distribution(inputs, selections, staging, plt)
        _plot_station_time_series(inputs, selections, station, staging, plt)
        _plot_cv_candidates(inputs, selections, staging, plt)
        comparison.to_csv(staging / "validation_comparison.csv", index=False)
        _write_json(staging / "model_selection.json", selection)
        _write_report_sources(staging / "report_sources.json", inputs.source_files, project_root)
        os.rename(staging, destination)
    return destination


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--station", default=DEFAULT_STATION)
    args = parser.parse_args(argv)
    try:
        output = generate_report(
            args.results_dir,
            args.artifacts_dir,
            args.output_dir,
            args.station,
        )
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(output)
    return output


if __name__ == "__main__":
    main()
