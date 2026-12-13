"""Gerçek veri kontrolü, başlangıç eğitimi ve CV araması (test açılmaz)."""

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from .data_integration import load_split
from .common_preprocessing import (
    CommonFoldPreprocessor, PREPROCESSING_VERSION, PREPROCESSING_SOURCE_COMMIT,
)
from .model import build_model
from .tuning import DEFAULT_PARAM_DISTRIBUTIONS, hourly_time_splits


def clipped_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 0.0, None))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="artifacts/s1_s2_modeling/02_preprocessed_data")
    parser.add_argument("--scenario", choices=["S1", "S2"], default="S1")
    parser.add_argument("--mode", choices=["check", "baseline", "tune"], default="check")
    parser.add_argument("--run-id")
    parser.add_argument("--n-iter", type=int, default=12)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--gap-hours", type=int, default=0)
    args = parser.parse_args()
    X, y, keys, contract = load_split(args.data_dir, args.scenario, "train")
    X_val, y_val, val_keys, _ = load_split(args.data_dir, args.scenario, "validation")
    splits = hourly_time_splits(keys["datetime"], n_splits=args.n_splits, gap_hours=args.gap_hours)
    print(f"{args.scenario}: train={len(X)}, validation={len(X_val)}, features={X.shape[1]}", flush=True)
    print(f"Data version: {contract['data_version']}; CV folds={len(splits)}", flush=True)
    print(f"Preprocessing: {PREPROCESSING_VERSION}", flush=True)
    if args.mode == "check":
        print("Data checks passed. No training; test files were not opened.")
        return
    if not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("Eğitim için benzersiz --run-id verin (harf/rakam/tire/alt çizgi).")
    artifact_dir = Path("artifacts") / args.run_id
    metrics_path = Path("results/metrics") / f"{args.run_id}_validation.json"
    prediction_path = Path("results/predictions") / f"{args.run_id}_validation.csv"
    if any(p.exists() for p in (artifact_dir, metrics_path, prediction_path)):
        raise FileExistsError("run-id çıktıları zaten var; yeni run-id kullanın.")
    pipeline = Pipeline([
        ("preprocessing", CommonFoldPreprocessor(list(X.columns), scale=False)),
        ("model", build_model()),
    ])
    search = None
    started = perf_counter()
    if args.mode == "tune":
        search = RandomizedSearchCV(
            pipeline,
            {f"model__{key}": value for key, value in DEFAULT_PARAM_DISTRIBUTIONS.items()},
            n_iter=args.n_iter, cv=splits,
            scoring=make_scorer(clipped_rmse, greater_is_better=False),
            n_jobs=1, random_state=42, refit=True, error_score="raise", verbose=2,
        ).fit(X, y)
        pipeline = search.best_estimator_
    else:
        print("Baseline training started (100 trees).", flush=True)
        pipeline.fit(X, y)
    training_seconds = perf_counter() - started
    started = perf_counter()
    predictions = np.clip(pipeline.predict(X_val), 0.0, None)
    prediction_seconds = perf_counter() - started
    mse = float(mean_squared_error(y_val, predictions))
    metrics = {
        "rmse": float(np.sqrt(mse)), "mse": mse,
        "mae": float(mean_absolute_error(y_val, predictions)),
        "r2": float(r2_score(y_val, predictions)),
        "training_seconds": training_seconds, "prediction_seconds": prediction_seconds,
    }
    source_files = [
        "tuning_contract_manifest.json", "split_manifest.csv",
        *[f"{args.scenario}_X_{tag}_raw_pretransform.parquet" for tag in ("train", "val")],
        *[f"{prefix}_{tag}.parquet" for prefix in ("keys", "y") for tag in ("train", "val")],
    ]
    metadata = {
        "run_id": args.run_id, "scenario": args.scenario, "split": "validation",
        "mode": args.mode, "data_version": contract["data_version"],
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing_source_commit": PREPROCESSING_SOURCE_COMMIT,
        "metrics": metrics, "n_samples": len(y_val),
        "feature_order": list(X.columns),
        "negative_prediction_policy": contract["negative_prediction_policy"],
        "allow_boundary_history": contract["allow_boundary_history"],
        "use_lagged_pm25": contract["use_lagged_pm25"],
        "cv_gap_hours": args.gap_hours, "cv_n_splits": args.n_splits,
        "cv_rmse": None if search is None else -float(search.best_score_),
        "model_params": pipeline.named_steps["model"].get_params(),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
        "input_sha256": {name: hashlib.sha256((Path(args.data_dir) / name).read_bytes()).hexdigest()
                         for name in source_files},
    }
    artifact_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(pipeline, artifact_dir / "pipeline.joblib")
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    if search is not None:
        pd.DataFrame(search.cv_results_).to_csv(artifact_dir / "cv_results.csv", index=False)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
    output = val_keys[["station", "datetime"]].rename(columns={"datetime": "timestamp"}).copy()
    output["y_true"], output["y_pred"] = y_val, predictions
    output.to_csv(prediction_path, index=False, mode="x")
    print(json.dumps(metrics, indent=2))
    print("Validation results saved. Test files were not opened.")


if __name__ == "__main__":
    main()
