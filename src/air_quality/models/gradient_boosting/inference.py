"""Recorded PR11 Gradient Boosting pipelines: inference without training."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .common_preprocessing import CommonFoldPreprocessor, PREPROCESSING_VERSION
from .data_integration import DATA_VERSION


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GradientBoostingPredictor:
    """Load only trusted, locally trained joblib files (pickle executes code)."""

    def __init__(self, scenario, artifacts_dir="artifacts", expected_model_sha256=None):
        if scenario not in ("S1", "S2"):
            raise ValueError("scenario must be S1 or S2.")
        run_id = f"gradient_boosting_{scenario}_common_tuned_v1"
        root = Path(artifacts_dir) / run_id
        meta_path, model_path = root / "metadata.json", root / "pipeline.joblib"
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        for key, expected in {
            "run_id": run_id, "scenario": scenario, "mode": "tune",
            "split": "validation", "data_version": DATA_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "negative_prediction_policy": "np.clip(y_pred, 0.0, None)",
        }.items():
            if meta.get(key) != expected:
                raise ValueError(f"Unexpected metadata: {key}.")
        current = {"sklearn": sklearn.__version__, "numpy": np.__version__,
                   "pandas": pd.__version__, "joblib": joblib.__version__}
        versions = meta.get("versions", {})
        if any(versions.get(k) != v for k, v in current.items()):
            raise ValueError("Use the recorded sklearn/numpy/pandas/joblib versions.")
        if str(versions.get("python", "")).split(".")[:2] != platform.python_version().split(".")[:2]:
            raise ValueError("Use the recorded Python major/minor version.")
        features = meta.get("feature_order")
        if (not isinstance(features, list) or not features
                or any(not isinstance(c, str) for c in features)
                or len(set(features)) != len(features)):
            raise ValueError("Invalid metadata feature_order.")
        digest = sha256(model_path)
        if expected_model_sha256 is not None and digest != expected_model_sha256:
            raise ValueError("Model SHA-256 mismatch.")
        pipeline = joblib.load(model_path)
        if not isinstance(pipeline, Pipeline) or list(pipeline.named_steps) != ["preprocessing", "model"]:
            raise ValueError("Expected preprocessing/model Pipeline.")
        prep, model = pipeline.named_steps.values()
        if type(prep) is not CommonFoldPreprocessor or not isinstance(model, GradientBoostingRegressor):
            raise ValueError("Unexpected recorded model/preprocessor class.")
        check_is_fitted(prep, "feature_names_out_")
        check_is_fitted(model)
        if list(prep.feature_list) != features or len(prep.feature_names_out_) != model.n_features_in_:
            raise ValueError("Model and metadata features differ.")
        if model.get_params() != meta.get("model_params"):
            raise ValueError("Model parameters and metadata differ.")
        self.pipeline, self.metadata = pipeline, meta
        self.required_features = tuple(features)
        self.model_sha256 = digest
        self.metadata_sha256 = sha256(meta_path)

    def predict_batch(self, frame):
        """Return clipped PM2.5 in input row order; no class conversion or fit."""
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("Supply a nonempty DataFrame.")
        if frame.columns.has_duplicates or set(frame.columns) != set(self.required_features):
            missing = sorted(set(self.required_features) - set(frame.columns))
            extra = sorted(set(frame.columns) - set(self.required_features))
            raise ValueError(f"Feature schema differs; missing={missing}, extra={extra}.")
        X = frame.loc[:, list(self.required_features)].copy(deep=True)
        for column in self.required_features:
            if column in ("station", "wd"):
                continue
            X[column] = pd.to_numeric(X[column], errors="raise").astype(float)
            if np.isinf(X[column].to_numpy()).any():
                raise ValueError(f"Infinite input: {column}.")
        transformed = self.pipeline.named_steps["preprocessing"].transform(X)
        if not np.isfinite(np.asarray(transformed, dtype=float)).all():
            raise ValueError("Nonfinite transformed input.")
        predicted = np.asarray(self.pipeline.named_steps["model"].predict(transformed), dtype=float)
        if predicted.shape != (len(frame),) or not np.isfinite(predicted).all():
            raise ValueError("Invalid predictions.")
        return pd.Series(np.clip(predicted, 0., None), index=frame.index, name="pm25_prediction")

    def predict_one(self, record):
        if not isinstance(record, dict):
            raise ValueError("Supply one feature dictionary.")
        return float(self.predict_batch(pd.DataFrame([record])).iloc[0])


def check_validation(predictor, data_dir, predictions_dir="results/predictions"):
    """Read validation only and compare every row with archived predictions."""
    from .data_integration import load_split
    scenario = predictor.metadata["scenario"]
    root = Path(data_dir)
    inputs = ["tuning_contract_manifest.json", "split_manifest.csv", "keys_val.parquet",
              "y_val.parquet", f"{scenario}_X_val_raw_pretransform.parquet"]
    recorded = predictor.metadata["input_sha256"]
    for name in inputs:
        if recorded.get(name) != sha256(root / name):
            raise ValueError(f"Validation input SHA-256 mismatch: {name}.")
    X, y, keys, _ = load_split(root, scenario, "validation")
    actual = predictor.predict_batch(X).to_numpy()
    path = Path(predictions_dir) / f"{predictor.metadata['run_id']}_validation.csv"
    saved = pd.read_csv(path)
    if len(saved) != len(X):
        raise ValueError("Archived validation row count differs.")
    if (saved['station'].tolist() != keys['station'].tolist()
            or not np.array_equal(pd.to_datetime(saved['timestamp']).to_numpy(),
                                  pd.to_datetime(keys['datetime']).to_numpy())):
        raise ValueError("Archived validation row keys differ.")
    for expected, observed in ((y, saved['y_true'].to_numpy()),
                               (actual, saved['y_pred'].to_numpy())):
        if not np.allclose(expected, observed, atol=1e-10, rtol=1e-12, equal_nan=False):
            raise ValueError("Archived validation values differ.")
    return len(X)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["S1", "S2"], required=True)
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--check-validation", action="store_true")
    parser.add_argument("--data-dir", default="artifacts/s1_s2_modeling/02_preprocessed_data")
    parser.add_argument("--predictions-dir", default="results/predictions")
    args = parser.parse_args()
    predictor = GradientBoostingPredictor(args.scenario, args.artifacts_dir)
    result = {"run_id": predictor.metadata['run_id'],
              "required_features": len(predictor.required_features),
              "model_sha256": predictor.model_sha256,
              "metadata_sha256": predictor.metadata_sha256}
    if args.check_validation:
        result['matched_validation_rows'] = check_validation(predictor, args.data_dir, args.predictions_dir)
    print(json.dumps(result, indent=2))
    print("No training. Test files were not opened. No files written.")


if __name__ == "__main__":
    main()
