import hashlib
import json
import platform
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
import joblib
import pyarrow
import sklearn

from air_quality.features.fold_preprocessor import FoldPreprocessor, WIND_DIR_MAP, WIND_MISSING
from air_quality.models.random_forest import inference
from air_quality.models.random_forest.inference import (
    RandomForestPredictor,
    _validate_frame,
    check_validation,
    load_predictor,
    required_features,
)


ROOT = Path(__file__).resolve().parents[1]
S1_RUN_ID = "random_forest_S1_common_baseline_v1"
S1_FEATURES = (
    "station", "wd", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES",
    "DEWP", "RAIN", "WSPM", "PM10_missing", "SO2_missing", "NO2_missing",
    "CO_missing", "O3_missing", "TEMP_missing", "PRES_missing", "DEWP_missing",
    "RAIN_missing", "WSPM_missing", "month", "hour", "dayofweek", "is_weekend",
    "hour_sin", "hour_cos", "month_sin", "month_cos", "TEMP_DEWP_DIFF", "RH",
    "wd_missing", "wind_u", "wind_v",
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class RandomForestInferenceTests(unittest.TestCase):
    def setUp(self):
        self.features = (
            "station", "wd", "TEMP", "TEMP_missing", "month", "hour",
            "dayofweek", "is_weekend", "hour_sin", "hour_cos",
            "month_sin", "month_cos", "TEMP_DEWP_DIFF", "RH", "wd_missing",
            "wind_u", "wind_v",
        )
        train = pd.DataFrame({
            "station": ["Aotizhongxin", "Changping"],
            "wd": ["N", "S"],
            "TEMP": [10.0, 20.0],
            "TEMP_missing": [0, 0],
            "month": [1, 2],
            "hour": [1, 2],
            "dayofweek": [0, 1],
            "is_weekend": [0, 0],
            "hour_sin": [0.1, 0.2],
            "hour_cos": [0.9, 0.8],
            "month_sin": [0.5, 0.6],
            "month_cos": [0.7, 0.8],
            "TEMP_DEWP_DIFF": [5.0, 6.0],
            "RH": [40.0, 50.0],
            "wd_missing": [0, 0],
            "wind_u": [1.0, 2.0],
            "wind_v": [1.0, 2.0],
        })
        preprocessor = FoldPreprocessor(list(self.features), scale=False).fit(train)
        model = RandomForestRegressor(n_estimators=5, random_state=42, n_jobs=1).fit(
            preprocessor.transform(train), np.array([1.0, -2.0])
        )
        self.pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])
        self.predictor = RandomForestPredictor(
            "S1", S1_RUN_ID, self.features, "µg/m³", self.pipeline,
        )
        self.row = train.iloc[0].copy()

    def test_single_and_batch_outputs_match(self):
        batch = self.predictor.predict_batch(
            pd.DataFrame([self.row.to_dict(), self.row.to_dict()], index=["x", "y"])
        )
        one = self.predictor.predict_one(self.row.to_dict())
        np.testing.assert_allclose(one["pm25_raw"], batch.iloc[0]["pm25_raw"], atol=1e-10)
        self.assertListEqual(batch.index.tolist(), ["x", "y"])

    def test_feature_reordering_and_input_preservation(self):
        frame = pd.DataFrame([self.row.to_dict()])
        frame = frame.loc[:, list(reversed(frame.columns))]
        original = frame.copy(deep=True)
        result = self.predictor.predict_batch(frame)
        self.assertEqual(len(result), 1)
        pd.testing.assert_frame_equal(frame, original)

    def test_negative_predictions_are_clipped(self):
        with patch.object(RandomForestRegressor, "predict", return_value=np.array([-3.0])):
            result = self.predictor.predict_batch(pd.DataFrame([self.row.to_dict()]))
        self.assertEqual(result["pm25_raw"].iloc[0], -3.0)
        self.assertEqual(result["pm25_clip_zero"].iloc[0], 0.0)

    def test_missing_extra_duplicate_and_empty_columns_rejected(self):
        frame = pd.DataFrame([self.row.to_dict()])
        with self.assertRaises(ValueError):
            self.predictor.predict_batch(frame.drop(columns=["TEMP"]))
        with self.assertRaises(ValueError):
            self.predictor.predict_batch(frame.assign(extra=1))
        with self.assertRaises(ValueError):
            self.predictor.predict_batch(pd.concat([frame, frame.iloc[:, [0]]], axis=1))
        with self.assertRaises(ValueError):
            self.predictor.predict_batch(frame.iloc[0:0])

    def test_invalid_values_rejected_and_missing_values_supported(self):
        base = self.row.to_dict()
        for invalid in ("12.5", True, np.inf, complex(1, 2)):
            with self.subTest(value=invalid):
                row = dict(base, TEMP=invalid)
                with self.assertRaises(ValueError):
                    self.predictor.predict_batch(pd.DataFrame([row]))
        for missing in (np.nan, None, pd.NA):
            with self.subTest(value=repr(missing)):
                row = dict(base, TEMP=missing, TEMP_missing=1)
                result = self.predictor.predict_batch(pd.DataFrame([row]))
                self.assertTrue(np.isfinite(result["pm25_raw"]).all())

    def test_invalid_flags_calendar_and_forbidden_columns_rejected(self):
        base = self.row.to_dict()
        for column, value in (("TEMP_missing", True), ("month", 1.5), ("hour", "2"), ("dayofweek", 2.25)):
            with self.subTest(column=column, value=value):
                row = dict(base, **{column: value})
                with self.assertRaises(ValueError):
                    self.predictor.predict_batch(pd.DataFrame([row]))
        with self.assertRaises(ValueError):
            self.predictor.predict_batch(pd.DataFrame([dict(base, **{"PM2.5": 20})]))

    def test_wind_missing_tokens_and_flag_consistency(self):
        for token in ("", "NA", WIND_MISSING):
            with self.subTest(token=token):
                row = dict(self.row.to_dict(), wd=token, wd_missing=1)
                self.predictor.predict_batch(pd.DataFrame([row]))
        row = dict(self.row.to_dict(), wd="NA", wd_missing=0)
        with self.assertRaises(ValueError):
            self.predictor.predict_batch(pd.DataFrame([row]))

    def test_wrong_scenario_rejected(self):
        with self.assertRaises(ValueError):
            _validate_frame(pd.DataFrame([self.row.to_dict()]), self.features, "S3")

    def test_pipeline_is_not_fitted_during_inference(self):
        with patch.object(FoldPreprocessor, "fit", side_effect=AssertionError("fit called")):
            with patch.object(RandomForestRegressor, "fit", side_effect=AssertionError("fit called")):
                self.predictor.predict_batch(pd.DataFrame([self.row.to_dict()]))

    def _fixture_root(self):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        params = RandomForestRegressor(
            n_estimators=5,
            random_state=42,
            n_jobs=1,
        ).get_params()
        input_sha256 = {
            "tuning_contract_manifest.json": "1" * 64,
            "S1_X_train_raw_pretransform.parquet": "2" * 64,
            "y_train.parquet": "3" * 64,
            "keys_train.parquet": "4" * 64,
            "split_manifest.csv": "5" * 64,
        }
        validation_sha256 = {
            "tuning_contract_manifest.json": "1" * 64,
            "S1_X_val_raw_pretransform.parquet": "6" * 64,
            "y_val.parquet": "7" * 64,
            "keys_val.parquet": "8" * 64,
            "split_manifest.csv": "5" * 64,
        }
        metadata = {
            "data_version": inference.DATA_VERSION,
            "feature_order_sha256": inference.feature_order_hash(S1_FEATURES),
            "fold_preprocessor_sha256": inference._FOLD_PREPROCESSOR_SHA256,
            "preprocessor_module": "air_quality.features.fold_preprocessor.FoldPreprocessor",
            "scale": False,
            "git_commit": "a" * 40,
            "model_name": "RandomForestRegressor",
            "scenario": "S1",
            "mode": "baseline",
            "feature_order": list(S1_FEATURES),
            "preprocessing_feature_count": len(S1_FEATURES),
            "model_params": params,
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
                "pyarrow": pyarrow.__version__,
            },
            "input_sha256": {
                "train": input_sha256,
                "validation": validation_sha256,
            },
            "negative_prediction_policy": "np.clip(y_pred, 0.0, None)",
            "run_id": S1_RUN_ID,
            "validation_rows": 61823,
            "validation_metrics": {"rmse": 1.0, "mae": 1.0, "mse": 1.0, "r2": 0.5},
        }
        synthetic_pipeline = self._synthetic_selected_pipeline(metadata)
        transformed_names = list(
            synthetic_pipeline.named_steps["preprocessor"].get_feature_names_out()
        )
        metadata["transformed_feature_names"] = transformed_names
        metadata["transformed_feature_count"] = len(transformed_names)
        metadata_bytes = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")
        artifact_dir = root / "artifacts" / S1_RUN_ID
        artifact_dir.mkdir(parents=True)
        (artifact_dir / "metadata.json").write_bytes(metadata_bytes)
        pipeline_bytes = b"synthetic-pipeline-file-for-test"
        (artifact_dir / "pipeline.joblib").write_bytes(pipeline_bytes)
        preprocessor_relative = "src/air_quality/features/fold_preprocessor.py"
        preprocessor_target = root / preprocessor_relative
        preprocessor_target.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / preprocessor_relative, preprocessor_target)

        model_trust = dict(inference._TRUSTED_MODELS["S1"])
        model_trust["pipeline_sha256"] = _digest(pipeline_bytes)
        model_trust["metadata_sha256"] = _digest(metadata_bytes)
        model_trust["feature_sha256"] = inference.feature_order_hash(S1_FEATURES)
        selection_entry = {
            "selected_run_id": S1_RUN_ID,
            "selected_pipeline": f"artifacts/{S1_RUN_ID}/pipeline.joblib",
            "selected_rmse": 1.0,
            "source_commit": metadata["git_commit"],
            "data_version": metadata["data_version"],
            "feature_order_sha256": metadata["feature_order_sha256"],
            "fold_preprocessor_sha256": metadata["fold_preprocessor_sha256"],
            "input_sha256": metadata["input_sha256"],
            "selected_model_params": params,
        }
        selection = {
            "selection_metric": "rmse",
            "selection_split": "validation",
            "test_data_used": False,
            "scenarios": {"S1": selection_entry},
        }
        preprocessor_hash = inference._FOLD_PREPROCESSOR_SHA256
        provenance = {
            "source_files": {
                preprocessor_relative: {
                    "sha256": preprocessor_hash,
                    "size_bytes": preprocessor_target.stat().st_size,
                }
            }
        }
        provenance["source_files"][f"artifacts/{S1_RUN_ID}/pipeline.joblib"] = {
            "sha256": model_trust["pipeline_sha256"],
            "size_bytes": len(pipeline_bytes),
        }
        provenance["source_files"][f"artifacts/{S1_RUN_ID}/metadata.json"] = {
            "sha256": model_trust["metadata_sha256"],
            "size_bytes": len(metadata_bytes),
        }
        (root / inference._SELECTION_PATH).parent.mkdir(parents=True, exist_ok=True)
        (root / inference._SELECTION_PATH).write_text(json.dumps(selection), encoding="utf-8")
        (root / inference._PROVENANCE_PATH).parent.mkdir(parents=True, exist_ok=True)
        (root / inference._PROVENANCE_PATH).write_text(json.dumps(provenance), encoding="utf-8")
        return temp, root, selection, provenance, metadata, model_trust

    def _synthetic_selected_pipeline(self, metadata):
        features = metadata["feature_order"]
        rows = []
        for station in (
            "Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
            "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong",
        ):
            for wd in [*WIND_DIR_MAP, WIND_MISSING]:
                row = {name: 0.0 for name in features}
                row.update({"station": station, "wd": wd})
                for name in ("PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"):
                    row[name] = 10.0
                for name in (
                    "PM10_missing", "SO2_missing", "NO2_missing", "CO_missing",
                    "O3_missing", "TEMP_missing", "PRES_missing", "DEWP_missing",
                    "RAIN_missing", "WSPM_missing",
                ):
                    row[name] = 0
                row["month"] = 1
                row["hour"] = 0
                row["dayofweek"] = 0
                row["is_weekend"] = 0
                for name in ("hour_sin", "hour_cos", "month_sin", "month_cos"):
                    row[name] = 0.0
                row["TEMP_DEWP_DIFF"] = 5.0
                row["RH"] = 40.0
                row["wind_u"] = 0.0
                row["wind_v"] = 0.0
                row["wd_missing"] = int(wd == WIND_MISSING)
                rows.append(row)
        frame = pd.DataFrame(rows, columns=features)
        preprocessor = FoldPreprocessor(features, scale=False).fit(frame)
        model = RandomForestRegressor(**metadata["model_params"]).fit(
            preprocessor.transform(frame), np.arange(len(frame), dtype=float)
        )
        return Pipeline([("preprocessor", preprocessor), ("model", model)])

    def _use_fixture_root(self, root, model_trust, metadata_sha=None, pipeline_sha=None):
        replacement = dict(model_trust)
        if metadata_sha is not None:
            replacement["metadata_sha256"] = metadata_sha
        if pipeline_sha is not None:
            replacement["pipeline_sha256"] = pipeline_sha
        trust = dict(inference._TRUSTED_MODELS)
        trust["S1"] = replacement
        return patch.object(inference, "_TRUSTED_MODELS", trust), patch.object(
            inference.inspect, "getsourcefile", return_value=str(root / "src/air_quality/features/fold_preprocessor.py")
        )

    def test_successful_load_uses_trusted_synthetic_pipeline(self):
        temp, root, _, _, metadata, model_trust = self._fixture_root()
        try:
            pipeline = self._synthetic_selected_pipeline(metadata)
            trusted, source = self._use_fixture_root(root, model_trust)
            with trusted, source, patch.object(inference, "load_pipeline", return_value=pipeline) as loader:
                predictor = load_predictor("S1", repository_root=root)
            loader.assert_called_once_with(S1_RUN_ID, output_dir=root)
            self.assertEqual(predictor.required_features, tuple(metadata["feature_order"]))
        finally:
            temp.cleanup()

    def test_pipeline_hash_mismatch_prevents_deserialization(self):
        temp, root, _, _, _, model_trust = self._fixture_root()
        try:
            (root / "artifacts" / S1_RUN_ID / "pipeline.joblib").write_bytes(b"tampered")
            trusted, source = self._use_fixture_root(root, model_trust)
            with trusted, source, patch.object(inference, "load_pipeline") as loader, patch.object(
                inference.joblib, "load"
            ) as joblib_load:
                with self.assertRaisesRegex(ValueError, "pipeline SHA-256"):
                    load_predictor("S1", repository_root=root)
            loader.assert_not_called()
            joblib_load.assert_not_called()
        finally:
            temp.cleanup()

    def test_metadata_hash_mismatch_prevents_deserialization(self):
        temp, root, _, _, _, model_trust = self._fixture_root()
        try:
            (root / "artifacts" / S1_RUN_ID / "metadata.json").write_bytes(b"tampered")
            trusted, source = self._use_fixture_root(root, model_trust)
            with trusted, source, patch.object(inference, "load_pipeline") as loader, patch.object(
                inference.joblib, "load"
            ) as joblib_load:
                with self.assertRaisesRegex(ValueError, "metadata SHA-256"):
                    load_predictor("S1", repository_root=root)
            loader.assert_not_called()
            joblib_load.assert_not_called()
        finally:
            temp.cleanup()

    def test_modified_provenance_record_is_rejected(self):
        temp, root, _, provenance, _, model_trust = self._fixture_root()
        try:
            provenance["source_files"][f"artifacts/{S1_RUN_ID}/pipeline.joblib"]["sha256"] = "0" * 64
            (root / inference._PROVENANCE_PATH).write_text(json.dumps(provenance), encoding="utf-8")
            trusted, source = self._use_fixture_root(root, model_trust)
            with trusted, source, patch.object(inference, "load_pipeline") as loader:
                with self.assertRaisesRegex(ValueError, "report_sources.json pipeline"):
                    load_predictor("S1", repository_root=root)
            loader.assert_not_called()
        finally:
            temp.cleanup()

    def test_wrong_scenario_run_id_rejected_before_deserialization(self):
        temp, root, selection, _, _, model_trust = self._fixture_root()
        try:
            selection["scenarios"]["S1"]["selected_run_id"] = "random_forest_S2_common_tuned_v1"
            (root / inference._SELECTION_PATH).write_text(json.dumps(selection), encoding="utf-8")
            trusted, source = self._use_fixture_root(root, model_trust)
            with trusted, source, patch.object(inference, "load_pipeline") as loader:
                with self.assertRaisesRegex(ValueError, "run_id"):
                    load_predictor("S1", repository_root=root)
            loader.assert_not_called()
        finally:
            temp.cleanup()

    def test_wrong_selection_model_params_rejected_before_deserialization(self):
        temp, root, selection, _, _, model_trust = self._fixture_root()
        try:
            selection["scenarios"]["S1"]["selected_model_params"]["n_estimators"] += 1
            (root / inference._SELECTION_PATH).write_text(json.dumps(selection), encoding="utf-8")
            trusted, source = self._use_fixture_root(root, model_trust)
            with trusted, source, patch.object(inference, "load_pipeline") as loader:
                with self.assertRaisesRegex(ValueError, "model_params"):
                    load_predictor("S1", repository_root=root)
            loader.assert_not_called()
        finally:
            temp.cleanup()

    def test_version_mismatch_prevents_deserialization(self):
        temp, root, _, provenance, metadata, model_trust = self._fixture_root()
        try:
            metadata["versions"]["numpy"] = "0.0.0"
            payload = json.dumps(metadata, indent=2).encode("utf-8")
            (root / "artifacts" / S1_RUN_ID / "metadata.json").write_bytes(payload)
            digest = _digest(payload)
            provenance["source_files"][f"artifacts/{S1_RUN_ID}/metadata.json"] = {
                "sha256": digest, "size_bytes": len(payload)
            }
            (root / inference._PROVENANCE_PATH).write_text(json.dumps(provenance), encoding="utf-8")
            trusted, source = self._use_fixture_root(root, model_trust, metadata_sha=digest)
            with trusted, source, patch.object(inference, "load_pipeline") as loader, patch.object(
                inference.joblib, "load"
            ) as joblib_load:
                with self.assertRaisesRegex(ValueError, "numpy sürümü"):
                    load_predictor("S1", repository_root=root)
            loader.assert_not_called()
            joblib_load.assert_not_called()
        finally:
            temp.cleanup()

    def test_required_features_checks_metadata_digest_without_pipeline_hash(self):
        temp, root, _, _, metadata, model_trust = self._fixture_root()
        try:
            trusted, source = self._use_fixture_root(root, model_trust)
            with trusted, source, patch.object(inference, "_sha256", wraps=inference._sha256) as digest:
                result = required_features("S1", repository_root=root)
            self.assertEqual(result, tuple(metadata["feature_order"]))
            checked = [call.args[0].name for call in digest.call_args_list]
            self.assertNotIn("pipeline.joblib", checked)
            (root / "artifacts" / S1_RUN_ID / "metadata.json").write_bytes(b"tampered")
            with trusted, source:
                with self.assertRaisesRegex(ValueError, "metadata SHA-256"):
                    required_features("S1", repository_root=root)
        finally:
            temp.cleanup()

    def test_repository_root_is_used_outside_current_directory(self):
        temp, root, _, _, metadata, model_trust = self._fixture_root()
        try:
            trusted, source = self._use_fixture_root(root, model_trust)
            with trusted, source:
                self.assertEqual(required_features("S1", repository_root=root), tuple(metadata["feature_order"]))
                with patch.object(inference, "load_random_forest_data") as load_data:
                    load_data.return_value = SimpleNamespace(source_sha256={})
                    predictor = SimpleNamespace(scenario="S1", run_id=S1_RUN_ID)
                    with self.assertRaisesRegex(ValueError, "source hash kümesi"):
                        check_validation(predictor, repository_root=root)
                load_data.assert_called_once_with(
                    root / inference._DATA_PATH, "S1", "validation"
                )
        finally:
            temp.cleanup()

    def test_cli_passes_repository_root_through_to_validation(self):
        root = str(ROOT)
        predictor = SimpleNamespace(scenario="S1", run_id=S1_RUN_ID, required_features=self.features, unit="µg/m³")
        with patch.object(sys, "argv", [
            "inference", "--scenario", "S1", "--check-validation", "--repository-root", root
        ]):
            with patch.object(inference, "load_predictor", return_value=predictor) as load:
                with patch.object(inference, "check_validation", return_value={"matched_validation_rows": 1}) as check:
                    with redirect_stdout(StringIO()):
                        inference.main()
        load.assert_called_once_with("S1", repository_root=root)
        check.assert_called_once_with(
            predictor, repository_root=root, data_dir=None, predictions_dir=None
        )

    def _validation_fixture(self, *, mismatch=None, source_hashes=None):
        temp, root, _, provenance, metadata, model_trust = self._fixture_root()
        input_hashes = metadata["input_sha256"]["validation"]
        X = pd.DataFrame([self.row.to_dict() for _ in range(4)], columns=self.features)
        keys = pd.DataFrame({
            "station": ["Aotizhongxin"] * 4,
            "datetime": pd.date_range("2020-01-01", periods=4, freq="h"),
        })
        y = np.array([1.0, 2.0, 3.0, 4.0])
        predictions = np.array([1.1, 2.1, 3.1, 4.1])
        bundle_hashes = input_hashes if source_hashes is None else source_hashes
        bundle = SimpleNamespace(X=X, y=y, keys=keys, source_sha256=bundle_hashes)
        saved = pd.DataFrame({
            "station": keys["station"],
            "timestamp": keys["datetime"],
            "y_true": y,
            "y_pred": predictions,
        })
        if mismatch == "station":
            saved.loc[0, "station"] = "Changping"
        elif mismatch == "timestamp":
            saved.loc[0, "timestamp"] = pd.Timestamp("2020-02-01")
        elif mismatch == "y_true":
            saved.loc[0, "y_true"] += 5.0
        elif mismatch == "y_pred":
            saved.loc[0, "y_pred"] += 5.0
        elif mismatch == "duplicate_key":
            saved.loc[1, ["station", "timestamp"]] = saved.loc[0, ["station", "timestamp"]]
        elif mismatch == "missing_station":
            saved.loc[0, "station"] = None
        prediction_dir = root / "results/predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        prediction_file = prediction_dir / f"{S1_RUN_ID}_validation.csv"
        saved.to_csv(prediction_file, index=False, float_format="%.17g")
        csv_digest = _digest(prediction_file.read_bytes())
        relative_csv = prediction_file.relative_to(root).as_posix()
        provenance["source_files"][relative_csv] = {
            "sha256": csv_digest,
            "size_bytes": prediction_file.stat().st_size,
        }
        (root / inference._PROVENANCE_PATH).write_text(json.dumps(provenance), encoding="utf-8")
        model_trust["validation_csv_sha256"] = csv_digest
        trusted, source = self._use_fixture_root(root, model_trust)
        predictor = SimpleNamespace(
            scenario="S1",
            run_id=S1_RUN_ID,
            required_features=self.features,
            predict_batch=lambda frame: pd.DataFrame({
                "pm25_raw": predictions,
                "pm25_clip_zero": predictions,
            }, index=frame.index),
        )
        return temp, root, bundle, predictor, model_trust, trusted, source

    def test_validation_source_hash_set_must_match_exactly(self):
        hashes = {"unexpected": "0" * 64}
        temp, root, bundle, predictor, _, trusted, source = self._validation_fixture(
            source_hashes=hashes
        )
        try:
            with trusted, source, patch.object(inference, "load_random_forest_data", return_value=bundle):
                with patch.object(inference, "_VALIDATION_ROWS", 4):
                    with self.assertRaisesRegex(ValueError, "source hash kümesi"):
                        check_validation(predictor, repository_root=root)
        finally:
            temp.cleanup()

    def test_validation_key_target_and_prediction_mismatches_call_checker(self):
        cases = (
            ("station", "station anahtarları"),
            ("timestamp", "timestamp anahtarları"),
            ("duplicate_key", "tekrarlı"),
            ("missing_station", "anahtarlarında eksik"),
            ("y_true", "y_true"),
            ("y_pred", "kırpılmış tahminleri"),
        )
        for mismatch, message in cases:
            with self.subTest(mismatch=mismatch):
                fixture = self._validation_fixture(mismatch=mismatch)
                temp, root, bundle, predictor, _, trusted, source = fixture
                try:
                    with trusted, source, patch.object(inference, "load_random_forest_data", return_value=bundle):
                        with patch.object(inference, "_VALIDATION_ROWS", 4):
                            with self.assertRaisesRegex(ValueError, message):
                                check_validation(predictor, repository_root=root)
                finally:
                    temp.cleanup()

    def test_required_features_rejects_modified_feature_metadata(self):
        temp, root, _, provenance, metadata, model_trust = self._fixture_root()
        try:
            metadata["feature_order"][0] = "unexpected"
            payload = json.dumps(metadata, indent=2).encode("utf-8")
            (root / "artifacts" / S1_RUN_ID / "metadata.json").write_bytes(payload)
            digest = _digest(payload)
            provenance["source_files"][f"artifacts/{S1_RUN_ID}/metadata.json"] = {
                "sha256": digest, "size_bytes": len(payload)
            }
            (root / inference._PROVENANCE_PATH).write_text(json.dumps(provenance), encoding="utf-8")
            trusted, source = self._use_fixture_root(root, model_trust, metadata_sha=digest)
            with trusted, source:
                with self.assertRaisesRegex(ValueError, "feature_order SHA-256"):
                    required_features("S1", repository_root=root)
        finally:
            temp.cleanup()


if __name__ == "__main__":
    unittest.main()
