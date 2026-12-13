import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import pyarrow
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from air_quality.features.fold_preprocessor import FoldPreprocessor
from air_quality.models.random_forest.data_integration import (
    DATA_VERSION,
    RandomForestDataBundle,
    feature_order_hash,
)
from air_quality.models.random_forest.exports import load_pipeline, save_run_outputs
from air_quality.models.random_forest.run_real_data import run_baseline, run_tuning


class RandomForestExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s1_features = [
            "station", "wd", "TEMP", "DEWP", "WSPM",
            "TEMP_missing", "wd_missing", "TEMP_DEWP_DIFF", "RH",
            "wind_u", "wind_v",
        ]
        cls.s2_features = cls.s1_features + [
            "PM2.5_lag_1", "PM2.5_lag_1_missing", "PM2.5_roll_mean_3",
        ]
        cls.manifest = {
            "data_version": DATA_VERSION,
            "s1_pretransform_feature_order": cls.s1_features,
            "s1_pretransform_feature_count": len(cls.s1_features),
            "s1_feature_order_sha256": feature_order_hash(cls.s1_features),
            "s2_pretransform_feature_order": cls.s2_features,
            "s2_pretransform_feature_count": len(cls.s2_features),
            "s2_feature_order_sha256": feature_order_hash(cls.s2_features),
        }
        cls.s1_train = cls._make_bundle("S1", "train", periods=12, start="2026-01-01")
        cls.s1_validation = cls._make_bundle(
            "S1", "validation", periods=4, start="2026-01-01 12:00"
        )
        cls.s2_train = cls._make_bundle("S2", "train", periods=12, start="2026-01-01")
        cls.s2_validation = cls._make_bundle(
            "S2", "validation", periods=4, start="2026-01-01 12:00"
        )
        cls.baseline = run_baseline(
            cls.s1_train,
            cls.s1_validation,
            "S1",
            model_params={
                "n_estimators": 6,
                "max_depth": 4,
                "min_samples_leaf": 1,
                "random_state": 17,
            },
        )
        cls.s2_baseline = run_baseline(
            cls.s2_train,
            cls.s2_validation,
            "S2",
            model_params={
                "n_estimators": 5,
                "max_depth": 3,
                "min_samples_leaf": 1,
                "random_state": 17,
            },
        )
        cls.tuning = run_tuning(
            cls.s1_train,
            cls.s1_validation,
            "S1",
            model_params={"random_state": 19},
            param_distributions={
                "n_estimators": [3, 4],
                "max_depth": [3, 4],
                "min_samples_leaf": [1],
                "max_features": [1.0],
                "max_samples": [None],
            },
            n_iter=2,
            n_splits=2,
            n_jobs=1,
            random_state=19,
        )

    @classmethod
    def _make_bundle(cls, scenario, split, periods, start):
        hours = pd.date_range(start, periods=periods, freq="h")
        timestamps = hours.repeat(2)
        station = np.tile(["A", "B"], periods)
        row = np.arange(len(timestamps))
        rng = np.random.default_rng(23 if split == "train" else 29)
        X = pd.DataFrame({
            "station": station,
            "wd": np.where(row % 3, "N", "E"),
            "TEMP": rng.normal(17, 4, len(row)),
            "DEWP": rng.normal(8, 2, len(row)),
            "WSPM": rng.uniform(0.5, 5, len(row)),
            "TEMP_missing": np.zeros(len(row), dtype=np.int8),
            "wd_missing": np.zeros(len(row), dtype=np.int8),
            "TEMP_DEWP_DIFF": np.zeros(len(row)),
            "RH": np.zeros(len(row)),
            "wind_u": np.zeros(len(row)),
            "wind_v": np.zeros(len(row)),
        })
        X.loc[1, "TEMP"] = np.nan
        X.loc[1, "TEMP_missing"] = 1
        features = cls.s1_features if scenario == "S1" else cls.s2_features
        if scenario == "S2":
            X["PM2.5_lag_1"] = np.maximum(0, row - 1).astype(float)
            X["PM2.5_lag_1_missing"] = np.zeros(len(row), dtype=np.int8)
            X["PM2.5_roll_mean_3"] = np.maximum(0, row - 2).astype(float)
        X = X.loc[:, features]
        y = 8.0 + row * 0.6 + X["TEMP"].fillna(0).to_numpy() * 0.3
        keys = pd.DataFrame({
            "station": station,
            "datetime": timestamps,
            "split": split,
        })
        return RandomForestDataBundle(
            X=X,
            y=np.asarray(y, dtype=np.float64),
            keys=keys,
            manifest=cls.manifest,
            timestamps=pd.DatetimeIndex(timestamps),
            preprocessor=FoldPreprocessor(features, scale=False),
            train_manifest_hours=(
                pd.DatetimeIndex(hours) if split == "train" else None
            ),
        )

    def test_baseline_exports_pipeline_metadata_metrics_and_aligned_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = save_run_outputs(
                self.baseline,
                "random_forest_S1_baseline_v1",
                output_dir=directory,
            )
            root = Path(directory)
            expected = {
                "pipeline": root / "artifacts/random_forest_S1_baseline_v1/pipeline.joblib",
                "metadata": root / "artifacts/random_forest_S1_baseline_v1/metadata.json",
                "metrics": root / "results/metrics/random_forest_S1_baseline_v1_validation.json",
                "predictions": root / "results/predictions/random_forest_S1_baseline_v1_validation.csv",
            }
            self.assertEqual(paths, expected)
            self.assertTrue(all(path.is_file() for path in paths.values()))
            self.assertFalse((root / "artifacts/random_forest_S1_baseline_v1/cv_results.csv").exists())

            metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            metrics_payload = json.loads(paths["metrics"].read_text(encoding="utf-8"))
            self.assertEqual(metadata["run_id"], "random_forest_S1_baseline_v1")
            self.assertEqual(metadata["scenario"], "S1")
            self.assertEqual(metadata["mode"], "baseline")
            self.assertEqual(metadata["data_version"], DATA_VERSION)
            self.assertEqual(metadata["git_commit"], self.baseline["metadata"]["git_commit"])
            self.assertEqual(
                metadata["fold_preprocessor_sha256"],
                self.baseline["metadata"]["fold_preprocessor_sha256"],
            )
            self.assertEqual(metadata["feature_order"], self.s1_features)
            self.assertEqual(metadata["feature_order_sha256"], feature_order_hash(self.s1_features))
            self.assertEqual(metadata["transformed_feature_count"], len(metadata["transformed_feature_names"]))
            self.assertEqual(metadata["versions"]["joblib"], joblib.__version__)
            self.assertEqual(metadata["versions"]["pyarrow"], pyarrow.__version__)
            self.assertEqual(metrics_payload["metrics"], self.baseline["metrics"])

            csv = pd.read_csv(paths["predictions"])
            self.assertEqual(csv.columns.tolist(), ["station", "timestamp", "y_true", "y_pred"])
            self.assertFalse(any(column.startswith("Unnamed:") for column in csv.columns))
            self.assertEqual(csv["station"].tolist(), self.baseline["validation_keys"]["station"].tolist())
            pd.testing.assert_series_equal(
                pd.to_datetime(csv["timestamp"]),
                pd.to_datetime(self.baseline["validation_keys"]["datetime"]).rename("timestamp"),
                check_names=True,
            )
            np.testing.assert_allclose(csv["y_true"], self.baseline["y_true"])
            np.testing.assert_allclose(csv["y_pred"], self.baseline["predictions"])
            self._assert_metrics_match(metrics_payload["metrics"], csv["y_true"], csv["y_pred"])

            loaded = load_pipeline("random_forest_S1_baseline_v1", output_dir=directory)
            self.assertIsInstance(loaded.named_steps["preprocessor"], FoldPreprocessor)
            self.assertIsInstance(loaded.named_steps["model"], RandomForestRegressor)
            check_is_fitted(loaded.named_steps["preprocessor"])
            check_is_fitted(loaded.named_steps["model"])
            np.testing.assert_allclose(
                loaded.predict(self.s1_validation.X),
                self.baseline["model"].predict(self.s1_validation.X),
            )

    def test_tuning_export_preserves_sklearn_cv_scores_and_adds_positive_rmse(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = save_run_outputs(
                self.tuning,
                "random_forest_S1_tuned_v1",
                output_dir=directory,
            )
            self.assertIn("cv_results", paths)
            self.assertTrue(paths["cv_results"].is_file())
            metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            results = pd.read_csv(paths["cv_results"])
            self.assertEqual(metadata["search"], self.tuning["metadata"]["search"])
            self.assertEqual(metadata["best_params"], self.tuning["metadata"]["best_params"])
            self.assertEqual(metadata["cv_rmse"], self.tuning["metadata"]["cv_rmse"])
            self.assertEqual(
                json.loads(paths["metrics"].read_text(encoding="utf-8"))["cv_rmse"],
                self.tuning["metadata"]["cv_rmse"],
            )
            self.assertIn("params", results)
            self.assertIn("rank_test_score", results)
            self.assertIn("mean_test_score", results)
            self.assertIn("std_test_score", results)
            self.assertIn("mean_fit_time", results)
            self.assertIn("mean_score_time", results)
            self.assertIn("mean_test_rmse", results)
            split_columns = [column for column in results if column.startswith("split") and column.endswith("_test_score")]
            self.assertTrue(split_columns)
            for score_column in ["mean_test_score", *split_columns]:
                rmse_column = score_column.replace("_test_score", "_test_rmse")
                np.testing.assert_allclose(results[rmse_column], -results[score_column])
            self.assertIn("negative clipped RMSE", metadata["cv_scoring"])
            self.assertTrue((results["mean_test_score"] <= 0).all())

    def test_s2_pipeline_feature_order_is_saved_and_predicts_from_raw_features(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = save_run_outputs(
                self.s2_baseline,
                "random_forest_S2_baseline_v1",
                output_dir=directory,
            )
            metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            pipeline = load_pipeline("random_forest_S2_baseline_v1", output_dir=directory)
            self.assertEqual(metadata["feature_order"], self.s2_features)
            self.assertEqual(
                pipeline.named_steps["preprocessor"].feature_list,
                self.s2_features,
            )
            self.assertEqual(
                pipeline.named_steps["preprocessor"].scale,
                metadata["scale"],
            )
            prediction = pipeline.predict(self.s2_validation.X)
            self.assertEqual(prediction.shape, self.s2_baseline["predictions"].shape)
            np.testing.assert_allclose(
                prediction,
                self.s2_baseline["model"].predict(self.s2_validation.X),
            )

    def test_existing_run_id_outputs_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = save_run_outputs(
                self.baseline,
                "random_forest_S1_baseline_v1",
                output_dir=directory,
            )
            before = {name: path.read_bytes() for name, path in paths.items()}
            with self.assertRaises(FileExistsError):
                save_run_outputs(
                    self.baseline,
                    "random_forest_S1_baseline_v1",
                    output_dir=directory,
                )
            self.assertEqual(before, {name: path.read_bytes() for name, path in paths.items()})

    def test_rejects_invalid_or_mismatched_run_ids(self):
        for run_id in (
            "../escape",
            "random_forest_S1_../escape",
            "random_forest_S1_bad/name",
            "random_forest_S1_bad.name",
            "random_forest_S2_baseline_v1",
        ):
            with self.subTest(run_id=run_id), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    save_run_outputs(self.baseline, run_id, output_dir=directory)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_rejects_unfitted_and_invalid_pipelines(self):
        unfit = dict(self.baseline)
        unfit["model"] = Pipeline([
            ("preprocessor", FoldPreprocessor(self.s1_features, scale=False)),
            ("model", RandomForestRegressor(n_estimators=2)),
        ])
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(NotFittedError):
            save_run_outputs(unfit, "random_forest_S1_unfitted_v1", output_dir=directory)

        invalid = dict(self.baseline)
        invalid["model"] = RandomForestRegressor(n_estimators=2)
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(TypeError):
            save_run_outputs(invalid, "random_forest_S1_invalid_v1", output_dir=directory)

    def test_rejects_misaligned_keys_targets_and_predictions(self):
        cases = []
        short_keys = dict(self.baseline)
        short_keys["validation_keys"] = self.baseline["validation_keys"].iloc[:-1]
        cases.append(short_keys)
        short_truth = dict(self.baseline)
        short_truth["y_true"] = self.baseline["y_true"][:-1]
        cases.append(short_truth)
        short_predictions = dict(self.baseline)
        short_predictions["predictions"] = self.baseline["predictions"][:-1]
        cases.append(short_predictions)

        for result in cases:
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    save_run_outputs(
                        result,
                        "random_forest_S1_bad_alignment_v1",
                        output_dir=directory,
                    )
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_rejects_invalid_predictions_targets_keys_metrics_and_metadata(self):
        cases = []
        negative_prediction = dict(self.baseline)
        negative_prediction["predictions"] = self.baseline["predictions"].copy()
        negative_prediction["predictions"][0] = -1.0
        cases.append(negative_prediction)
        nonfinite_prediction = dict(self.baseline)
        nonfinite_prediction["predictions"] = self.baseline["predictions"].copy()
        nonfinite_prediction["predictions"][0] = np.inf
        cases.append(nonfinite_prediction)
        negative_truth = dict(self.baseline)
        negative_truth["y_true"] = self.baseline["y_true"].copy()
        negative_truth["y_true"][0] = -1.0
        cases.append(negative_truth)
        missing_key = dict(self.baseline)
        missing_key["validation_keys"] = self.baseline["validation_keys"].copy()
        missing_key["validation_keys"].loc[0, "station"] = None
        cases.append(missing_key)
        duplicate_key = dict(self.baseline)
        duplicate_key["validation_keys"] = self.baseline["validation_keys"].copy()
        duplicate_key["validation_keys"].loc[1, ["station", "datetime"]] = (
            duplicate_key["validation_keys"].loc[0, ["station", "datetime"]]
        )
        cases.append(duplicate_key)
        invalid_metrics = dict(self.baseline)
        invalid_metrics["metrics"] = dict(self.baseline["metrics"], rmse=np.nan)
        cases.append(invalid_metrics)
        invalid_metadata = dict(self.baseline)
        invalid_metadata["metadata"] = dict(self.baseline["metadata"], invalid_number=np.inf)
        cases.append(invalid_metadata)

        for result in cases:
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises((ValueError, TypeError)):
                    save_run_outputs(
                        result,
                        "random_forest_S1_invalid_v1",
                        output_dir=directory,
                    )
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_rejects_metadata_that_disagrees_with_fitted_model(self):
        result = dict(self.baseline)
        result["metadata"] = dict(
            self.baseline["metadata"],
            model_params=dict(self.baseline["metadata"]["model_params"], n_estimators=999),
        )
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            save_run_outputs(result, "random_forest_S1_metadata_v1", output_dir=directory)

    def test_numpy_metadata_values_are_serialized_as_standard_json(self):
        result = dict(self.baseline)
        result["metadata"] = dict(
            self.baseline["metadata"],
            auxiliary={"count": np.int64(3), "values": np.array([1.5, 2.5])},
        )
        with tempfile.TemporaryDirectory() as directory:
            paths = save_run_outputs(
                result,
                "random_forest_S1_numpy_v1",
                output_dir=directory,
            )
            metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            self.assertEqual(metadata["auxiliary"], {"count": 3, "values": [1.5, 2.5]})

    @staticmethod
    def _assert_metrics_match(metrics, y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        np.testing.assert_allclose(metrics["rmse"], np.sqrt(mse))
        np.testing.assert_allclose(metrics["mae"], mean_absolute_error(y_true, y_pred))
        np.testing.assert_allclose(metrics["mse"], mse)
        np.testing.assert_allclose(metrics["r2"], r2_score(y_true, y_pred))


if __name__ == "__main__":
    unittest.main()
