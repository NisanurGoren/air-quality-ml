import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from air_quality.models.xgboost.evaluation import evaluate_air_quality, evaluate_regression, pm25_to_levels
from air_quality.models.xgboost.exports import (
    load_model_artifact,
    save_evaluation_outputs,
    save_model_artifact,
)
from air_quality.models.xgboost.model import build_model, load_model
from air_quality.models.xgboost.rolling_evaluation import evaluate_rolling_averages


class XGBoostExportTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.results = self.root / "results"
        self.artifacts = self.root / "artifacts"
        self.metadata = pd.DataFrame({
            "station": ["B", "A", "A"],
            "datetime": ["2026-01-01 02:00", "2026-01-01 01:00", "2026-01-01 00:00"],
        }, index=[8, 3, 8])
        self.actual = np.array([9.05, 35.45, 225.5])
        self.predicted = np.array([9.1, 35.5, 120.75])

    def export(self, **changes):
        options = {
            "run_id": "xgboost_S1_v1",
            "scenario": "S1",
            "split": "validation",
            "metadata": self.metadata,
            "y_true": self.actual,
            "y_pred": self.predicted,
            "output_dir": self.results,
        }
        return save_evaluation_outputs(**(options | changes))

    def test_paths_csv_order_raw_values_and_class_labels(self):
        scenarios = (("xgboost_S1_v1", "S1", "validation"), ("xgboost_S2_v1", "S2", "test"))
        for run_id, scenario, split in scenarios:
            with self.subTest(scenario=scenario, split=split):
                metrics, predictions = self.export(run_id=run_id, scenario=scenario, split=split)
                self.assertEqual(metrics, self.results / "metrics" / f"{run_id}_{split}.json")
                self.assertEqual(predictions, self.results / "predictions" / f"{run_id}_{split}.csv")
                saved = pd.read_csv(predictions)
                self.assertEqual(
                    list(saved), ["station", "timestamp", "y_true", "y_pred", "level_true", "level_pred"]
                )
                self.assertEqual(saved["station"].tolist(), ["B", "A", "A"])
                self.assertEqual(saved["timestamp"].tolist(), [
                    "2026-01-01 02:00:00", "2026-01-01 01:00:00", "2026-01-01 00:00:00"
                ])
                np.testing.assert_array_equal(saved["y_true"], self.actual)
                np.testing.assert_array_equal(saved["y_pred"], self.predicted)
                self.assertEqual(saved["level_true"].tolist(), [0, 1, 5])
                self.assertEqual(saved["level_pred"].tolist(), [1, 2, 3])
                payload = json.loads(metrics.read_text(encoding="utf-8"))
                self.assertEqual(
                    [payload["run_id"], payload["scenario"], payload["split"], payload["model"]],
                    [run_id, scenario, split, "XGBoost"],
                )
                self.assertIsNone(payload["regression_metrics"])

    def test_json_preserves_numpy_metrics_r2_null_and_metadata(self):
        self.metadata = self.metadata.iloc[:1].rename(columns={"datetime": "timestamp"})
        actual, predicted = self.actual[:1], self.predicted[:1]
        regression = evaluate_regression(actual, predicted)
        regression["rmse"] = np.float32(regression["rmse"])
        quality = evaluate_air_quality(actual, predicted)
        quality["per_class"] = {np.int64(key): value for key, value in quality["per_class"].items()}
        metrics, _ = self.export(
            y_true=actual, y_pred=predicted, regression_metrics=regression, air_quality_metrics=quality,
            data_version="gözlem-v1", feature_names=["z", "a"],
            model_parameters={"max_depth": np.int64(4), "flags": np.array([True, False])},
            dependency_versions={"xgboost": "test-version"},
            training_seconds=np.float64(0.25), prediction_seconds=0.03,
            optimization_seconds=0.5, best_cv_rmse=1.5,
        )
        payload = json.loads(metrics.read_text(encoding="utf-8"))
        self.assertEqual(payload["n_samples"], 1)
        self.assertIsNone(payload["regression_metrics"]["r2"])
        self.assertAlmostEqual(payload["regression_metrics"]["rmse"], 0.05)
        self.assertEqual(payload["air_quality_metrics"]["confusion_matrix"], quality["confusion_matrix"].tolist())
        self.assertEqual(payload["air_quality_metrics"]["per_class"]["0"]["support"], 1)
        self.assertEqual(payload["feature_names"], ["z", "a"])
        self.assertEqual(payload["data_version"], "gözlem-v1")
        self.assertEqual(payload["model_parameters"], {"max_depth": 4, "flags": [True, False]})
        self.assertEqual(payload["dependency_versions"], {"xgboost": "test-version"})
        for key, value in {
            "training_seconds": 0.25, "prediction_seconds": 0.03,
            "optimization_seconds": 0.5, "best_cv_rmse": 1.5,
        }.items():
            self.assertEqual(payload[key], value)
        self.assertEqual(payload["policies"]["class_conversion"], "truncate_to_one_decimal")
        self.assertIsNone(payload["rolling_24h"])

    def test_rolling_metrics_are_separate_from_hourly_metrics(self):
        metadata = pd.DataFrame({
            "station": "A", "datetime": pd.date_range("2026-01-01", periods=24, freq="h"),
            "split": "validation",
        })
        actual = np.full(24, 10.0)
        predicted = np.tile([5.0, 15.0], 12)
        rolling = evaluate_rolling_averages(metadata, actual, predicted)
        metrics, _ = self.export(
            metadata=metadata, y_true=actual, y_pred=predicted, rolling=rolling,
            regression_metrics=evaluate_regression(actual, predicted),
            air_quality_metrics=evaluate_air_quality(actual, predicted),
        )
        payload = json.loads(metrics.read_text(encoding="utf-8"))
        self.assertEqual(payload["regression_metrics"]["rmse"], 5)
        self.assertEqual(payload["air_quality_metrics"]["accuracy"], 0.5)
        averaged = payload["rolling_24h"]
        self.assertEqual(averaged["total_observations"], 24)
        self.assertEqual(averaged["valid_windows"], 1)
        self.assertEqual(averaged["regression_metrics"]["rmse"], 0)
        self.assertIsNone(averaged["regression_metrics"]["r2"])
        self.assertEqual(averaged["air_quality_metrics"]["accuracy"], 1)
        with self.assertRaisesRegex(ValueError, "24 saatlik"):
            self.export(rolling=rolling)
        with self.assertRaisesRegex(ValueError, "anahtarları"):
            self.export(
                metadata=metadata.assign(station="B"), y_true=actual, y_pred=predicted,
                rolling=rolling,
            )

    def test_invalid_identifiers_and_splits_do_not_create_files(self):
        for options in (
            {"run_id": "../xgboost_S1_v1"}, {"run_id": "xgboost_S1_.."},
            {"scenario": "S3"}, {"scenario": "S2"}, {"split": "train"},
            {"metadata": self.metadata.assign(split="test")},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.export(**options)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_shared_policy_round_trips_float32_labels_and_validates_metadata(self):
        actual = np.full(24, 35.4, dtype=np.float32)
        raw = np.tile(np.array([-1.0, 35.4], dtype=np.float32), 12)
        predicted = raw.clip(0)
        metadata = pd.DataFrame({
            "station": "A", "datetime": pd.date_range("2026-01-01", periods=24, freq="h"),
            "split": "validation",
        })
        policy = "shared_upper_inclusive"
        rolling = evaluate_rolling_averages(
            metadata, actual, raw, min_periods=18, prediction_policy="clip_zero", class_policy=policy,
        )
        options = dict(
            metadata=metadata, y_true=actual, y_pred=predicted, raw_predictions=raw,
            class_policy=policy, prediction_policy="clip_zero", rolling=rolling,
        )
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.export(**options, experiment_metadata={"rolling_min_periods": 24})
        with self.assertRaisesRegex(ValueError, "Sınıf metrikleri"):
            self.export(**options, air_quality_metrics=evaluate_air_quality(actual, predicted))
        with self.assertRaisesRegex(ValueError, "politikaları"):
            self.export(**(options | {"rolling": evaluate_rolling_averages(metadata, actual, raw)}))
        quality = evaluate_air_quality(actual, predicted, class_policy=policy)
        metrics, predictions = self.export(**options, air_quality_metrics=quality)
        csv = pd.read_csv(predictions, float_precision="round_trip")
        np.testing.assert_array_equal(csv.level_true, pm25_to_levels(csv.y_true, class_policy=policy))
        np.testing.assert_array_equal(csv.level_pred, pm25_to_levels(csv.y_pred, class_policy=policy))
        self.assertTrue(csv.level_true.eq(2).all())
        self.assertTrue(csv.level_pred.iloc[1::2].eq(2).all())
        payload = json.loads(metrics.read_text(encoding="utf-8"))
        self.assertEqual(payload["policies"]["class_conversion"], policy)
        self.assertEqual(payload["policies"]["rolling_24h_coverage"], "18_paired_hours_within_same_split")
        self.assertEqual(payload["rolling_24h"]["min_periods"], 18)
        self.assertEqual(payload["rolling_24h"]["valid_windows"], 7)
        self.assertEqual(payload["rolling_24h"]["coverage_ratio"], 7 / 24)
        np.testing.assert_array_equal(payload["air_quality_metrics"]["confusion_matrix"], quality["confusion_matrix"])

    def test_invalid_rows_and_negative_values_do_not_create_files(self):
        duplicate = pd.concat([self.metadata.iloc[:1], self.metadata.iloc[:2]])
        for options, message in (
            ({"metadata": duplicate}, "yinelenen"),
            ({"metadata": self.metadata.assign(datetime=None)}, "saat"),
            ({"y_true": [9, 20]}, "satır"),
            ({"y_pred": [1, 2, np.inf]}, "sonlu"),
            ({"y_true": [1, 2, np.nan]}, "sonlu"),
            ({"y_pred": [1, 2, -1]}, "Negatif tahmin"),
            ({"y_true": [1, 2, -1]}, "Negatif gerçek"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.export(**options)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_metrics_do_not_create_files(self):
        for metrics in (
            {"regression_metrics": {"rmse": "1"}},
            {"regression_metrics": {"rmse": np.inf}},
            {"regression_metrics": {"r2": np.nan}},
            {"training_seconds": -1},
            {"model_parameters": {"unsafe": np.array([np.nan])}},
            {"air_quality_metrics": evaluate_air_quality(self.actual, self.predicted)
             | {"confusion_matrix": np.zeros((2, 2), dtype=int)}},
        ):
            with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                self.export(**metrics)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_output_is_preserved_even_if_its_pair_is_missing(self):
        metrics, predictions = self.export()
        original = predictions.read_bytes()
        metrics.unlink()
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(predictions.read_bytes(), original)
        self.assertFalse(metrics.exists())

    def test_publication_error_rolls_back_only_new_outputs(self):
        real_link = os.link

        def fail_second_file(staged, target):
            if target.suffix == ".csv":
                raise OSError("simulated publication failure")
            return real_link(staged, target)

        with patch("air_quality.models.xgboost.exports.os.link", side_effect=fail_second_file):
            with self.assertRaisesRegex(OSError, "simulated"):
                self.export()
        self.assertFalse(any(path.is_file() for path in self.results.rglob("*")))
        self.export()

    def test_model_and_pipeline_round_trip_preserve_predictions(self):
        X = pd.DataFrame({"z": [0, 1, 2, 3], "a": [4, 3, 2, 1]})
        y = [9, 22, 26, 37]
        models = {
            "S1": build_model(n_estimators=3),
            "S2": make_pipeline(StandardScaler(), build_model(n_estimators=3)),
        }
        for scenario, model in models.items():
            with self.subTest(scenario=scenario):
                run_id = f"xgboost_{scenario}_v1"
                model.fit(X, y)
                model_path, metadata_path = save_model_artifact(
                    model, run_id=run_id, scenario=scenario, artifacts_dir=self.artifacts,
                    data_version="v1", feature_names=list(X), model_parameters={"n_estimators": 3},
                )
                self.assertEqual(model_path, self.artifacts / run_id / "model.joblib")
                self.assertEqual(metadata_path, self.artifacts / run_id / "metadata.json")
                restored = load_model_artifact(run_id, artifacts_dir=self.artifacts)
                self.assertIsInstance(restored, type(model))
                np.testing.assert_array_equal(restored.predict(X), model.predict(X))
                if scenario == "S1":
                    np.testing.assert_array_equal(load_model(model_path).predict(X), model.predict(X))
                else:
                    np.testing.assert_array_equal(
                        restored.named_steps["standardscaler"].mean_, [1.5, 2.5]
                    )
                payload = json.loads(metadata_path.read_text(encoding="utf-8"))
                self.assertEqual(payload["feature_names"], ["z", "a"])
                self.assertEqual(payload["data_version"], "v1")
                self.assertEqual(payload["model_parameters"], {"n_estimators": 3})
                with self.assertRaises(FileExistsError):
                    save_model_artifact(
                        model, run_id=run_id, scenario=scenario, artifacts_dir=self.artifacts
                    )

    def test_unfitted_models_and_pipeline_steps_create_no_artifacts(self):
        fitted = build_model(n_estimators=1).fit(np.arange(6).reshape(3, 2), [1, 2, 3])
        for estimator in (build_model(), make_pipeline(StandardScaler(), fitted)):
            with self.subTest(estimator=type(estimator)), self.assertRaises(NotFittedError):
                save_model_artifact(
                    estimator, run_id="xgboost_S1_v1", scenario="S1", artifacts_dir=self.artifacts
                )
        self.assertFalse(self.artifacts.exists())

    def test_inputs_are_preserved(self):
        metadata, actual, predicted = self.metadata.copy(), self.actual.copy(), self.predicted.copy()
        feature_names = ["z", "a"]
        quality = evaluate_air_quality(actual, predicted)
        matrix = quality["confusion_matrix"].copy()
        self.export(feature_names=feature_names, air_quality_metrics=quality)
        pd.testing.assert_frame_equal(metadata, self.metadata)
        np.testing.assert_array_equal(actual, self.actual)
        np.testing.assert_array_equal(predicted, self.predicted)
        np.testing.assert_array_equal(quality["confusion_matrix"], matrix)
        self.assertEqual(feature_names, ["z", "a"])


if __name__ == "__main__":
    unittest.main()
