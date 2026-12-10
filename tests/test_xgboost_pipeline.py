import json
import subprocess
import sys
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from air_quality.models.xgboost.data_integration import DATA_VERSION, LoadedSplit
from air_quality.models.xgboost.exports import load_model_artifact, save_model_artifact
from air_quality.models.xgboost.feature_importance import compute_gain_importance
from air_quality.models.xgboost.model import build_model
from air_quality.models.xgboost.pipeline import (
    build_pipeline,
    get_transformed_feature_names,
    train_baseline_pipeline,
    tune_pipeline,
    validate_split_pair,
)
from air_quality.models.xgboost.shap_analysis import compute_shap_analysis


class RecordingPreprocessor(TransformerMixin, BaseEstimator):
    def __init__(self, output_names=("value", "aux")):
        self.output_names = output_names

    def fit(self, X, y=None):
        self.fit_calls.append((tuple(X.index), tuple(y)))
        self.median_ = X["value"].median()
        self.categories_ = tuple(X["aux"].unique())
        return self

    def transform(self, X):
        return pd.DataFrame({
            "value": X["value"].fillna(self.median_),
            "aux": X["aux"].isin(self.categories_).astype(int),
        })

    def get_feature_names_out(self, input_features=None):
        if input_features is not None and tuple(input_features) != ("value", "aux"):
            raise ValueError("Unexpected input feature order")
        return self.output_names


class BrokenClone(RecordingPreprocessor):
    def __init__(self, output_names=("value", "aux")):
        self.output_names = list(output_names)


class NoArgumentNames(RecordingPreprocessor):
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        return super().fit(X, y)

    def get_feature_names_out(self):
        return self.output_names


class MissingNames(StandardScaler):
    get_feature_names_out = None


class XGBoostPipelineTests(unittest.TestCase):
    def setUp(self):
        hours = pd.date_range("2026-01-01", periods=16, freq="h")
        manifest = pd.DataFrame({"datetime": hours[:12], "split": "train"})
        manifest_hashes = {"tuning_contract_manifest.json": "contract", "split_manifest.csv": "hours"}
        self.train = LoadedSplit(
            pd.DataFrame({"value": np.arange(12, dtype=float), "aux": [1, 2] * 6}),
            np.arange(1, 13, dtype=float),
            pd.DataFrame({"station": "A", "datetime": hours[:12], "split": "train"}),
            "S1", "train", DATA_VERSION, ("value", "aux"), ("value",), "clip_zero",
            manifest, manifest_hashes, True, True,
        )
        self.validation = replace(
            self.train, split="validation", y=np.array([1.0, 2.0, 4.0, 5.0]),
            X=pd.DataFrame({"value": [100.0, np.nan, 200.0, 300.0], "aux": [3, 3, 4, 4]},
                           index=[100, 101, 102, 103]),
            metadata=pd.DataFrame({"station": "A", "datetime": hours[12:], "split": "validation"}),
        )
        self.fit_calls = []
        recorder = patch.object(RecordingPreprocessor, "fit_calls", self.fit_calls, create=True)
        recorder.start()
        self.addCleanup(recorder.stop)

    def test_build_pipeline_clones_without_fit_and_preserves_model_defaults(self):
        preprocessor = RecordingPreprocessor()
        pipeline = build_pipeline(preprocessor, model_params={"n_estimators": 4})
        self.assertEqual(list(pipeline.named_steps), ["preprocessor", "model"])
        self.assertIsNot(pipeline.named_steps["preprocessor"], preprocessor)
        self.assertEqual(self.fit_calls, [])
        self.assertFalse(hasattr(preprocessor, "median_"))
        params = pipeline.named_steps["model"].get_params()
        expected = build_model(n_estimators=4).get_params()
        self.assertEqual(params["n_estimators"], 4)
        self.assertEqual(params["objective"], expected["objective"])
        self.assertEqual(params["random_state"], expected["random_state"])

    def test_no_argument_feature_getter_is_rejected_before_fit(self):
        for train_pipeline, options in (
            (train_baseline_pipeline, {"model_params": {"n_estimators": 1}}),
            (tune_pipeline, {"param_distributions": {"n_estimators": [1]}, "n_iter": 1}),
        ):
            with self.subTest(train_pipeline=train_pipeline.__name__), self.assertRaisesRegex(
                TypeError, "get_feature_names_out.*input_features"
            ):
                train_pipeline(self.train, self.validation, NoArgumentNames(), **options)
            self.assertEqual(self.fit_calls, [])

    def test_pipeline_gain_and_shap_use_same_names_and_raw_order_without_refit(self):
        result = train_baseline_pipeline(
            self.train, self.validation, RecordingPreprocessor(), model_params={"n_estimators": 2},
        )
        transformer = result.pipeline.named_steps["preprocessor"]
        self.assertEqual(result.transformed_feature_names, ("value", "aux"))
        with patch.object(
            transformer, "get_feature_names_out", wraps=transformer.get_feature_names_out,
        ) as getter:
            gain = compute_gain_importance(result.pipeline)
            shap = compute_shap_analysis(result.pipeline, self.validation.X, sample_size=2)
        self.assertCountEqual(gain["feature"], result.transformed_feature_names)
        self.assertEqual(shap.feature_names, result.transformed_feature_names)
        self.assertEqual(len(getter.call_args_list), 2)
        for call in getter.call_args_list:
            self.assertEqual(tuple(call.args[0]), self.train.feature_names)
        self.assertEqual(len(self.fit_calls), 1)

    def test_actual_transformed_dataframe_order_is_checked(self):
        result = train_baseline_pipeline(
            self.train, self.validation, RecordingPreprocessor(), model_params={"n_estimators": 1},
        )
        transformer = result.pipeline.named_steps["preprocessor"]
        reordered = transformer.transform(self.train.X.iloc[:1])[["aux", "value"]]
        with patch.object(transformer, "transform", return_value=reordered):
            with self.assertRaisesRegex(ValueError, "sırasıyla"):
                get_transformed_feature_names(result.pipeline, self.train.X)

    def test_missing_invalid_and_uncloneable_preprocessors_are_rejected(self):
        for preprocessor, error in ((None, ValueError), (object(), TypeError), (BrokenClone(), ValueError)):
            with self.subTest(preprocessor=type(preprocessor)), self.assertRaises(error):
                build_pipeline(preprocessor)

    def test_split_contract_mismatches_are_rejected_before_fit(self):
        for changes, message in (
            ({"scenario": "S2"}, "scenario"),
            ({"data_version": "other"}, "data_version"),
            ({"source_sha256": {**self.train.source_sha256, "split_manifest.csv": "bad"}}, "contract_id"),
            ({"feature_names": ("aux", "value")}, "feature_names"),
            ({"numeric_predictors": ()}, "numeric_predictors"),
            ({"prediction_policy": "raw"}, "prediction_policy"),
            ({"allow_boundary_history": False}, "allow_boundary_history"),
            ({"use_lagged_pm25": False}, "use_lagged_pm25"),
            ({"split": "test"}, "validation"),
            ({"y": self.validation.y[:-1]}, "satır sayıları"),
            ({"X": self.validation.X[["aux", "value"]]}, "özellik sırası"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                train_baseline_pipeline(
                    self.train, replace(self.validation, **changes), RecordingPreprocessor()
                )
        self.assertEqual(self.fit_calls, [])

    def test_chronological_separation_uses_full_train_manifest(self):
        # Train'in son saatinde gözlenen hedef olmasa bile validation bu saati kullanamaz.
        train = replace(
            self.train, X=self.train.X.iloc[:-1], y=self.train.y[:-1],
            metadata=self.train.metadata.iloc[:-1],
        )
        metadata = self.validation.metadata.copy()
        metadata.loc[0, "datetime"] = train.train_manifest["datetime"].iloc[-1]
        with self.assertRaisesRegex(ValueError, "Kronolojik"):
            validate_split_pair(train, replace(self.validation, metadata=metadata))

    def test_baseline_preserves_negative_predictions_and_scores_only_clipped_values(self):
        original = RecordingPreprocessor()
        with patch(
            "air_quality.models.xgboost.pipeline.build_model",
            side_effect=lambda **params: build_model(**params).set_params(base_score=-4),
        ):
            result = train_baseline_pipeline(
                self.train, self.validation, original,
                model_params={"n_estimators": 1, "learning_rate": 0},
            )
        self.assertEqual(self.fit_calls, [(tuple(self.train.X.index), tuple(self.train.y))])
        fitted = result.pipeline.named_steps["preprocessor"]
        self.assertEqual(fitted.median_, self.train.X["value"].median())
        self.assertEqual(fitted.categories_, (1, 2))
        self.assertFalse(hasattr(original, "median_"))
        np.testing.assert_array_equal(result.raw_predictions, [-4] * 4)
        np.testing.assert_array_equal(result.evaluation_predictions, [0] * 4)
        self.assertAlmostEqual(result.regression_metrics["rmse"], np.sqrt(11.5))
        self.assertEqual(result.regression_metrics["mae"], 3.0)
        self.assertEqual(result.regression_metrics["mse"], 11.5)
        self.assertAlmostEqual(result.regression_metrics["r2"], 1 - 46 / 10)
        self.assertEqual(result.transformed_feature_names, ("value", "aux"))
        self.assertIsNone(result.optimization_seconds)
        self.assertGreaterEqual(result.training_seconds, 0)
        self.assertGreaterEqual(result.prediction_seconds, 0)

    def test_tuning_fits_each_fold_and_refits_without_using_outer_validation_labels(self):
        options = {
            "param_distributions": {"n_estimators": [2, 3]}, "n_iter": 2, "n_splits": 2,
        }
        original = RecordingPreprocessor()
        result = tune_pipeline(self.train, self.validation, original, **options)
        fold_fits = [(tuple(range(n)), tuple(self.train.y[:n])) for n in (4, 8)]
        self.assertCountEqual(self.fit_calls[:-1], fold_fits * 2)
        self.assertEqual(self.fit_calls[-1], (tuple(self.train.X.index), tuple(self.train.y)))
        self.assertFalse(hasattr(original, "median_"))
        self.assertIn(result.best_params["model__n_estimators"], (2, 3))
        self.assertGreaterEqual(result.best_cv_rmse, 0)
        self.assertGreaterEqual(result.optimization_seconds, result.training_seconds)
        changed = replace(self.validation, y=self.validation.y + 500)
        second = tune_pipeline(self.train, changed, original, **options)
        self.assertEqual(result.best_params, second.best_params)
        self.assertEqual(result.best_cv_rmse, second.best_cv_rmse)
        np.testing.assert_array_equal(result.raw_predictions, second.raw_predictions)
        self.assertNotEqual(result.regression_metrics["rmse"], second.regression_metrics["rmse"])

    def test_missing_duplicate_short_or_reordered_transformed_names_are_rejected(self):
        for preprocessor, message in (
            (MissingNames(), "get_feature_names_out"),
            (RecordingPreprocessor(("value",)), "sayısı"),
            (RecordingPreprocessor(("value", "value")), "benzersiz"),
            (RecordingPreprocessor(("aux", "value")), "sırasıyla"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                train_baseline_pipeline(self.train, self.validation, preprocessor,
                                        model_params={"n_estimators": 1})

    def test_named_pipeline_predictions_survive_artifact_and_fresh_process_round_trip(self):
        validation = replace(self.validation, X=self.validation.X.fillna(0))
        result = train_baseline_pipeline(self.train, validation, StandardScaler(),
                                         model_params={"n_estimators": 2})
        run_id = "xgboost_S1_pipeline_test"
        with TemporaryDirectory() as directory:
            save_model_artifact(
                result.pipeline, run_id=run_id, scenario="S1", artifacts_dir=directory,
                feature_names=self.train.feature_names,
            )
            restored = load_model_artifact(run_id, artifacts_dir=directory)
            np.testing.assert_array_equal(restored.predict(validation.X), result.raw_predictions)
            self.assertEqual(get_transformed_feature_names(restored, self.train.X), ("value", "aux"))
            code = (
                "import json, sys, pandas as pd; "
                "from air_quality.models.xgboost.exports import load_model_artifact; "
                "model = load_model_artifact(sys.argv[1], artifacts_dir=sys.argv[2]); "
                "X = pd.DataFrame(json.loads(sys.argv[3])); "
                "print(json.dumps(model.predict(X).tolist()))"
            )
            completed = subprocess.run(
                [sys.executable, "-B", "-c", code, run_id, directory,
                 json.dumps(validation.X.to_dict(orient="list"))],
                check=True, capture_output=True, text=True,
            )
            np.testing.assert_array_equal(json.loads(completed.stdout), result.raw_predictions)


if __name__ == "__main__":
    unittest.main()
