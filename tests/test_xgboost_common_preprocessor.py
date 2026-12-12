import json
import subprocess
import sys
import unittest
from dataclasses import replace
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error

from air_quality.features.fold_preprocessor import FoldPreprocessor, WIND_MISSING
from air_quality.models.xgboost.cv import build_time_series_cv
from air_quality.models.xgboost.data_integration import DATA_VERSION, LoadedSplit
from air_quality.models.xgboost.exports import load_model_artifact, save_model_artifact
from air_quality.models.xgboost.feature_importance import (
    compute_gain_importance,
    compute_permutation_importance,
)
from air_quality.models.xgboost.model import build_model
from air_quality.models.xgboost.pipeline import train_baseline_pipeline, tune_pipeline
from air_quality.models.xgboost.shap_analysis import compute_shap_analysis


class XGBoostCommonPreprocessorTests(unittest.TestCase):
    def setUp(self):
        hours = pd.date_range("2026-01-01", periods=16, freq="h")
        X = pd.DataFrame({
            "station": ["A", "B"] * 6,
            "wd": ["N", "E", None, "E"] * 3,
            "TEMP": [10.0, 20.0, np.nan, 20.0] * 3,
            "DEWP": [5.0, 10.0] * 6,
            "WSPM": [2.0, 4.0] * 6,
            "SO2": np.nan,
            "TEMP_missing": [0, 0, 1, 0] * 3,
            "wd_missing": [0, 0, 1, 0] * 3,
            "TEMP_DEWP_DIFF": -999.0,
            "RH": -999.0,
            "wind_u": -999.0,
            "wind_v": -999.0,
            "PM2.5_lag_1": [1.0, 9.0, np.nan, 11.0] * 3,
            "PM2.5_roll_mean_3": [3.0, 13.0] * 6,
        }, index=np.arange(20, 32))
        features = tuple(X.columns)
        self.train = LoadedSplit(
            X, np.arange(1, 13, dtype=float),
            pd.DataFrame({"station": X.station.to_numpy(), "datetime": hours[:12], "split": "train"}),
            "S2", "train", DATA_VERSION, features, ("TEMP", "DEWP", "WSPM", "SO2"), "clip_zero",
            pd.DataFrame({"datetime": hours[:12], "split": "train"}),
            {"tuning_contract_manifest.json": "contract", "split_manifest.csv": "hours"},
            True, True,
        )
        val_X = X.iloc[:4].copy().set_axis([90, 70, 80, 60])
        val_X["station"] = ["A", "unknown", "A", "B"]
        val_X["wd"] = ["N", "SW", None, "E"]
        val_X["TEMP"] = [np.nan, np.nan, 200.0, 40.0]
        val_X["DEWP"] = [np.nan, 5.0, 5.0, 10.0]
        val_X["WSPM"] = [np.nan, 300.0, 400.0, 4.0]
        val_X["PM2.5_lag_1"] = [np.nan, np.nan, 123.0, 456.0]
        val_X["PM2.5_roll_mean_3"] = [np.nan, np.nan, 321.0, 654.0]
        self.validation = replace(
            self.train, X=val_X, y=np.array([20.0, 70.0, 30.0, 60.0]), split="validation",
            metadata=pd.DataFrame({
                "station": val_X.station.to_numpy(), "datetime": hours[12:], "split": "validation",
            }),
        )
        self.preprocessor = FoldPreprocessor(feature_list=features, scale=False)

    def test_clone_imputation_order_and_immutable_inputs(self):
        transformer = clone(self.preprocessor)
        self.assertIsNot(transformer, self.preprocessor)
        with self.assertRaises(NotFittedError):
            transformer.transform(self.train.X)
        train, validation = self.train.X.copy(deep=True), self.validation.X.copy(deep=True)
        train_y, val_y = self.train.y.copy(), self.validation.y.copy()
        transformer.fit(self.train.X)
        train_out = transformer.transform(self.train.X)
        output = transformer.transform(self.validation.X)
        self.assertFalse(hasattr(self.preprocessor, "feature_names_out_"))
        self.assertIsNone(transformer.scaler_)
        self.assertEqual(tuple(output), tuple(transformer.get_feature_names_out(train.columns)))
        self.assertEqual(tuple(train_out), tuple(output))
        self.assertTrue(output.columns.is_unique)
        np.testing.assert_array_equal(output["TEMP"], [10, 20, 200, 40])
        np.testing.assert_array_equal(output["SO2"], [0, 0, 0, 0])
        np.testing.assert_array_equal(output["TEMP_missing"], [0, 0, 1, 0])
        np.testing.assert_array_equal(output["PM2.5_lag_1"], [1, 9, 123, 456])
        np.testing.assert_array_equal(output["PM2.5_roll_mean_3"], [3, 8, 321, 654])
        pd.testing.assert_frame_equal(self.train.X, train)
        pd.testing.assert_frame_equal(self.validation.X, validation)
        np.testing.assert_array_equal(self.train.y, train_y)
        np.testing.assert_array_equal(self.validation.y, val_y)
        # Bu transformer indeks etiketlerini sıfırlar, konumsal sırayı korur.
        self.assertEqual(list(output.index), [0, 1, 2, 3])
        self.assertEqual(list(zip(output["PM2.5_lag_1"], self.validation.y)), [
            (1, 20), (9, 70), (123, 30), (456, 60),
        ])

    def test_derived_meteorology_and_training_only_categories(self):
        train = self.train.X.drop(columns="TEMP_missing")
        validation = self.validation.X.drop(columns="TEMP_missing")
        transformer = FoldPreprocessor(feature_list=self.train.feature_names, scale=False).fit(train)
        output = transformer.transform(validation)
        rh = 100 * exp(17.67 * 5 / (5 + 243.5) - 17.67 * 10 / (10 + 243.5))
        np.testing.assert_allclose(
            output.loc[0, ["TEMP_DEWP_DIFF", "RH", "wind_u", "wind_v"]].astype(float),
            [5, rh, 0, -2], atol=1e-12,
        )
        np.testing.assert_array_equal(output[["wind_u", "wind_v"]].iloc[2], [0, 0])
        np.testing.assert_allclose(output[["wind_u", "wind_v"]].iloc[3], [-4, 0], atol=1e-12)
        np.testing.assert_array_equal(output["TEMP_missing"], [1, 1, 0, 0])
        self.assertEqual(transformer.ohe_.handle_unknown, "ignore")
        self.assertEqual([set(values) for values in transformer.ohe_.categories_],
                         [{"A", "B"}, {"N", "E", WIND_MISSING}])
        one_hot = transformer.ohe_.get_feature_names_out(transformer.cat_cols_)
        self.assertEqual(output.loc[1, one_hot].sum(), 0)
        self.assertEqual(output.loc[2, f"wd_{WIND_MISSING}"], 1)
        np.testing.assert_array_equal(output["wd_missing"], [0, 0, 1, 0])

    def test_baseline_explanations_and_name_validation(self):
        with patch(
            "air_quality.models.xgboost.pipeline.build_model",
            side_effect=lambda **params: build_model(**params).set_params(base_score=-3),
        ):
            result = train_baseline_pipeline(
                self.train, self.validation, self.preprocessor,
                model_params={"n_estimators": 1, "learning_rate": 0},
            )
        pipeline = result.pipeline
        X, y = self.validation.X, self.validation.y
        self.assertFalse(hasattr(pipeline, "feature_names_in_"))
        self.assertFalse(hasattr(pipeline, "n_features_in_"))
        self.assertEqual(pipeline._raw_feature_names, self.train.feature_names)
        np.testing.assert_array_equal(result.raw_predictions, [-3] * len(y))
        np.testing.assert_array_equal(result.evaluation_predictions, [0] * len(y))
        for name, metric in (
            ("rmse", root_mean_squared_error), ("mae", mean_absolute_error),
            ("mse", mean_squared_error), ("r2", r2_score),
        ):
            self.assertAlmostEqual(result.regression_metrics[name], metric(y, result.evaluation_predictions))
        transformer = pipeline.named_steps["preprocessor"]
        with (
            patch.object(FoldPreprocessor, "fit", side_effect=AssertionError("unexpected refit")),
            patch.object(transformer, "get_feature_names_out", wraps=transformer.get_feature_names_out) as getter,
        ):
            gain = compute_gain_importance(pipeline)
            permutation = compute_permutation_importance(
                pipeline, X, y, feature_names=self.train.feature_names, n_repeats=2,
                prediction_policy="clip_zero",
            )
            shap = compute_shap_analysis(pipeline, X, input_feature_names=self.train.feature_names)
        self.assertEqual([call.args[0] for call in getter.call_args_list], [self.train.feature_names] * 2)
        self.assertCountEqual(gain.feature, result.transformed_feature_names)
        self.assertCountEqual(permutation.importance.feature, self.train.feature_names)
        self.assertEqual(shap.feature_names, result.transformed_feature_names)
        self.assertTrue(shap.additivity_passed)
        np.testing.assert_allclose(shap.base_values + shap.shap_values.sum(axis=1), result.raw_predictions)
        with self.assertRaises(ValueError):
            compute_shap_analysis(pipeline, X.iloc[:, ::-1], input_feature_names=self.train.feature_names)
        with self.assertRaises(ValueError):
            compute_gain_importance(pipeline, feature_names=result.transformed_feature_names[::-1])

    def test_tuning_fits_only_chronological_fold_training_and_refit(self):
        fit_rows = []
        original_fit = FoldPreprocessor.fit

        def record(transformer, X, y=None):
            fit_rows.append(tuple(X.index))
            return original_fit(transformer, X, y)

        folds = build_time_series_cv(self.train.metadata, self.train.train_manifest, n_splits=2)
        expected = [tuple(self.train.X.index[rows]) for rows, _ in folds]
        with patch.object(FoldPreprocessor, "fit", record):
            result = tune_pipeline(
                self.train, self.validation, self.preprocessor,
                param_distributions={"n_estimators": [2], "max_depth": [2]},
                n_iter=1, n_splits=2, n_jobs=1,
            )
        self.assertEqual(fit_rows, [*expected, tuple(self.train.X.index)])
        self.assertEqual(result.best_params, {"model__n_estimators": 2, "model__max_depth": 2})
        self.assertTrue(np.isfinite(result.best_cv_rmse))
        self.assertTrue(np.isfinite(result.raw_predictions).all())
        np.testing.assert_array_equal(result.evaluation_predictions, result.raw_predictions.clip(0))

    def test_explanations_enforce_the_saved_raw_schema(self):
        pipeline = train_baseline_pipeline(
            self.train, self.validation, self.preprocessor, model_params={"n_estimators": 2},
        ).pipeline
        X, y = self.validation.X, self.validation.y
        names = self.train.feature_names
        for explain in (
            lambda data, names=None: compute_permutation_importance(
                pipeline, data, y, feature_names=names, n_repeats=1,
            ),
            lambda data, names=None: compute_shap_analysis(pipeline, data, input_feature_names=names),
        ):
            explain(X)
            explain(X.to_numpy(), names)
            for invalid, explicit in (
                (X.iloc[:, ::-1], None), (X.iloc[:, ::-1], names[::-1]),
                (X.iloc[:, :-1], None), (X.assign(extra=0), None),
                (X.set_axis([names[0]] * len(names), axis=1), None),
                (X.to_numpy(), None), (X, names[::-1]),
                (X.rename(columns={"SO2": "PM2.5"}), None),
            ):
                with self.subTest(columns=getattr(invalid, "columns", None), names=explicit):
                    with self.assertRaises(ValueError):
                        explain(invalid, explicit)
        correct = compute_shap_analysis(
            pipeline, X, background=self.train.X, background_split="train",
        )
        self.assertTrue(correct.additivity_passed)
        with self.assertRaisesRegex(ValueError, "sırası"):
            compute_shap_analysis(
                pipeline, X, background=self.train.X.iloc[:, ::-1], background_split="train",
            )
        pipeline[0].feature_names_in_ = np.array(names[::-1])
        with self.assertRaisesRegex(ValueError, "Kayıtlı ham"):
            compute_gain_importance(pipeline)

    def test_joblib_pipeline_in_new_python_process(self):
        result = train_baseline_pipeline(
            self.train, self.validation, self.preprocessor, model_params={"n_estimators": 3},
        )
        with TemporaryDirectory() as directory:
            run_id = "xgboost_S2_common_synthetic"
            model, _ = save_model_artifact(
                result.pipeline, run_id=run_id, scenario="S2", data_version=DATA_VERSION,
                feature_names=self.train.feature_names, artifacts_dir=directory,
            )
            frame = Path(directory) / "input.joblib"
            joblib.dump(self.validation.X, frame)
            restored = load_model_artifact(run_id, artifacts_dir=directory)
            np.testing.assert_array_equal(restored.predict(self.validation.X), result.raw_predictions)
            self.assertEqual(restored._raw_feature_names, self.train.feature_names)
            with self.assertRaises(ValueError):
                compute_shap_analysis(restored, self.validation.X.iloc[:, ::-1])
            process = subprocess.run(
                [sys.executable, "-B", "-c",
                 "import json, joblib, sys; "
                 "estimator = joblib.load(sys.argv[1]); X = joblib.load(sys.argv[2]); "
                 "print(json.dumps([estimator.predict(X).tolist(), "
                 "estimator.named_steps['preprocessor'].get_feature_names_out().tolist()]))",
                 str(model), str(frame)],
                check=True, capture_output=True, text=True,
            )
        prediction, names = json.loads(process.stdout)
        np.testing.assert_array_equal(prediction, result.raw_predictions)
        self.assertEqual(tuple(names), result.transformed_feature_names)
