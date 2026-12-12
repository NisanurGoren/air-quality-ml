import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from functools import partial
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error

from air_quality.features.fold_preprocessor import FoldPreprocessor
from air_quality.models.xgboost import run_real_data as runner
from air_quality.models.xgboost.cv import build_time_series_cv
from air_quality.models.xgboost.data_integration import (
    DATA_VERSION, MISSING_INDICATORS, NUMERIC_PREDICTORS, WIND_MISSING, _FEATURES, load_split,
)
from air_quality.models.xgboost.evaluation import evaluate_air_quality, evaluate_by_station_and_hour
from air_quality.models.xgboost.exports import _json_text, load_model_artifact
from air_quality.models.xgboost.feature_importance import (
    compute_gain_importance, compute_permutation_importance,
    plot_gain_importance, plot_permutation_importance,
)
from air_quality.models.xgboost.model import build_model
from air_quality.models.xgboost.pipeline import get_transformed_feature_names, validate_split_pair
from air_quality.models.xgboost.rolling_evaluation import compute_rolling_averages
from air_quality.models.xgboost.shap_analysis import (
    compute_shap_analysis, plot_shap_bar, plot_shap_summary, plot_shap_waterfall,
)
from air_quality.models.xgboost.visualization import (
    plot_actual_vs_predicted, plot_confusion_matrix, plot_residuals, plot_station_timeseries, save_figure,
)


class SyntheticAuditTransformer(TransformerMixin, BaseEstimator):
    """Yalnızca test için birkaç sütunu seçer ve fit girdisini gözlemleyebilir."""

    fit_calls = None

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        self.n_features_in_ = X.shape[1]
        self.selected_ = [name for name in ("PM10", "TEMP", "PM2.5_lag_1") if name in X]
        if self.fit_calls is not None:
            self.fit_calls.append((tuple(X.index), tuple(y), tuple(X.columns)))
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array([f"synthetic__{name}" for name in self.selected_])

    def transform(self, X):
        return X[self.selected_].fillna(0).set_axis(self.get_feature_names_out(), axis=1)


class XGBoostEndToEndTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.artifacts = self.root / "artifacts"
        self.results = self.root / "results"
        self.hours = pd.date_range("2026-01-01", periods=18, freq="h")
        pd.DataFrame({
            "datetime": self.hours, "split": ["train"] * 12 + ["validation"] * 5 + ["test"],
        }).to_csv(self.data / "split_manifest.csv", index=False)
        contract = {
            "data_version": DATA_VERSION,
            "negative_prediction_policy": "np.clip(y_pred, 0.0, None)",
            "allow_boundary_history": True,
            "use_lagged_pm25": True,
            "categorical_columns": ["station", "wd"],
            "numeric_predictors": list(NUMERIC_PREDICTORS),
            "missing_indicators": list(MISSING_INDICATORS),
            "wind_missing_category": WIND_MISSING,
            "cv_leakage_rules": {
                "group_key_same_hour_together": "time_group (datetime)",
                "fit_imputers_encoders_scalers_only_on_fold_train": True,
                "target_eligibility_after_split": "target_observed == 1 (PM2.5 notna)",
                "excluded_from_features": ["target_observed", "quality_flags"],
            },
            "row_counts": {"train": 22, "validation": 10, "test": 2},
        }
        for scenario, features in _FEATURES.items():
            prefix = scenario.lower()
            contract[f"{prefix}_pretransform_feature_order"] = list(features)
            contract[f"{prefix}_pretransform_feature_count"] = len(features)
            contract[f"{prefix}_feature_order_sha256"] = sha256(
                json.dumps(list(features), ensure_ascii=False).encode()
            ).hexdigest()
        (self.data / "tuning_contract_manifest.json").write_text(json.dumps(contract), encoding="utf-8")
        self.write_split("train", "train", [11, 10, 9, 8, 7, 6, 5, 4, 2, 1, 0])
        self.write_split("val", "validation", list(range(12, 17)))
        (self.data / "keys_test.parquet").write_bytes(b"test content must never be parsed")
        loader = partial(load_split, strict_dimensions=False)
        patcher = patch.object(runner, "load_split", loader)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.fit_calls = []
        patcher = patch.object(SyntheticAuditTransformer, "fit_calls", self.fit_calls)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.parquet_reads = []
        self.read_parquet = pd.read_parquet
        patcher = patch("pandas.read_parquet", side_effect=self.guard_parquet)
        patcher.start()
        self.addCleanup(patcher.stop)

    def guard_parquet(self, source, **kwargs):
        name = Path(source.name).name
        self.assertNotIn("_test", name)
        self.parquet_reads.append(name)
        return self.read_parquet(source, **kwargs)

    def write_split(self, tag, split, hour_offsets, *, target_shift=0):
        hour_offsets = np.tile(hour_offsets, 2)
        count = len(hour_offsets)
        station = np.repeat(["B", "A"], count // 2)
        signal = (hour_offsets % 6) * 6 + (station == "B")
        past_signal = ((hour_offsets - 1) % 6) * 6 + (station == "B")
        past = np.where(hour_offsets > 0, past_signal, np.nan)
        X = pd.DataFrame(0.0, index=range(count), columns=list(_FEATURES["S2"]))
        X["station"], X["wd"] = station, "N"
        X["PM10"], X["TEMP"] = signal, (hour_offsets % 3) + 10.0
        X["PM2.5_lag_1"] = past
        X["PM2.5_lag_1_missing"] = np.isnan(past).astype(int)
        y = signal.astype(float) + target_shift
        keys = pd.DataFrame({
            "row_idx": np.arange(count), "station": station,
            "datetime": self.hours[hour_offsets], "split": split,
            "time_group": self.hours[hour_offsets].strftime("%Y-%m-%d %H:%M:%S"),
        })
        context = X.assign(datetime=keys["datetime"], split=split, target_observed=1)
        context["PM2.5"] = y
        for name, table in {
            f"keys_{tag}.parquet": keys, f"y_{tag}.parquet": pd.DataFrame({"PM2.5": y}),
            f"S1_X_{tag}_raw_pretransform.parquet": X[list(_FEATURES["S1"])],
            f"S2_X_{tag}_raw_pretransform.parquet": X,
            f"S2_full_context_{tag}_pretransform.parquet": context,
        }.items():
            table.to_parquet(self.data / name, index=False)

    def run_experiment(self, scenario, mode, name, **kwargs):
        return runner.run_training(
            scenario, mode, preprocessor=SyntheticAuditTransformer(), preprocessing_version="test-v1",
            run_id=f"xgboost_{scenario}_{name}", data_dir=self.data,
            artifacts_dir=self.artifacts, output_dir=self.results, **kwargs,
        )

    def read_exports(self, run_id):
        return (
            json.loads((self.results / "metrics" / f"{run_id}_validation.json").read_text(encoding="utf-8")),
            pd.read_csv(self.results / "predictions" / f"{run_id}_validation.csv", float_precision="round_trip"),
            pd.read_csv(self.results / "predictions" / f"{run_id}_validation_raw.csv", float_precision="round_trip"),
        )

    def test_production_cli_uses_shared_transformer_for_baseline_and_tuning(self):
        self.hours = pd.date_range(self.hours[0], periods=37, freq="h")
        pd.DataFrame({
            "datetime": self.hours, "split": ["train"] * 12 + ["validation"] * 24 + ["test"],
        }).to_csv(self.data / "split_manifest.csv", index=False)
        contract_path = self.data / "tuning_contract_manifest.json"
        contract = json.loads(contract_path.read_text("utf-8"))
        contract["row_counts"]["validation"] = 48
        contract_path.write_text(json.dumps(contract), encoding="utf-8")
        self.write_split("val", "validation", list(range(12, 36)))
        original_fit = FoldPreprocessor.fit
        train = runner.load_split("S2", "train", directory=self.data)
        validation = runner.load_split("S2", "validation", directory=self.data)
        folds = build_time_series_cv(train.metadata, train.train_manifest, n_splits=2)
        fit_rows = []

        def record(transformer, X, y=None):
            self.assertFalse(transformer.scale)
            self.assertEqual(tuple(transformer.feature_list), train.feature_names)
            fit_rows.append(tuple(X.index))
            return original_fit(transformer, X, y)

        for mode in ("baseline", "tune"):
            run_id = f"xgboost_S2_cli_{mode}"
            fit_rows.clear()
            self.parquet_reads.clear()
            with (
                patch.object(FoldPreprocessor, "fit", record),
                redirect_stdout(StringIO()) as stdout,
            ):
                runner.main([
                    "--scenario", "S2", "--mode", mode, "--run-id", run_id,
                    "--data-dir", str(self.data), "--artifacts-dir", str(self.artifacts),
                    "--output-dir", str(self.results), "--n-iter", "1", "--n-splits", "2",
                    "--random-state", "13", "--verbose", "1",
                ])
            self.assertEqual(len(self.parquet_reads), 8)
            self.assertEqual(len(set(self.parquet_reads)), 8)
            self.assertEqual(fit_rows, (
                [tuple(train.X.index[a]) for a, _ in folds] if mode == "tune" else []
            ) + [tuple(train.X.index)])
            self.assertIn(run_id, stdout.getvalue())
            self.assertIn("Deney tamamlandı", stdout.getvalue())
            self.assertIn("validation_raw.csv", stdout.getvalue())

            estimator = load_model_artifact(run_id, artifacts_dir=self.artifacts)
            folder = self.artifacts / run_id
            metadata = json.loads((folder / "metadata.json").read_text("utf-8"))
            experiment = metadata["experiment"]
            preprocessor = experiment["preprocessor"]
            self.assertEqual(preprocessor["class"], "FoldPreprocessor")
            self.assertEqual(preprocessor["module"], FoldPreprocessor.__module__)
            self.assertEqual(preprocessor["params"], {"feature_list": list(train.feature_names), "scale": False})
            source = Path(sys.modules[FoldPreprocessor.__module__].__file__)
            self.assertEqual(preprocessor["local_source_sha256"], sha256(source.read_bytes()).hexdigest())
            self.assertEqual(experiment["model_random_state"], 13)
            self.assertTrue(experiment["class_metrics_provisional"])
            self.assertEqual(estimator._raw_feature_names, train.feature_names)
            self.assertEqual((folder / "cv_results.csv").exists(), mode == "tune")
            if mode == "tune":
                self.assertEqual(experiment["search_settings"]["evaluated_candidates"], 1)
                self.assertEqual(len(pd.read_csv(folder / "cv_results.csv")), 1)

            metrics, predictions, raw = self.read_exports(run_id)
            self.assertEqual(list(predictions), [
                "station", "timestamp", "y_true", "y_pred", "level_true", "level_pred",
            ])
            np.testing.assert_allclose(predictions.y_pred, estimator.predict(validation.X).clip(0))
            np.testing.assert_allclose(predictions.y_true, validation.y)
            np.testing.assert_allclose(raw.y_pred_raw, estimator.predict(validation.X))
            self.assertAlmostEqual(metrics["regression_metrics"]["rmse"],
                                   root_mean_squared_error(predictions.y_true, predictions.y_pred))
            self.assertEqual(metrics["air_quality_metrics"]["accuracy"],
                             evaluate_air_quality(predictions.y_true, predictions.y_pred)["accuracy"])
            rolling = compute_rolling_averages(
                predictions, predictions.y_true, predictions.y_pred, time_column="timestamp", split="validation",
            )
            self.assertEqual(len(rolling), len(predictions))
            self.assertEqual(int(rolling.is_valid.sum()), 2)
            np.testing.assert_allclose(
                rolling.loc[rolling.is_valid, "y_pred_24h"],
                predictions.groupby("station").y_pred.mean(),
            )
            groups = evaluate_by_station_and_hour(
                predictions, predictions.y_true, predictions.y_pred, time_column="timestamp",
            )
            self.assertTrue(all(group.n_samples.sum() == len(predictions) for group in groups))

            names = experiment["transformed_feature_names"]
            self.assertCountEqual(compute_gain_importance(estimator).feature, names)
            importance = compute_permutation_importance(estimator, validation.X, validation.y, n_repeats=1)
            self.assertCountEqual(importance.importance.feature, train.feature_names)
            explanation = compute_shap_analysis(estimator, validation.X, sample_size=2)
            self.assertEqual(list(explanation.feature_names), names)
            self.assertTrue(explanation.additivity_passed)
            with self.assertRaises(ValueError):
                compute_shap_analysis(estimator, validation.X.iloc[:, ::-1])
            frame = self.root / "validation.json"
            validation.X.to_json(frame, orient="split")
            process = subprocess.run([
                sys.executable, "-B", "-c",
                "import joblib, json, pandas as pd, sys; "
                "x = pd.read_json(sys.argv[2], orient='split'); "
                "print(json.dumps(joblib.load(sys.argv[1]).predict(x).tolist()))",
                str(folder / "model.joblib"), str(frame),
            ], check=True, capture_output=True, text=True)
            np.testing.assert_array_equal(json.loads(process.stdout), estimator.predict(validation.X))

    def test_baseline_explanations_nine_graphs_and_fresh_process_restore(self):
        train = runner.load_split("S1", "train", directory=self.data)
        val = runner.load_split("S1", "validation", directory=self.data)
        validate_split_pair(train, val)
        np.testing.assert_array_equal(val.X["PM10"], val.y)
        self.assertTrue(val.metadata.set_index(["datetime", "station"]).index.is_monotonic_increasing)
        run_id = "xgboost_S1_e2e_baseline"
        with patch(
            "air_quality.models.xgboost.pipeline.build_model",
            side_effect=lambda **params: build_model(**params).set_params(base_score=-8),
        ):
            result = self.run_experiment(
                "S1", "baseline", "e2e_baseline",
                model_params={"n_estimators": 3, "learning_rate": 0.1, "subsample": 1, "colsample_bytree": 1},
            )
        self.assertEqual(self.fit_calls, [(tuple(train.X.index), tuple(train.y), tuple(train.X.columns))])
        self.assertLess(result.raw_predictions.min(), 0)
        np.testing.assert_array_equal(result.pipeline.predict(val.X), result.raw_predictions)
        np.testing.assert_array_equal(result.evaluation_predictions, np.maximum(result.raw_predictions, 0))
        metrics, shared, raw = self.read_exports(run_id)
        self.assertEqual(list(shared), ["station", "timestamp", "y_true", "y_pred", "level_true", "level_pred"])
        self.assertEqual(list(raw), ["station", "timestamp", "y_pred_raw"])
        pd.testing.assert_frame_equal(shared[["station", "timestamp"]], raw[["station", "timestamp"]])
        np.testing.assert_array_equal(shared["y_true"], val.y)
        np.testing.assert_array_equal(shared["y_pred"].to_numpy(dtype=np.float32), result.evaluation_predictions)
        np.testing.assert_array_equal(raw["y_pred_raw"].to_numpy(dtype=np.float32), result.raw_predictions)
        for key, metric in (
            ("rmse", root_mean_squared_error), ("mae", mean_absolute_error),
            ("mse", mean_squared_error), ("r2", r2_score),
        ):
            self.assertEqual(metrics["regression_metrics"][key], result.regression_metrics[key])
            self.assertAlmostEqual(result.regression_metrics[key], metric(val.y, result.evaluation_predictions))
        quality = evaluate_air_quality(val.y, result.evaluation_predictions)
        np.testing.assert_array_equal(
            metrics["air_quality_metrics"]["confusion_matrix"], quality["confusion_matrix"]
        )
        self.assertEqual(metrics["air_quality_metrics"]["accuracy"], quality["accuracy"])
        self.assertEqual(metrics["prediction_policy"], "clip_zero")
        self.assertIsNone(metrics["rolling_24h"])
        self.assertIn("ertelendi", metrics["experiment"]["rolling_24h_status"])

        names = get_transformed_feature_names(result.pipeline, train.X)
        gain = compute_gain_importance(result.pipeline, feature_names=names)
        permutation = compute_permutation_importance(
            result.pipeline, val.X, val.y, prediction_policy="clip_zero", n_repeats=1,
        )
        explanation = compute_shap_analysis(result.pipeline, val.X, feature_names=names, sample_size=6)
        self.assertEqual(set(gain["feature"]), set(names))
        self.assertGreater(gain["gain"].sum(), 0)
        self.assertEqual(set(permutation.importance["feature"]), set(val.feature_names))
        self.assertAlmostEqual(permutation.baseline_rmse, result.regression_metrics["rmse"])
        self.assertEqual(explanation.feature_names, names)
        explained = result.raw_predictions[explanation.row_positions]
        self.assertLess(explained.min(), 0)
        np.testing.assert_allclose(explanation.base_values + explanation.shap_values.sum(axis=1),
                                   explained, atol=1e-3, rtol=1e-5)
        self.assertFalse(np.allclose(explained, result.evaluation_predictions[explanation.row_positions]))
        self.assertEqual(len(self.fit_calls), 1)

        evaluated = result.evaluation_predictions
        charts = {
            "actual_vs_predicted": plot_actual_vs_predicted(val.y, evaluated),
            "residuals": plot_residuals(val.y, evaluated),
            "timeseries": plot_station_timeseries(val.metadata, val.y, evaluated, station="A"),
            "confusion_matrix": plot_confusion_matrix(quality),
            "feature_importance": plot_gain_importance(gain),
            "permutation_importance": plot_permutation_importance(permutation.importance),
            "shap_summary": plot_shap_summary(explanation),
            "shap_bar": plot_shap_bar(explanation),
            "shap_waterfall": plot_shap_waterfall(explanation, row_position=int(explanation.row_positions[0])),
        }
        np.testing.assert_array_equal(charts["actual_vs_predicted"].axes[0].collections[0].get_offsets()[:, 1],
                                      evaluated)
        for kind, figure in charts.items():
            path = save_figure(figure, run_id=run_id, scenario="S1", split="validation",
                               plot_type=kind, output_dir=self.results / "figures", dpi=90)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertFalse(figure.axes)

        restored = load_model_artifact(run_id, artifacts_dir=self.artifacts)
        np.testing.assert_array_equal(restored.predict(val.X), result.raw_predictions)
        code = (
            "import json,sys; from air_quality.models.xgboost.exports import load_model_artifact; "
            "from air_quality.models.xgboost.data_integration import load_split; "
            "x=load_split('S1','validation',directory=sys.argv[1],strict_dimensions=False).X; "
            "print(json.dumps(load_model_artifact(sys.argv[3],artifacts_dir=sys.argv[2]).predict(x).tolist()))"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).parent), env.get("PYTHONPATH", "")))
        child = subprocess.run(
            [sys.executable, "-B", "-c", code, str(self.data), str(self.artifacts), run_id],
            env=env, capture_output=True, text=True, check=True,
        )
        np.testing.assert_array_equal(json.loads(child.stdout), result.raw_predictions)

    def test_tuning_is_hour_grouped_and_independent_of_outer_validation_labels(self):
        train = runner.load_split("S2", "train", directory=self.data)
        val = runner.load_split("S2", "validation", directory=self.data)
        validate_split_pair(train, val)
        denied = {"PM2.5", "target_observed", "datetime", "timestamp", "time_group", "row_idx",
                  "split", "No", "pm25_gt_pm10", "quality_flags"}
        self.assertTrue(denied.isdisjoint(train.X.columns))
        self.assertIn("PM2.5_lag_1", train.X)
        self.assertTrue(train.X["PM2.5_lag_1"].isna().any())
        self.assertEqual(len(train.train_manifest), 12)
        self.assertEqual(train.metadata["datetime"].nunique(), 11)
        folds = build_time_series_cv(train.metadata, train.train_manifest, n_splits=2)
        for left, right in folds:
            left_hours = train.metadata.iloc[left]["datetime"]
            right_hours = train.metadata.iloc[right]["datetime"]
            self.assertLess(left_hours.max(), right_hours.min())
            for rows, hours in ((left, left_hours), (right, right_hours)):
                np.testing.assert_array_equal(rows, np.flatnonzero(train.metadata["datetime"].isin(hours)))
        options = {"n_iter": 2, "n_splits": 2, "random_state": 7,
                   "param_distributions": {"n_estimators": [2, 3]}}
        result = self.run_experiment("S2", "tune", "e2e_tune", **options)
        expected = [(tuple(left), tuple(train.y[left]), tuple(train.X.columns)) for left, _ in folds]
        self.assertCountEqual(self.fit_calls[:-1], expected * 2)
        self.assertEqual(self.fit_calls[-1], (tuple(train.X.index), tuple(train.y), tuple(train.X.columns)))
        self.write_split("val", "validation", list(range(12, 17)), target_shift=500)
        changed = self.run_experiment("S2", "tune", "e2e_tune_shifted", **options)
        self.assertEqual(result.best_params, changed.best_params)
        self.assertEqual(result.best_cv_rmse, changed.best_cv_rmse)
        np.testing.assert_array_equal(result.raw_predictions, changed.raw_predictions)
        self.assertNotEqual(result.regression_metrics["rmse"], changed.regression_metrics["rmse"])
        run = self.artifacts / "xgboost_S2_e2e_tune"
        cv = pd.read_csv(run / "cv_results.csv", float_precision="round_trip")
        self.assertEqual(len(cv), 2)
        self.assertEqual(-cv["mean_test_score"].max(), result.best_cv_rmse)
        metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        info = metadata["experiment"]
        self.assertEqual(metadata["data_version"], DATA_VERSION)
        self.assertEqual(info["contract_id"], list(train.contract_id))
        self.assertEqual(info["input_sha256"], {"train": train.source_sha256, "validation": val.source_sha256})
        self.assertEqual(info["raw_feature_names"], list(train.feature_names))
        self.assertEqual(info["transformed_feature_names"], list(result.transformed_feature_names))
        self.assertIn("SyntheticAuditTransformer", info["preprocessor_class"])
        self.assertEqual(info["preprocessing_version"], "test-v1")
        self.assertEqual(info["prediction_policy"], "clip_zero")
        self.assertEqual((info["random_state"], info["cv_n_splits"]), (7, 2))
        self.assertEqual(info["best_params"], result.best_params)
        self.assertEqual(info["training_seconds"], result.training_seconds)
        self.assertEqual(info["optimization_seconds"], result.optimization_seconds)
        self.assertTrue(info["optimization_includes_refit"])
        self.assertGreaterEqual(info["optimization_seconds"], info["training_seconds"])
        self.assertIn("python", metadata["dependency_versions"])
        self.assertEqual(metadata["model_parameters"]["missing"], {"nonfinite_float": "NaN"})
        self.assertEqual(json.loads(_json_text(runner._parameter_values(
            {"positive": np.inf, "negative": -np.inf}
        ))), {"positive": {"nonfinite_float": "Infinity"}, "negative": {"nonfinite_float": "-Infinity"}})

    def test_output_preflight_and_late_publication_failure_preserve_prior_files(self):
        keep = self.results / "predictions" / "xgboost_S1_e2e_blocked_validation.csv"
        keep.parent.mkdir(parents=True)
        keep.write_text("previous experiment", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.run_experiment("S1", "baseline", "e2e_blocked")
        for scenario, name in (("S1", "../invalid"), ("S2", "e2e_bad_scenario")):
            run_id = "xgboost_S1_" + name
            with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                runner.run_training(
                    scenario, "baseline", preprocessor=SyntheticAuditTransformer(),
                    preprocessing_version="test-v1", run_id=run_id, data_dir=self.data,
                    artifacts_dir=self.artifacts, output_dir=self.results,
                )
        self.assertFalse(self.parquet_reads)
        self.assertFalse(self.fit_calls)
        original_link = os.link

        def fail_on_final_export(staged, target):
            if target.parent == keep.parent and target.name.endswith("_raw.csv"):
                raise OSError("audit publication failure")
            return original_link(staged, target)

        with patch("os.link", side_effect=fail_on_final_export), self.assertRaisesRegex(OSError, "audit"):
            self.run_experiment("S1", "baseline", "e2e_rollback", model_params={"n_estimators": 1})
        self.assertEqual([p for p in self.results.rglob("*") if p.is_file()], [keep])
        self.assertEqual(keep.read_text(encoding="utf-8"), "previous experiment")
        self.assertFalse(any(p.is_file() for p in self.artifacts.rglob("*")))

    def test_rolling_window_respects_actual_hours_after_a_gap(self):
        hours = pd.date_range("2026-01-01", periods=26, freq="h")
        hours = hours.delete(1)
        values = np.r_[0.0, np.arange(2.0, 26.0)]
        keys = pd.DataFrame({"station": "A", "datetime": hours, "split": "validation"})
        windows = compute_rolling_averages(keys, values, values + 1)
        self.assertEqual(windows["n_paired_hours"].iloc[-2:].tolist(), [23, 24])
        self.assertEqual(int(windows["is_valid"].sum()), 1)
        self.assertEqual(windows.iloc[-1]["y_true_24h"], 13.5)


if __name__ == "__main__":
    unittest.main()
