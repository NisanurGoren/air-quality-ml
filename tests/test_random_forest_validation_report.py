import ast
import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from air_quality.models.random_forest import validation_report as report


class RandomForestValidationReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.results = self.root / "results"
        self.artifacts = self.root / "artifacts"
        self.errors = {
            ("S1", "baseline"): 0.1,
            ("S1", "tuned"): 0.2,
            ("S2", "baseline"): 0.2,
            ("S2", "tuned"): 0.1,
        }
        self._write_experiments()

    @staticmethod
    def _run_id(scenario, mode):
        return f"random_forest_{scenario}_common_{mode}_v1"

    @staticmethod
    def _digest(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _features(scenario):
        count = report.EXPECTED_FEATURES[scenario]["raw"]
        return ["station", "wd"] + [f"{scenario}_feature_{i}" for i in range(count - 2)]

    @staticmethod
    def _folds():
        return [dict(fold) for fold in report.EXPECTED_CV_FOLD_BOUNDARIES]

    @staticmethod
    def _candidate_params():
        choices = (
            report.EXPECTED_SEARCH_SPACE["model__n_estimators"],
            report.EXPECTED_SEARCH_SPACE["model__max_depth"],
            report.EXPECTED_SEARCH_SPACE["model__min_samples_leaf"],
            report.EXPECTED_SEARCH_SPACE["model__min_samples_split"],
            report.EXPECTED_SEARCH_SPACE["model__max_features"],
            report.EXPECTED_SEARCH_SPACE["model__max_samples"],
        )
        names = tuple(report.EXPECTED_SEARCH_SPACE)
        return [
            dict(zip(names, values, strict=True))
            for values in itertools.islice(itertools.product(*choices), 12)
        ]

    @staticmethod
    def _metrics(truth, predicted):
        mse = float(mean_squared_error(truth, predicted))
        return {
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(truth, predicted)),
            "mse": mse,
            "r2": float(r2_score(truth, predicted)),
        }

    def _write_experiments(self):
        self.results.mkdir(exist_ok=True)
        self.artifacts.mkdir(exist_ok=True)
        timestamps = pd.date_range("2026-01-01", periods=5, freq="h")
        truth = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
        stations = ["A", "B", "A", "B", "A"]
        folds = self._folds()
        preprocessor_hash = report._sha256(report._PREPROCESSOR_PATH)
        candidates = self._candidate_params()

        for scenario in report.SCENARIOS:
            for mode in report.MODES:
                run_id = self._run_id(scenario, mode)
                run_artifacts = self.artifacts / run_id
                run_artifacts.mkdir(exist_ok=True)
                (run_artifacts / "pipeline.joblib").write_bytes(
                    f"not a serialized model: {run_id}".encode()
                )
                features = self._features(scenario)
                feature_hash = hashlib.sha256(
                    json.dumps(features, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                input_hashes = self._input_hashes(scenario)
                training_seconds = 20.0 if mode == "baseline" else 30.0
                prediction_seconds = 0.5
                search_seconds = None if mode == "baseline" else 100.0
                best_cv_rmse = None if mode == "baseline" else (
                    24.7 if scenario == "S1" else 13.5
                )
                model_params = {
                    "n_estimators": 120,
                    "max_depth": 18,
                    "min_samples_leaf": 5,
                    "min_samples_split": 2,
                    "max_features": 0.7,
                    "max_samples": None,
                    "random_state": 42,
                    "n_jobs": 1,
                }
                search = None
                cv = None
                best_params = None
                if mode == "tuned":
                    best_params = candidates[0]
                    model_params.update({
                        name.removeprefix("model__"): value
                        for name, value in best_params.items()
                    })
                    cv = {
                        "cv_method": "TimeSeriesSplit_on_full_train_manifest",
                        "manifest_axis": "train_split_manifest_datetime",
                        "n_splits": 3,
                        "gap_hours": 0,
                        "random_state": 42,
                        "total_manifest_hours": 24544,
                        "folds": folds,
                        "cv_rmse": best_cv_rmse,
                    }
                    search = {
                        "algorithm": "sklearn.model_selection.RandomizedSearchCV",
                        "param_distributions": report.EXPECTED_SEARCH_SPACE,
                        "n_iter_requested": 12,
                        "n_candidates_evaluated": 12,
                        "cv_splits": 3,
                        "cv_fit_count": 36,
                        "refit_count": 1,
                        "random_state": 42,
                        "n_jobs": 2,
                        "model_n_jobs": 1,
                        "optimization_metric": "negative clipped RMSE",
                        "best_params": best_params,
                        "best_cv_rmse": best_cv_rmse,
                    }

                predicted = truth + self.errors[(scenario, mode)]
                measured = self._metrics(truth, predicted)
                frame = pd.DataFrame({
                    "station": stations,
                    "timestamp": timestamps,
                    "y_true": truth,
                    "y_pred": predicted,
                })
                predictions_path = (
                    self.results / "predictions" / f"{run_id}_validation.csv"
                )
                predictions_path.parent.mkdir(exist_ok=True)
                frame.to_csv(predictions_path, index=False)
                metric_payload = {
                    "run_id": run_id,
                    "model": "RandomForestRegressor",
                    "scenario": scenario,
                    "mode": "baseline" if mode == "baseline" else "tuning",
                    "split": "validation",
                    "n_samples": len(frame),
                    "metrics": {
                        **measured,
                        "training_seconds": training_seconds,
                        "prediction_seconds": prediction_seconds,
                    },
                    "cv_rmse": best_cv_rmse,
                    "search_seconds": search_seconds,
                }
                metrics_path = self.results / "metrics" / f"{run_id}_validation.json"
                metrics_path.parent.mkdir(exist_ok=True)
                metrics_path.write_text(json.dumps(metric_payload), encoding="utf-8")
                metadata = {
                    "run_id": run_id,
                    "scenario": scenario,
                    "mode": "baseline" if mode == "baseline" else "tuning",
                    "model_name": "RandomForestRegressor",
                    "data_version": report.DATA_VERSION,
                    "feature_order": features,
                    "feature_order_sha256": feature_hash,
                    "fold_preprocessor_sha256": preprocessor_hash,
                    "scale": False,
                    "random_state": 42,
                    "model_params": model_params,
                    "train_rows": 24,
                    "validation_rows": len(frame),
                    "n_samples": len(frame),
                    "preprocessing_feature_count": len(features),
                    "transformed_feature_names": [
                        f"transformed_{i}"
                        for i in range(report.EXPECTED_FEATURES[scenario]["transformed"])
                    ],
                    "transformed_feature_count": report.EXPECTED_FEATURES[scenario]["transformed"],
                    "input_sha256": input_hashes,
                    "git_commit": "a" * 40,
                    "timings": {
                        "training_seconds": training_seconds,
                        "prediction_seconds": prediction_seconds,
                        "search_seconds": search_seconds,
                    },
                    "validation_metrics": {
                        **measured,
                        "training_seconds": training_seconds,
                        "prediction_seconds": prediction_seconds,
                    },
                    "cv": cv,
                    "cv_rmse": best_cv_rmse,
                    "best_params": best_params,
                    "n_iter": None if mode == "baseline" else 12,
                    "n_jobs": 1 if mode == "baseline" else 2,
                    "search": search,
                }
                if mode == "baseline":
                    metadata.pop("best_params")
                metadata_path = run_artifacts / "metadata.json"
                metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
                if mode == "tuned":
                    self._write_cv(run_artifacts / "cv_results.csv", candidates, best_cv_rmse)

    def _input_hashes(self, scenario):
        common = {
            "tuning_contract_manifest.json": self._digest("contract"),
            "split_manifest.csv": self._digest("split_manifest"),
        }
        train = {
            **common,
            "y_train.parquet": self._digest("y_train"),
            "keys_train.parquet": self._digest("keys_train"),
        }
        validation = {
            **common,
            "y_val.parquet": self._digest("y_val"),
            "keys_val.parquet": self._digest("keys_val"),
        }
        train[f"{scenario}_X_train_raw_pretransform.parquet"] = self._digest(
            f"{scenario}_X_train"
        )
        validation[f"{scenario}_X_val_raw_pretransform.parquet"] = self._digest(
            f"{scenario}_X_val"
        )
        if scenario == "S2":
            train["S2_full_context_train_pretransform.parquet"] = self._digest("S2_train_context")
            validation["S2_full_context_val_pretransform.parquet"] = self._digest("S2_val_context")
        return {"train": train, "validation": validation}

    def _write_cv(self, path, candidates, best_cv_rmse):
        rows = []
        for index, parameters in enumerate(candidates):
            mean = best_cv_rmse + index * 0.1
            fold_rmse = np.array([mean - 0.2, mean, mean + 0.2])
            row = {
                "params": repr(parameters),
                "rank_test_score": index + 1,
                "mean_test_score": -mean,
                "std_test_score": fold_rmse.std(ddof=0),
                "mean_test_rmse": mean,
            }
            for fold, value in enumerate(fold_rmse):
                row[f"split{fold}_test_rmse"] = value
                row[f"split{fold}_test_score"] = -value
            rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)

    def _load(self):
        with patch.dict(report.EXPECTED_ROWS, {"train": 24, "validation": 5}):
            return report.load_validation_results(
                self.results,
                self.artifacts,
                project_root=self.root,
            )

    def test_valid_four_experiments_select_lowest_validation_rmse(self):
        inputs = self._load()
        selections = report._choose_models(inputs.comparison)
        self.assertEqual(len(inputs.comparison), 4)
        self.assertEqual(
            selections["S1"]["selected_run_id"],
            self._run_id("S1", "baseline"),
        )
        self.assertEqual(
            selections["S2"]["selected_run_id"],
            self._run_id("S2", "tuned"),
        )

    def test_selection_uses_full_precision_not_rounded_rmse(self):
        self.errors[("S1", "baseline")] = 1.0000001
        self.errors[("S1", "tuned")] = 1.0
        self._write_experiments()
        selections = report._choose_models(self._load().comparison)
        self.assertEqual(
            selections["S1"]["selected_run_id"],
            self._run_id("S1", "tuned"),
        )
        self.assertLess(selections["S1"]["selected_rmse"], 1.0000001)

    def test_exact_tie_prefers_baseline(self):
        self.errors[("S1", "baseline")] = 0.125
        self.errors[("S1", "tuned")] = 0.125
        self._write_experiments()
        selections = report._choose_models(self._load().comparison)
        self.assertEqual(
            selections["S1"]["selected_run_id"],
            self._run_id("S1", "baseline"),
        )

    def test_rejects_mismatched_keys(self):
        path = self.results / "predictions" / (
            f"{self._run_id('S1', 'tuned')}_validation.csv"
        )
        frame = pd.read_csv(path, float_precision="round_trip")
        frame.loc[0, "timestamp"] = "2026-01-02 00:00:00"
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "keys or y_true"):
            self._load()

    def test_rejects_repeated_keys(self):
        path = self.results / "predictions" / (
            f"{self._run_id('S1', 'baseline')}_validation.csv"
        )
        frame = pd.read_csv(path, float_precision="round_trip")
        frame.loc[1, ["station", "timestamp"]] = frame.loc[0, ["station", "timestamp"]]
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "repeated"):
            self._load()

    def test_rejects_y_true_mismatch(self):
        path = self.results / "predictions" / (
            f"{self._run_id('S1', 'tuned')}_validation.csv"
        )
        frame = pd.read_csv(path, float_precision="round_trip")
        frame.loc[0, "y_true"] += 1.0
        frame.to_csv(path, index=False)
        self._update_recorded_metrics(self._run_id("S1", "tuned"), frame)
        with self.assertRaisesRegex(ValueError, "keys or y_true"):
            self._load()

    def _update_recorded_metrics(self, run_id, frame):
        metrics = self._metrics(
            frame["y_true"].to_numpy(dtype=float),
            frame["y_pred"].to_numpy(dtype=float),
        )
        metrics_path = self.results / "metrics" / f"{run_id}_validation.json"
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        payload["metrics"].update(metrics)
        metrics_path.write_text(json.dumps(payload), encoding="utf-8")
        metadata_path = self.artifacts / run_id / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["validation_metrics"].update(metrics)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    def test_rejects_csv_and_json_metric_mismatch(self):
        run_id = self._run_id("S1", "baseline")
        path = self.results / "metrics" / f"{run_id}_validation.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["metrics"]["rmse"] += 1.0
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "metrics JSON rmse"):
            self._load()

    def test_rejects_data_version_and_preprocessor_hash_mismatch(self):
        run_id = self._run_id("S1", "baseline")
        path = self.artifacts / run_id / "metadata.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for field, value in (
            ("data_version", "other-version"),
            ("fold_preprocessor_sha256", "0" * 64),
        ):
            with self.subTest(field=field):
                metadata = dict(original, **{field: value})
                path.write_text(json.dumps(metadata), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self._load()
        path.write_text(json.dumps(original), encoding="utf-8")

    def test_rejects_cv_results_metadata_mismatch(self):
        run_id = self._run_id("S1", "tuned")
        path = self.artifacts / run_id / "cv_results.csv"
        frame = pd.read_csv(path, float_precision="round_trip")
        frame.loc[0, "mean_test_rmse"] += 1.0
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "mean CV RMSE"):
            self._load()

    def test_rejects_duplicate_cv_candidates(self):
        run_id = self._run_id("S1", "tuned")
        path = self.artifacts / run_id / "cv_results.csv"
        frame = pd.read_csv(path, float_precision="round_trip")
        frame.loc[1, "params"] = frame.loc[0, "params"]
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "duplicate candidate"):
            self._load()

    def test_rejects_negative_fold_rmse(self):
        run_id = self._run_id("S1", "tuned")
        path = self.artifacts / run_id / "cv_results.csv"
        frame = pd.read_csv(path, float_precision="round_trip")
        frame.loc[0, "split0_test_rmse"] = -0.5
        frame.loc[0, "split0_test_score"] = 0.5
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            self._load()

    def test_rejects_ranks_inconsistent_with_mean_rmse(self):
        run_id = self._run_id("S1", "tuned")
        path = self.artifacts / run_id / "cv_results.csv"
        frame = pd.read_csv(path, float_precision="round_trip")
        frame.loc[1, "rank_test_score"] = 12
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "ranks do not match"):
            self._load()

    def test_rejects_best_metadata_candidate_that_is_not_minimum(self):
        run_id = self._run_id("S1", "tuned")
        cv_path = self.artifacts / run_id / "cv_results.csv"
        cv_frame = pd.read_csv(cv_path, float_precision="round_trip")
        second_params = ast.literal_eval(cv_frame.loc[1, "params"])
        second_rmse = float(cv_frame.loc[1, "mean_test_rmse"])

        metadata_path = self.artifacts / run_id / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["best_params"] = second_params
        metadata["cv_rmse"] = second_rmse
        metadata["cv"]["cv_rmse"] = second_rmse
        metadata["search"]["best_params"] = second_params
        metadata["search"]["best_cv_rmse"] = second_rmse
        metadata["model_params"].update({
            name.removeprefix("model__"): value
            for name, value in second_params.items()
        })
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        metrics_path = self.results / "metrics" / f"{run_id}_validation.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["cv_rmse"] = second_rmse
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "not the minimum mean CV RMSE"):
            self._load()

    def test_rejects_noncanonical_full_manifest_fold_boundary(self):
        run_id = self._run_id("S1", "tuned")
        metadata_path = self.artifacts / run_id / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["cv"]["folds"][0]["manifest_validation_start"] = "2013-11-11T17:00:00"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "full train manifest protocol"):
            self._load()

    def test_rejects_fitted_model_params_that_disagree_with_search_params(self):
        run_id = self._run_id("S1", "tuned")
        metadata_path = self.artifacts / run_id / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["model_params"]["n_estimators"] += 1
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "fitted model parameters"):
            self._load()

    def test_generates_report_without_loading_or_predicting_models_or_test_data(self):
        output = self.root / "figures" / "report"
        with patch.dict(report.EXPECTED_ROWS, {"train": 24, "validation": 5}), patch(
            "pandas.read_parquet",
            side_effect=AssertionError("Parquet access is forbidden."),
        ), patch.object(
            RandomForestRegressor,
            "fit",
            side_effect=AssertionError("Training is forbidden."),
        ), patch.object(
            RandomForestRegressor,
            "predict",
            side_effect=AssertionError("Prediction is forbidden."),
        ), patch(
            "joblib.load",
            side_effect=AssertionError("Model loading is forbidden."),
        ):
            created = report.generate_report(
                self.results,
                self.artifacts,
                output,
                station="A",
            )
        self.assertEqual(created, output)
        expected = {
            "01_validation_comparison.png",
            "02_observed_predicted.png",
            "03_error_distribution.png",
            "04_station_time_series.png",
            "05_cv_candidate_comparison.png",
            "validation_comparison.csv",
            "model_selection.json",
            "report_sources.json",
        }
        self.assertEqual({path.name for path in output.iterdir()}, expected)
        comparison = pd.read_csv(output / "validation_comparison.csv")
        self.assertEqual(len(comparison), 4)
        self.assertEqual(
            comparison.columns.tolist(),
            [
                "run_id",
                "scenario",
                "mode",
                "rmse",
                "mae",
                "mse",
                "r2",
                "training_seconds",
                "prediction_seconds",
                "search_seconds",
                "best_cv_rmse",
                "model_size_bytes",
                "selected",
            ],
        )
        selection = json.loads((output / "model_selection.json").read_text(encoding="utf-8"))
        self.assertFalse(selection["test_data_used"])
        self.assertTrue(selection["selected_parameters_must_be_preserved_for_final_evaluation"])
        self.assertEqual(
            selection["scenarios"]["S1"]["selected_run_id"],
            self._run_id("S1", "baseline"),
        )
        for scenario in report.SCENARIOS:
            selected_run = selection["scenarios"][scenario]["selected_run_id"]
            selected_metadata = json.loads(
                (self.artifacts / selected_run / "metadata.json").read_text(encoding="utf-8")
            )
            result = selection["scenarios"][scenario]
            self.assertEqual(result["selected_model_params"], selected_metadata["model_params"])
            self.assertEqual(result["best_search_params"], selected_metadata.get("best_params"))
            if selected_metadata["mode"] == "tuning":
                for name, value in (result["best_search_params"] or {}).items():
                    self.assertEqual(
                        result["selected_model_params"][name.removeprefix("model__")],
                        value,
                    )
        sources = json.loads((output / "report_sources.json").read_text(encoding="utf-8"))
        self.assertFalse(sources["test_data_opened"])
        self.assertFalse(sources["models_loaded"])
        self.assertFalse(sources["model_predictions_run"])
        self.assertTrue(all(not Path(name).is_absolute() for name in sources["source_files"]))
        self.assertEqual(
            sum(name.endswith("pipeline.joblib") for name in sources["source_files"]),
            4,
        )

    def test_refuses_to_overwrite_existing_report_directory(self):
        destination = self.root / "figures" / "existing"
        destination.mkdir(parents=True)
        sentinel = destination / "keep.txt"
        sentinel.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            report.generate_report(self.results, self.artifacts, destination, station="A")
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
