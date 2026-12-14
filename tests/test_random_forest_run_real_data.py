import contextlib
import hashlib
import io
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from air_quality.features.fold_preprocessor import FoldPreprocessor
from air_quality.models.random_forest.cv import hourly_time_splits
from air_quality.models.random_forest.data_integration import (
    DATA_VERSION,
    RandomForestDataBundle,
    feature_order_hash,
)
from air_quality.models.random_forest.exports import load_pipeline
from air_quality.models.random_forest import run_real_data as runner_module
from air_quality.models.random_forest.run_real_data import (
    TRAINING_BLOCK_MESSAGE,
    DEFAULT_PARAM_DISTRIBUTIONS,
    build_parser,
    dry_run,
    main,
    run_baseline,
    run_experiment,
    run_tuning,
)


class RandomForestRealDataRunnerTests(unittest.TestCase):
    def setUp(self):
        self.s1_features = [
            "station", "wd", "TEMP", "DEWP", "WSPM",
            "TEMP_missing", "wd_missing", "TEMP_DEWP_DIFF", "RH",
            "wind_u", "wind_v",
        ]
        self.s2_features = self.s1_features + [
            "PM2.5_lag_1", "PM2.5_lag_1_missing", "PM2.5_roll_mean_3",
        ]
        self.manifest = self._manifest()
        self.train = self._bundle("S1", "train", periods=18, start="2026-01-01")
        self.validation = self._bundle(
            "S1", "validation", periods=6, start="2026-01-01 18:00"
        )

    def _manifest(self):
        return {
            "data_version": DATA_VERSION,
            "s1_pretransform_feature_order": self.s1_features,
            "s1_pretransform_feature_count": len(self.s1_features),
            "s1_feature_order_sha256": feature_order_hash(self.s1_features),
            "s2_pretransform_feature_order": self.s2_features,
            "s2_pretransform_feature_count": len(self.s2_features),
            "s2_feature_order_sha256": feature_order_hash(self.s2_features),
        }

    def _bundle(self, scenario, split, periods, start, *, manifest=None):
        hours = pd.date_range(start, periods=periods, freq="h")
        times = hours.repeat(2)
        stations = np.tile(["A", "B"], periods)
        positions = np.arange(len(times))
        rng = np.random.default_rng(42 if split == "train" else 43)
        X = pd.DataFrame({
            "station": stations,
            "wd": np.where(positions % 3, "N", "E"),
            "TEMP": rng.normal(15 + (split == "validation") * 7, 3, len(times)),
            "DEWP": rng.normal(8 + (split == "validation") * 3, 2, len(times)),
            "WSPM": rng.uniform(0.5, 5, len(times)),
            "TEMP_missing": np.zeros(len(times), dtype=np.int8),
            "wd_missing": np.zeros(len(times), dtype=np.int8),
            "TEMP_DEWP_DIFF": np.zeros(len(times)),
            "RH": np.zeros(len(times)),
            "wind_u": np.zeros(len(times)),
            "wind_v": np.zeros(len(times)),
        })
        X.loc[2, "TEMP"] = np.nan
        X.loc[2, "TEMP_missing"] = 1
        features = self.s1_features if scenario == "S1" else self.s2_features
        if scenario == "S2":
            X["PM2.5_lag_1"] = np.maximum(0, positions.astype(float) - 1)
            X["PM2.5_lag_1_missing"] = np.zeros(len(times), dtype=np.int8)
            X["PM2.5_roll_mean_3"] = np.maximum(0, positions.astype(float) - 2)
        X = X[features]
        y = 5.0 + positions * 0.7 + X["TEMP"].fillna(0).to_numpy() * 0.2
        keys = pd.DataFrame({
            "station": stations,
            "datetime": times,
            "split": split,
        })
        selected_manifest = self.manifest if manifest is None else manifest
        return RandomForestDataBundle(
            X=X,
            y=y.astype(float),
            keys=keys,
            manifest=selected_manifest,
            timestamps=pd.DatetimeIndex(times),
            preprocessor=FoldPreprocessor(features, scale=False),
            train_manifest_hours=(
                pd.DatetimeIndex(hours) if split == "train" else None
            ),
        )

    def test_parser_defaults_and_valid_cli_arguments(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.scenario, "S1")
        self.assertEqual(args.mode, "baseline")
        self.assertFalse(args.dry_run)

        args = build_parser().parse_args([
            "--scenario", "S2", "--mode", "tune", "--data-dir", "data",
            "--n-iter", "4", "--n-splits", "2", "--gap-hours", "1",
            "--n-jobs", "2", "--random-state", "17", "--verbose", "2",
            "--run-id", "random_forest_S2_tuned_v1",
            "--output-dir", "runs", "--dry-run",
        ])
        self.assertEqual((args.scenario, args.mode), ("S2", "tune"))
        self.assertEqual((args.n_iter, args.n_splits, args.gap_hours, args.n_jobs), (4, 2, 1, 2))
        self.assertEqual((args.random_state, args.verbose), (17, 2))
        self.assertEqual(args.run_id, "random_forest_S2_tuned_v1")
        self.assertEqual(args.output_dir, "runs")
        self.assertTrue(args.dry_run)

    def test_parser_rejects_invalid_cli_arguments(self):
        for arguments in (
            ["--scenario", "S3"],
            ["--mode", "search"],
            ["--n-iter", "0"],
            ["--n-splits", "1"],
            ["--gap-hours", "-1"],
            ["--n-jobs", "0"],
            ["--n-jobs", "-1"],
            ["--random-state", "-1"],
            ["--verbose", "-1"],
        ):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(
                io.StringIO()
            ), self.assertRaises(SystemExit):
                build_parser().parse_args(arguments)

    def test_default_cli_requires_run_id_before_loading_data(self):
        with patch(
            "air_quality.models.random_forest.run_real_data.load_random_forest_data"
        ) as loader:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                main([])
            self.assertEqual(error.exception.code, 2)
            loader.assert_not_called()
        self.assertIn("--run-id", stderr.getvalue())

    def test_real_tuning_cli_calls_experiment_with_full_parameters(self):
        with tempfile.TemporaryDirectory() as output_dir:
            fake_result = {
                "metrics": {"rmse": 1.0},
                "output_paths": {"pipeline": Path(output_dir) / "pipeline.joblib"},
            }
            with patch(
                "air_quality.models.random_forest.run_real_data.load_random_forest_data",
                side_effect=lambda directory, scenario, split: (
                    self.train if split == "train" else self.validation
                ),
            ), patch(
                "air_quality.models.random_forest.run_real_data.run_experiment",
                return_value=fake_result,
            ) as experiment:
                result = main([
                    "--mode", "tune",
                    "--run-id", "random_forest_S1_tuned_v1",
                    "--output-dir", output_dir,
                    "--n-iter", "4",
                    "--n-splits", "2",
                    "--gap-hours", "1",
                    "--n-jobs", "2",
                    "--random-state", "17",
                    "--verbose", "2",
                ])
            self.assertIs(result, fake_result)
            experiment.assert_called_once()
            kwargs = experiment.call_args.kwargs
            self.assertEqual(
                (kwargs["n_iter"], kwargs["n_splits"], kwargs["gap_hours"]),
                (4, 2, 1),
            )
            self.assertEqual(
                (kwargs["n_jobs"], kwargs["random_state"], kwargs["verbose"]),
                (2, 17, 2),
            )

    def test_real_baseline_cli_calls_experiment_with_full_parameters(self):
        with tempfile.TemporaryDirectory() as output_dir:
            fake_result = {
                "metrics": {"rmse": 1.0},
                "output_paths": {"pipeline": Path(output_dir) / "pipeline.joblib"},
            }
            with patch(
                "air_quality.models.random_forest.run_real_data.load_random_forest_data",
                side_effect=lambda directory, scenario, split: (
                    self.train if split == "train" else self.validation
                ),
            ), patch(
                "air_quality.models.random_forest.run_real_data.run_experiment",
                return_value=fake_result,
            ) as experiment:
                result = main([
                    "--scenario", "S2",
                    "--mode", "baseline",
                    "--run-id", "random_forest_S2_baseline_v1",
                    "--output-dir", output_dir,
                    "--n-jobs", "1",
                    "--random-state", "23",
                    "--verbose", "0",
                ])
            self.assertIs(result, fake_result)
            kwargs = experiment.call_args.kwargs
            self.assertEqual(kwargs["n_jobs"], 1)
            self.assertEqual(kwargs["random_state"], 23)

    def test_dry_run_loads_only_train_and_validation_without_fit_predict_or_search(self):
        calls = []

        def fake_loader(directory, scenario, split):
            calls.append((scenario, split))
            return self.train if split == "train" else self.validation

        with patch(
            "air_quality.models.random_forest.run_real_data.load_random_forest_data",
            side_effect=fake_loader,
        ), patch(
            "air_quality.models.random_forest.run_real_data.train_and_validate"
        ) as train, patch(
            "air_quality.models.random_forest.run_real_data.tune_model"
        ) as tune, patch.object(FoldPreprocessor, "fit", side_effect=AssertionError):
            plan = dry_run("unused", "S1", "tune", n_iter=2, n_splits=2)

        self.assertEqual(calls, [("S1", "train"), ("S1", "validation")])
        train.assert_not_called()
        tune.assert_not_called()
        self.assertTrue(plan["dry_run"])
        self.assertFalse(plan["training_started"])
        self.assertEqual(plan["train_rows"], len(self.train.X))
        self.assertEqual(plan["validation_rows"], len(self.validation.X))
        self.assertEqual(plan["pretransform_features"], len(self.s1_features))
        self.assertEqual(len(plan["metadata"]["cv"]["folds"]), 2)
        self.assertEqual(plan["metadata"]["cv"]["random_state"], 42)
        self.assertEqual(plan["n_iter"], 2)
        self.assertEqual(plan["search"]["n_iter_requested"], 2)
        self.assertEqual(plan["search"]["n_candidates_evaluated"], 2)
        self.assertEqual(plan["search"]["cv_fit_count"], 4)
        self.assertEqual(plan["search"]["refit_count"], 1)
        self.assertEqual(plan["search"]["model_n_jobs"], 1)
        self.assertEqual(
            plan["search"]["param_distributions"],
            {
                f"model__{name}": values
                for name, values in DEFAULT_PARAM_DISTRIBUTIONS.items()
            },
        )

    def test_baseline_rejects_parallel_jobs_before_loading_or_training(self):
        with patch(
            "air_quality.models.random_forest.run_real_data.load_random_forest_data"
        ) as loader, patch(
            "air_quality.models.random_forest.run_real_data.run_experiment"
        ) as experiment:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([
                    "--mode", "baseline",
                    "--n-jobs", "2",
                    "--run-id", "random_forest_S1_baseline_v1",
                ])
            loader.assert_not_called()
            experiment.assert_not_called()

        with patch(
            "air_quality.models.random_forest.run_real_data.load_random_forest_data"
        ) as loader:
            with self.assertRaisesRegex(ValueError, "only --n-jobs=1"):
                dry_run("unused", "S1", "baseline", n_jobs=2)
            loader.assert_not_called()

        with tempfile.TemporaryDirectory() as output_dir, patch(
            "air_quality.models.random_forest.run_real_data.run_baseline"
        ) as baseline:
            with self.assertRaisesRegex(ValueError, "only --n-jobs=1"):
                run_experiment(
                    self.train,
                    self.validation,
                    "S1",
                    "baseline",
                    "random_forest_S1_baseline_v1",
                    output_dir=output_dir,
                    n_jobs=2,
                )
            baseline.assert_not_called()

    def test_baseline_captures_source_provenance_before_training(self):
        events = []
        original_provenance = runner_module.preprocessing_metadata
        original_training = runner_module.train_and_validate

        def capture_provenance(*args, **kwargs):
            events.append("provenance")
            return original_provenance(*args, **kwargs)

        def train(*args, **kwargs):
            events.append("training")
            return original_training(*args, **kwargs)

        with patch.object(
            runner_module,
            "preprocessing_metadata",
            side_effect=capture_provenance,
        ), patch.object(
            runner_module,
            "train_and_validate",
            side_effect=train,
        ):
            run_baseline(self.train, self.validation, "S1", model_params={"n_estimators": 3})

        self.assertEqual(events, ["provenance", "training"])

    def test_tuning_and_dry_run_require_full_train_manifest(self):
        train_without_manifest = replace(self.train, train_manifest_hours=None)
        with self.assertRaisesRegex(ValueError, "complete train manifest"):
            run_tuning(train_without_manifest, self.validation, "S1")

        with patch(
            "air_quality.models.random_forest.run_real_data.load_random_forest_data",
            side_effect=lambda directory, scenario, split: (
                train_without_manifest if split == "train" else self.validation
            ),
        ):
            with self.assertRaisesRegex(ValueError, "complete train manifest"):
                dry_run("unused", "S1", "tune")

    def test_dry_run_cli_prints_plan_without_training(self):
        with patch(
            "air_quality.models.random_forest.run_real_data.load_random_forest_data",
            side_effect=lambda directory, scenario, split: (
                self.train if split == "train" else self.validation
            ),
        ), patch(
            "air_quality.models.random_forest.run_real_data.train_and_validate"
        ) as train, patch(
            "air_quality.models.random_forest.run_real_data.tune_model"
        ) as tune:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                plan = main(["--dry-run", "--mode", "baseline"])
        self.assertIn('"data_version"', output.getvalue())
        self.assertEqual(plan["metadata"]["mode"], "baseline")
        self.assertFalse(plan["training_started"])
        train.assert_not_called()
        tune.assert_not_called()

    def test_dry_run_reports_paths_without_creating_experiment_files(self):
        with tempfile.TemporaryDirectory() as output_dir:
            with patch(
                "air_quality.models.random_forest.run_real_data.load_random_forest_data",
                side_effect=lambda directory, scenario, split: (
                    self.train if split == "train" else self.validation
                ),
            ):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    plan = main([
                        "--scenario", "S1",
                        "--mode", "baseline",
                        "--run-id", "random_forest_S1_baseline_v1",
                        "--output-dir", output_dir,
                        "--dry-run",
                    ])

            expected_root = Path(output_dir)
            self.assertEqual(
                plan["planned_output_paths"],
                {
                    "pipeline": str(
                        expected_root / "artifacts/random_forest_S1_baseline_v1/pipeline.joblib"
                    ),
                    "metadata": str(
                        expected_root / "artifacts/random_forest_S1_baseline_v1/metadata.json"
                    ),
                    "metrics": str(
                        expected_root / "results/metrics/random_forest_S1_baseline_v1_validation.json"
                    ),
                    "predictions": str(
                        expected_root / "results/predictions/random_forest_S1_baseline_v1_validation.csv"
                    ),
                },
            )
            self.assertIn("planned_output_paths", output.getvalue())
            self.assertEqual(list(expected_root.iterdir()), [])

    def test_baseline_experiment_trains_exports_and_reloads_pipeline(self):
        with tempfile.TemporaryDirectory() as output_dir:
            result = run_experiment(
                self.train,
                self.validation,
                "S1",
                "baseline",
                "random_forest_S1_baseline_v1",
                output_dir=output_dir,
                model_params={
                    "n_estimators": 5,
                    "max_depth": 4,
                    "min_samples_leaf": 1,
                    "random_state": 13,
                },
            )
            expected_paths = {
                "pipeline": Path(output_dir)
                / "artifacts/random_forest_S1_baseline_v1/pipeline.joblib",
                "metadata": Path(output_dir)
                / "artifacts/random_forest_S1_baseline_v1/metadata.json",
                "metrics": Path(output_dir)
                / "results/metrics/random_forest_S1_baseline_v1_validation.json",
                "predictions": Path(output_dir)
                / "results/predictions/random_forest_S1_baseline_v1_validation.csv",
            }
            self.assertEqual(result["output_paths"], expected_paths)
            self.assertIsInstance(result["model"], Pipeline)
            self.assertEqual(result["metadata"]["model_params"]["n_estimators"], 5)
            self.assertTrue(all(path.is_file() for path in expected_paths.values()))
            self.assertFalse(
                (
                    Path(output_dir)
                    / "artifacts/random_forest_S1_baseline_v1/cv_results.csv"
                ).exists()
            )

            loaded = load_pipeline(
                "random_forest_S1_baseline_v1",
                output_dir=output_dir,
            )
            self.assertIsInstance(
                loaded.named_steps["preprocessor"],
                FoldPreprocessor,
            )
            np.testing.assert_allclose(
                loaded.predict(self.validation.X),
                result["predictions"],
            )

    def test_tuning_experiment_exports_best_estimator_and_cv_results(self):
        with tempfile.TemporaryDirectory() as output_dir:
            result = run_experiment(
                self.train,
                self.validation,
                "S1",
                "tune",
                "random_forest_S1_tuned_v1",
                output_dir=output_dir,
                model_params={"random_state": 17},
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
                random_state=17,
            )
            self.assertIs(result["model"], result["search"].best_estimator_)
            self.assertIn("cv_results", result["output_paths"])
            self.assertTrue(result["output_paths"]["cv_results"].is_file())
            loaded = load_pipeline(
                "random_forest_S1_tuned_v1",
                output_dir=output_dir,
            )
            np.testing.assert_allclose(
                loaded.predict(self.validation.X),
                result["predictions"],
            )

    def test_output_collision_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as output_dir:
            artifact_dir = (
                Path(output_dir)
                / "artifacts/random_forest_S1_baseline_v1"
            )
            artifact_dir.mkdir(parents=True)
            sentinel = artifact_dir / "pipeline.joblib"
            sentinel.write_bytes(b"existing run")

            with patch(
                "air_quality.models.random_forest.run_real_data.run_baseline"
            ) as baseline:
                with self.assertRaises(FileExistsError):
                    run_experiment(
                        self.train,
                        self.validation,
                        "S1",
                        "baseline",
                        "random_forest_S1_baseline_v1",
                        output_dir=output_dir,
                    )
            baseline.assert_not_called()
            self.assertEqual(sentinel.read_bytes(), b"existing run")

    def test_invalid_run_id_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as output_dir, patch(
            "air_quality.models.random_forest.run_real_data.run_baseline"
        ) as baseline:
            with self.assertRaises(ValueError):
                run_experiment(
                    self.train,
                    self.validation,
                    "S1",
                    "baseline",
                    "random_forest_S2_../escape",
                    output_dir=output_dir,
                )
        baseline.assert_not_called()

    def test_training_failure_does_not_call_export(self):
        with tempfile.TemporaryDirectory() as output_dir, patch(
            "air_quality.models.random_forest.run_real_data.run_baseline",
            side_effect=RuntimeError("training failed"),
        ), patch(
            "air_quality.models.random_forest.run_real_data.save_run_outputs"
        ) as save:
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                run_experiment(
                    self.train,
                    self.validation,
                    "S1",
                    "baseline",
                    "random_forest_S1_baseline_v1",
                    output_dir=output_dir,
                )
            save.assert_not_called()
            self.assertEqual(list(Path(output_dir).iterdir()), [])

    def test_export_failure_is_propagated(self):
        with tempfile.TemporaryDirectory() as output_dir, patch(
            "air_quality.models.random_forest.run_real_data.save_run_outputs",
            side_effect=OSError("export failed"),
        ):
            with self.assertRaisesRegex(OSError, "export failed"):
                run_experiment(
                    self.train,
                    self.validation,
                    "S1",
                    "baseline",
                    "random_forest_S1_baseline_v1",
                    output_dir=output_dir,
                    model_params={"n_estimators": 3, "min_samples_leaf": 1},
                )

    def test_baseline_trains_shared_preprocessor_and_returns_aligned_real_predictions(self):
        result = run_baseline(
            self.train,
            self.validation,
            "S1",
            model_params={
                "n_estimators": 8,
                "max_depth": 4,
                "min_samples_leaf": 1,
                "random_state": 7,
            },
        )
        self.assertIsInstance(result["model"], Pipeline)
        self.assertIsInstance(result["model"].named_steps["preprocessor"], FoldPreprocessor)
        self.assertIsInstance(result["model"].named_steps["model"], RandomForestRegressor)
        check_is_fitted(result["model"].named_steps["model"])
        self.assertEqual(len(result["predictions"]), len(self.validation.X))
        pd.testing.assert_frame_equal(result["validation_keys"], self.validation.keys)
        np.testing.assert_array_equal(result["y_true"], self.validation.y)

        expected = np.clip(result["model"].predict(self.validation.X), 0.0, None)
        np.testing.assert_allclose(result["predictions"], expected)
        self._assert_metrics_match(result["metrics"], self.validation.y, expected)
        fitted_preprocessor = result["model"].named_steps["preprocessor"]
        expected_training_median = self.train.X["TEMP"].median()
        self.assertEqual(
            fitted_preprocessor.base_pooled_medians_["TEMP"],
            expected_training_median,
        )
        self.assertLess(self.train.timestamps.max(), self.validation.timestamps.min())

    def test_tuning_uses_refitted_best_estimator_and_preserves_search_results(self):
        result = run_tuning(
            self.train,
            self.validation,
            "S1",
            model_params={"random_state": 11},
            param_distributions={
                "n_estimators": [3, 4],
                "max_depth": [4],
                "min_samples_leaf": [1],
                "max_features": [1.0],
                "max_samples": [None],
            },
            n_iter=2,
            n_splits=2,
            n_jobs=1,
            random_state=11,
        )
        self.assertIs(result["model"], result["search"].best_estimator_)
        self.assertIn("mean_test_score", result["cv_results"])
        self.assertIsInstance(result["model"], Pipeline)
        self.assertIsInstance(result["model"].named_steps["preprocessor"], FoldPreprocessor)
        self.assertIsInstance(result["model"].named_steps["model"], RandomForestRegressor)
        self.assertEqual(result["metadata"]["cv"]["n_splits"], 2)
        self.assertEqual(len(result["metadata"]["cv"]["folds"]), 2)
        self.assertEqual(result["metadata"]["cv"]["cv_rmse"], -result["search"].best_score_)
        self.assertEqual(result["metadata"]["best_params"], result["search"].best_params_)
        search_metadata = result["metadata"]["search"]
        self.assertEqual(
            search_metadata["algorithm"],
            "sklearn.model_selection.RandomizedSearchCV",
        )
        self.assertEqual(
            search_metadata["param_distributions"],
            {
                f"model__{name}": values
                for name, values in {
                    "n_estimators": [3, 4],
                    "max_depth": [4],
                    "min_samples_leaf": [1],
                    "max_features": [1.0],
                    "max_samples": [None],
                }.items()
            },
        )
        self.assertEqual(search_metadata["n_iter_requested"], 2)
        self.assertEqual(search_metadata["n_candidates_evaluated"], 2)
        self.assertEqual(search_metadata["cv_splits"], 2)
        self.assertEqual(search_metadata["cv_fit_count"], 4)
        self.assertEqual(search_metadata["refit_count"], 1)
        self.assertEqual(search_metadata["random_state"], 11)
        self.assertEqual(search_metadata["n_jobs"], 1)
        self.assertEqual(search_metadata["model_n_jobs"], 1)
        self.assertEqual(search_metadata["optimization_metric"], "negative clipped RMSE")
        self.assertEqual(search_metadata["best_params"], result["search"].best_params_)
        self.assertEqual(search_metadata["best_cv_rmse"], -result["search"].best_score_)
        self.assertEqual(len(result["predictions"]), len(self.validation.X))
        pd.testing.assert_frame_equal(result["validation_keys"], self.validation.keys)

        expected = np.clip(result["model"].predict(self.validation.X), 0.0, None)
        np.testing.assert_allclose(result["predictions"], expected)
        self._assert_metrics_match(result["metrics"], self.validation.y, expected)
        self.assertEqual(
            result["metadata"]["cv"]["behavior"],
            "full_training_manifest_hours_mapped_to_observed_rows",
        )
        self.assertEqual(
            result["metadata"]["cv"]["cv_method"],
            "TimeSeriesSplit_on_full_train_manifest",
        )
        self.assertEqual(result["metadata"]["cv"]["random_state"], 11)

        with patch(
            "air_quality.models.random_forest.run_real_data.load_random_forest_data",
            side_effect=lambda directory, scenario, split: (
                self.train if split == "train" else self.validation
            ),
        ):
            plan = dry_run(
                "unused",
                "S1",
                "tune",
                n_iter=2,
                n_splits=2,
                random_state=11,
                model_params={"random_state": 11},
            )
        self.assertEqual(plan["metadata"]["cv"]["random_state"], 11)
        self.assertEqual(
            plan["metadata"]["cv"]["folds"],
            result["metadata"]["cv"]["folds"],
        )
        expected_splits = hourly_time_splits(
            self.train.timestamps,
            self.train.train_manifest_hours,
            n_splits=2,
        )
        for expected, actual, fold_metadata in zip(
            expected_splits,
            result["search"].cv,
            result["metadata"]["cv"]["folds"],
            strict=True,
        ):
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
            self.assertEqual(fold_metadata["train_rows"], len(expected[0]))
            self.assertEqual(fold_metadata["validation_rows"], len(expected[1]))

    def test_rejects_different_scenarios_and_incompatible_contracts(self):
        s2_validation = self._bundle(
            "S2", "validation", periods=6, start="2026-01-01 18:00"
        )
        with self.assertRaises(ValueError):
            run_baseline(self.train, s2_validation, "S1")

        other_manifest = dict(self.manifest, data_version="other")
        incompatible_validation = self._bundle(
            "S1", "validation", periods=6, start="2026-01-01 18:00",
            manifest=other_manifest,
        )
        with self.assertRaises(ValueError):
            run_baseline(self.train, incompatible_validation, "S1")

    def test_rejects_overlapping_train_and_validation_timestamps(self):
        overlapping_keys = self.validation.keys.copy()
        overlapping_times = self.train.timestamps[-1:].append(
            self.validation.timestamps[1:]
        )
        overlapping_keys.loc[0, "datetime"] = self.train.timestamps[-1]
        overlapping = replace(
            self.validation,
            timestamps=overlapping_times,
            keys=overlapping_keys,
        )
        with self.assertRaises(ValueError):
            run_baseline(self.train, overlapping, "S1")

    def test_metadata_hash_commit_params_cv_and_runtime_versions(self):
        result = run_baseline(
            self.train,
            self.validation,
            "S1",
            model_params={"n_estimators": 3, "random_state": 9},
        )
        metadata = result["metadata"]
        repo = Path(__file__).resolve().parents[1]
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        source = repo / "src" / "air_quality" / "features" / "fold_preprocessor.py"
        self.assertEqual(metadata["model_name"], "RandomForestRegressor")
        self.assertEqual(metadata["scenario"], "S1")
        self.assertEqual(metadata["mode"], "baseline")
        self.assertEqual(metadata["data_version"], DATA_VERSION)
        self.assertEqual(metadata["feature_order"], self.s1_features)
        self.assertEqual(
            metadata["feature_order_sha256"],
            feature_order_hash(self.s1_features),
        )
        self.assertEqual(
            metadata["fold_preprocessor_sha256"],
            hashlib.sha256(source.read_bytes()).hexdigest(),
        )
        self.assertEqual(metadata["git_commit"], commit)
        self.assertEqual(metadata["train_rows"], len(self.train.X))
        self.assertEqual(metadata["validation_rows"], len(self.validation.X))
        self.assertEqual(metadata["model_params"]["n_estimators"], 3)
        self.assertEqual(metadata["versions"]["scikit_learn"], sklearn.__version__)
        self.assertIsNone(metadata["cv"])

    @staticmethod
    def _assert_metrics_match(metrics, y_true, predictions):
        mse = mean_squared_error(y_true, predictions)
        np.testing.assert_allclose(metrics["rmse"], np.sqrt(mse))
        np.testing.assert_allclose(metrics["mse"], mse)
        np.testing.assert_allclose(metrics["mae"], mean_absolute_error(y_true, predictions))
        np.testing.assert_allclose(metrics["r2"], r2_score(y_true, predictions))


if __name__ == "__main__":
    unittest.main()
