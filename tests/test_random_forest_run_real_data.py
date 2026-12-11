import contextlib
import hashlib
import io
import subprocess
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
from air_quality.models.random_forest.data_integration import (
    DATA_VERSION,
    RandomForestDataBundle,
    feature_order_hash,
)
from air_quality.models.random_forest.run_real_data import (
    TRAINING_BLOCK_MESSAGE,
    build_parser,
    dry_run,
    main,
    run_baseline,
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
        )

    def test_parser_defaults_and_valid_cli_arguments(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.scenario, "S1")
        self.assertEqual(args.mode, "baseline")
        self.assertFalse(args.dry_run)

        args = build_parser().parse_args([
            "--scenario", "S2", "--mode", "tune", "--data-dir", "data",
            "--n-iter", "4", "--n-splits", "2", "--gap-hours", "1",
            "--n-jobs", "-1", "--dry-run",
        ])
        self.assertEqual((args.scenario, args.mode), ("S2", "tune"))
        self.assertEqual((args.n_iter, args.n_splits, args.gap_hours, args.n_jobs), (4, 2, 1, -1))
        self.assertTrue(args.dry_run)

    def test_parser_rejects_invalid_cli_arguments(self):
        for arguments in (
            ["--scenario", "S3"],
            ["--mode", "search"],
            ["--n-iter", "0"],
            ["--n-splits", "1"],
            ["--gap-hours", "-1"],
            ["--n-jobs", "0"],
        ):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(
                io.StringIO()
            ), self.assertRaises(SystemExit):
                build_parser().parse_args(arguments)

    def test_default_and_non_dry_run_cli_never_start_training(self):
        with patch(
            "air_quality.models.random_forest.run_real_data.load_random_forest_data"
        ) as loader:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                main([])
            self.assertEqual(error.exception.code, 2)
            loader.assert_not_called()
        self.assertIn(TRAINING_BLOCK_MESSAGE, stderr.getvalue())

    def test_cli_rejects_real_training_until_team_decisions(self):
        with patch(
            "air_quality.models.random_forest.run_real_data.load_random_forest_data"
        ) as loader:
            with self.assertRaises(SystemExit) as error:
                main(["--mode", "tune"])
            self.assertEqual(error.exception.code, 2)
            loader.assert_not_called()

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
        self.assertEqual(plan["n_iter"], 2)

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
        self.assertEqual(len(result["predictions"]), len(self.validation.X))
        pd.testing.assert_frame_equal(result["validation_keys"], self.validation.keys)

        expected = np.clip(result["model"].predict(self.validation.X), 0.0, None)
        np.testing.assert_allclose(result["predictions"], expected)
        self._assert_metrics_match(result["metrics"], self.validation.y, expected)
        self.assertEqual(result["metadata"]["cv"]["behavior"], "observed_train_timestamps (temporary)")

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
