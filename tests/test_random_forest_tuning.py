import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from air_quality.models.random_forest.cv import hourly_time_splits
from air_quality.models.random_forest.tuning import (
    DEFAULT_PARAM_DISTRIBUTIONS,
    _clipped_rmse,
    tune_model,
)


class FitRecordingTransformer(TransformerMixin, BaseEstimator):
    fit_rows = []

    def fit(self, X, y=None):
        self.fit_rows_ = tuple(np.asarray(X)[:, 0].astype(int))
        type(self).fit_rows.append(self.fit_rows_)
        return self

    def transform(self, X):
        return np.asarray(X)


class RandomForestTuningTests(unittest.TestCase):
    def setUp(self):
        self.timestamps = pd.date_range(
            "2026-01-01",
            periods=24,
            freq="h",
        ).repeat(2)
        hours = np.repeat(np.arange(24, dtype=float), 2)
        stations = np.tile([0.0, 1.0], 24)
        row_ids = np.arange(len(self.timestamps), dtype=float)
        self.X = np.column_stack((row_ids, hours, stations))
        self.y = 2.0 + 0.4 * hours + 0.6 * stations
        self.param_distributions = {
            "n_estimators": [3, 4],
            "max_depth": [2],
            "min_samples_leaf": [1],
            "max_features": [1.0],
            "max_samples": [None],
        }

    def search(self, **kwargs):
        options = {
            "param_distributions": self.param_distributions,
            "n_iter": 2,
            **kwargs,
        }
        return tune_model(
            self.X,
            self.y,
            self.timestamps,
            **options,
        )

    def test_runs_randomized_search_and_refits_full_training_data(self):
        search = self.search(n_splits=3)

        self.assertIsInstance(search, RandomizedSearchCV)
        self.assertTrue(search.refit)
        self.assertEqual(search.error_score, "raise")
        self.assertFalse(search.return_train_score)
        self.assertEqual(search.pre_dispatch, "n_jobs")
        self.assertEqual(len(search.cv_results_["params"]), 2)
        self.assertTrue(search.best_params_)
        self.assertLess(search.best_score_, 0.0)
        self.assertIsInstance(search.best_estimator_, Pipeline)
        self.assertIsInstance(
            search.best_estimator_.named_steps["model"],
            RandomForestRegressor,
        )
        check_is_fitted(search.best_estimator_.named_steps["model"])
        self.assertEqual(search.best_estimator_.named_steps["model"].n_jobs, 1)
        self.assertEqual(search.best_estimator_.named_steps["model"].n_features_in_, 3)
        self.assertEqual(
            set(search.best_params_),
            {f"model__{name}" for name in self.param_distributions},
        )
        predictions = search.best_estimator_.predict(self.X)
        self.assertEqual(predictions.shape, self.y.shape)
        self.assertTrue(np.isfinite(predictions).all())

    def test_default_search_space_matches_rf_starting_grid(self):
        self.assertEqual(
            DEFAULT_PARAM_DISTRIBUTIONS,
            {
                "n_estimators": [80, 120, 160],
                "max_depth": [12, 18, 24],
                "min_samples_leaf": [2, 5, 10],
                "min_samples_split": [2, 5, 10],
                "max_features": [0.5, 0.7, 1.0],
                "max_samples": [0.7, 0.85, None],
            },
        )

    def test_search_uses_hourly_grouped_folds_and_negative_rmse(self):
        search = self.search(n_splits=3)
        expected_folds = hourly_time_splits(self.timestamps, n_splits=3)

        self.assertEqual(len(search.cv), len(expected_folds))
        fold_scores = []
        for (expected_train, expected_val), (actual_train, actual_val) in zip(
            expected_folds,
            search.cv,
            strict=True,
        ):
            np.testing.assert_array_equal(actual_train, expected_train)
            np.testing.assert_array_equal(actual_val, expected_val)
            self.assertFalse(set(actual_train) & set(actual_val))
            self.assertFalse(
                set(self.timestamps[actual_train])
                & set(self.timestamps[actual_val])
            )
            model = clone(search.best_estimator_)
            model.fit(self.X[actual_train], self.y[actual_train])
            predictions = np.clip(model.predict(self.X[actual_val]), 0.0, None)
            fold_scores.append(
                -np.sqrt(mean_squared_error(self.y[actual_val], predictions))
            )

        self.assertAlmostEqual(search.best_score_, float(np.mean(fold_scores)))

    def test_valid_external_cv_splits_remain_supported(self):
        expected = hourly_time_splits(self.timestamps, n_splits=3)
        search = self.search(cv_splits=expected)

        for actual, wanted in zip(search.cv, expected, strict=True):
            np.testing.assert_array_equal(actual[0], wanted[0])
            np.testing.assert_array_equal(actual[1], wanted[1])

    def test_external_cv_splits_reject_invalid_indices_and_fold_shapes(self):
        canonical = hourly_time_splits(self.timestamps, n_splits=3)

        def altered_first_fold(train=None, validation=None):
            folds = [(left.copy(), right.copy()) for left, right in canonical]
            folds[0] = (
                folds[0][0] if train is None else train,
                folds[0][1] if validation is None else validation,
            )
            return folds

        invalid_splits = {
            "negative index": altered_first_fold(
                train=np.append(canonical[0][0], -1)
            ),
            "out-of-range index": altered_first_fold(
                train=np.append(canonical[0][0], len(self.X))
            ),
            "empty partition": altered_first_fold(train=np.array([], dtype=int)),
            "duplicate index": altered_first_fold(
                train=np.append(canonical[0][0], canonical[0][0][0])
            ),
            "overlap": altered_first_fold(
                train=np.sort(np.append(canonical[0][0], canonical[0][1][0]))
            ),
            "non-integer index": altered_first_fold(
                train=canonical[0][0].astype(float)
            ),
            "non-chronological fold": altered_first_fold(
                train=canonical[0][1],
                validation=canonical[0][0],
            ),
            "wrong fold count": canonical[:-1],
        }
        for description, folds in invalid_splits.items():
            with self.subTest(description=description), self.assertRaises(ValueError):
                self.search(cv_splits=folds)

    def test_external_cv_splits_reject_hour_leakage_and_gap_violations(self):
        canonical = hourly_time_splits(self.timestamps, n_splits=3)
        train, validation = canonical[0]
        same_hour = self.timestamps[train[-1]]
        peer = np.flatnonzero(self.timestamps == same_hour)[0]
        leaking = [(train.copy(), validation.copy())] + [
            (left.copy(), right.copy()) for left, right in canonical[1:]
        ]
        leaking[0] = (
            train[train != peer],
            np.sort(np.append(validation, peer)),
        )
        with self.assertRaisesRegex(ValueError, "same hour"):
            self.search(cv_splits=leaking)
        with self.assertRaisesRegex(ValueError, "gap_hours"):
            self.search(cv_splits=canonical, gap_hours=1)

    def test_manifest_cv_splits_must_match_canonical_manifest_folds(self):
        manifest = pd.date_range("2026-01-01", periods=24, freq="h")
        observed = manifest.delete([2, 5, 9]).repeat(2)
        X = np.zeros((len(observed), 1))
        y = np.ones(len(observed))
        observed_only_splits = hourly_time_splits(observed, n_splits=3)

        with self.assertRaisesRegex(ValueError, "full-manifest protocol"):
            tune_model(
                X,
                y,
                observed,
                cv_splits=observed_only_splits,
                manifest_hours=manifest,
                n_splits=3,
                param_distributions=self.param_distributions,
                n_iter=1,
            )
        with self.assertRaisesRegex(ValueError, "cannot both"):
            tune_model(
                X,
                y,
                observed,
                cv_splits=hourly_time_splits(observed, manifest, n_splits=3),
                manifest_hours=manifest,
                train_manifest=manifest,
                n_splits=3,
                param_distributions=self.param_distributions,
                n_iter=1,
            )

    def test_clipped_rmse_matches_manual_score_and_rejects_nonfinite_predictions(self):
        y_true = np.array([0.0, 2.0, 4.0])
        y_pred = np.array([-3.0, 1.0, 5.0])
        expected = np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 0.0, None)))

        self.assertEqual(_clipped_rmse(y_true, y_pred), float(expected))
        with self.assertRaises(ValueError):
            _clipped_rmse(y_true, np.array([0.0, np.inf, 2.0]))

    def test_fixed_random_state_repeats_sampled_parameters_and_scores(self):
        first = self.search(random_state=13)
        second = self.search(random_state=13)

        self.assertEqual(first.cv_results_["params"], second.cv_results_["params"])
        self.assertEqual(first.best_params_, second.best_params_)
        np.testing.assert_array_equal(
            first.cv_results_["mean_test_score"],
            second.cv_results_["mean_test_score"],
        )
        np.testing.assert_array_equal(
            first.best_estimator_.predict(self.X),
            second.best_estimator_.predict(self.X),
        )

    def test_preprocessor_fits_each_fold_train_then_full_training_rows(self):
        FitRecordingTransformer.fit_rows.clear()
        preprocessor = FitRecordingTransformer()
        search = self.search(preprocessor=preprocessor, n_splits=3)

        expected_folds = hourly_time_splits(self.timestamps, n_splits=3)
        expected_fold_rows = [
            tuple(self.X[train, 0].astype(int)) for train, _ in expected_folds
        ]
        observed_rows = FitRecordingTransformer.fit_rows
        self.assertEqual(len(observed_rows), 2 * len(expected_folds) + 1)
        self.assertCountEqual(
            observed_rows[:-1],
            expected_fold_rows * 2,
        )
        self.assertEqual(observed_rows[-1], tuple(self.X[:, 0].astype(int)))
        self.assertFalse(hasattr(preprocessor, "fit_rows_"))

        fitted_preprocessor = search.best_estimator_.named_steps["preprocessor"]
        self.assertEqual(fitted_preprocessor.fit_rows_, tuple(self.X[:, 0].astype(int)))
        self.assertTrue(np.isfinite(search.best_estimator_.predict(self.X)).all())

    def test_no_preprocessor_still_uses_pipeline_passthrough(self):
        search = self.search()

        self.assertIsInstance(search.best_estimator_, Pipeline)
        self.assertEqual(search.best_estimator_.named_steps["preprocessor"], "passthrough")

    def test_rejects_mismatched_lengths_and_invalid_targets(self):
        with self.assertRaises(ValueError):
            tune_model(self.X, self.y[:-1], self.timestamps)
        with self.assertRaises(ValueError):
            tune_model(self.X[:-1], self.y, self.timestamps)
        with self.assertRaises(ValueError):
            tune_model(self.X, self.y, self.timestamps[:-1])

        for target in (
            np.append(self.y[:-1], -1.0),
            np.append(self.y[:-1], np.nan),
            self.y.reshape(-1, 1),
        ):
            with self.subTest(target=target.shape), self.assertRaises(ValueError):
                tune_model(self.X, target, self.timestamps)

    def test_rejects_empty_unknown_and_forbidden_search_parameters(self):
        invalid_spaces = (
            {},
            {"not_a_parameter": [1]},
            {"model__max_depth": [2]},
            {"random_state": [1]},
            {"n_jobs": [2]},
            {"max_depth": []},
        )
        for space in invalid_spaces:
            with self.subTest(space=space), self.assertRaises(ValueError):
                self.search(param_distributions=space)

    def test_rejects_incompatible_bootstrap_and_max_samples_combinations(self):
        with self.assertRaises(ValueError):
            self.search(
                param_distributions={
                    "bootstrap": [False],
                    "max_samples": [0.7, None],
                }
            )
        with self.assertRaises(ValueError):
            self.search(
                model_params={"bootstrap": False},
                param_distributions=None,
            )

    def test_rejects_conflicting_model_parallelism_and_random_state(self):
        with self.assertRaises(ValueError):
            self.search(model_params={"n_jobs": 2})
        with self.assertRaises(ValueError):
            self.search(random_state=7, model_params={"random_state": 8})


if __name__ == "__main__":
    unittest.main()
