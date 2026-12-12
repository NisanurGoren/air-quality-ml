import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost.core import XGBoostError

from air_quality.models.xgboost.cv import build_time_series_cv
from air_quality.models.xgboost.optimization import optimize_hyperparameters


class FitRecordingScaler(StandardScaler):
    """Her klonun fit sırasında gördüğü özgün satır kimliklerini kaydeder."""

    def fit(self, X, y=None):
        self.fit_rows.append(tuple(X.index))
        return super().fit(X, y)


class XGBoostOptimizationTests(unittest.TestCase):
    def setUp(self):
        hours = pd.date_range("2026-01-01", periods=12, freq="h")
        self.manifest = pd.DataFrame({"datetime": hours, "split": "train"})
        self.metadata = pd.MultiIndex.from_product(
            [["A", "B"], hours], names=["station", "datetime"]
        ).to_frame(index=False).sample(frac=1, random_state=7)
        rng = np.random.default_rng(42)
        self.X = pd.DataFrame(
            rng.normal(size=(len(self.metadata), 2)),
            columns=["feature_a", "feature_b"],
            index=self.metadata.index,
        )
        self.y = 2 * self.X["feature_a"] - self.X["feature_b"]
        self.space = {"n_estimators": [3, 5], "max_depth": [2, 3]}

    def optimize(self, **kwargs):
        options = {"n_iter": 2, "param_distributions": self.space, **kwargs}
        return optimize_hyperparameters(
            self.X, self.y, self.metadata, self.manifest, **options
        )

    def test_search_uses_hourly_folds_and_returns_fitted_best_model(self):
        result = self.optimize(n_splits=2)
        search = result.search
        self.assertIsInstance(search, RandomizedSearchCV)
        self.assertEqual(search.scoring, "neg_root_mean_squared_error")
        self.assertTrue(search.refit)
        self.assertEqual(search.error_score, "raise")
        expected_folds = build_time_series_cv(self.metadata, self.manifest, n_splits=2)
        for expected, actual in zip(expected_folds, search.cv, strict=True):
            np.testing.assert_array_equal(expected[0], actual[0])
            np.testing.assert_array_equal(expected[1], actual[1])

        candidates = search.cv_results_["params"]
        self.assertEqual(len(candidates), 2)
        for params in candidates:
            self.assertEqual(params.keys(), self.space.keys())
            for name, value in params.items():
                self.assertIn(value, self.space[name])
        self.assertEqual(search.best_params_, candidates[search.best_index_])
        self.assertLess(search.best_score_, 0)
        self.assertEqual(result.best_cv_rmse, -search.best_score_)
        self.assertGreaterEqual(result.optimization_seconds, 0)
        self.assertEqual(search.best_estimator_.get_params()["n_jobs"], 1)
        predictions = search.best_estimator_.predict(self.X)
        self.assertEqual(predictions.shape, (len(self.X),))
        self.assertTrue(np.isfinite(predictions).all())

    def test_direct_api_accepts_scipy_distributions(self):
        result = self.optimize(
            param_distributions={"max_depth": randint(2, 4), "n_estimators": [2]},
            n_splits=2,
        )
        self.assertIn(result.search.best_params_["max_depth"], (2, 3))
        self.assertTrue(np.isfinite(result.search.predict(self.X)).all())

    def test_fixed_random_state_repeats_search_and_scores(self):
        first = self.optimize(random_state=19)
        second = self.optimize(random_state=19)
        self.assertEqual(first.search.cv_results_["params"], second.search.cv_results_["params"])
        self.assertEqual(first.search.best_params_, second.search.best_params_)
        np.testing.assert_array_equal(
            first.search.cv_results_["mean_test_score"],
            second.search.cv_results_["mean_test_score"],
        )

    def test_pipeline_fits_independently_on_each_fold_and_refits_on_all_rows(self):
        # Clones share only this audit list. Each scaler still learns its own statistics.
        fit_rows = []
        with patch.object(FitRecordingScaler, "fit_rows", fit_rows, create=True):
            preprocessor = FitRecordingScaler()
            search = self.optimize(preprocessor=preprocessor).search

        train_rows = [tuple(self.X.iloc[train].index) for train, _ in search.cv]
        self.assertCountEqual(fit_rows[:-1], train_rows * search.n_iter)
        self.assertEqual(fit_rows[-1], tuple(self.X.index))
        self.assertFalse(hasattr(preprocessor, "mean_"))
        self.assertEqual(set(search.best_params_), {"model__n_estimators", "model__max_depth"})
        fitted = search.best_estimator_.named_steps
        self.assertEqual(fitted["preprocessor"].n_samples_seen_, len(self.X))
        self.assertEqual(
            fitted["model"].get_booster().num_boosted_rounds(),
            search.best_params_["model__n_estimators"],
        )
        self.assertTrue(np.isfinite(search.predict(self.X)).all())

    def test_inputs_are_preserved(self):
        frames = self.X, self.y, self.metadata, self.manifest
        originals = [frame.copy(deep=True) for frame in frames]
        space = {name: values.copy() for name, values in self.space.items()}
        self.optimize(preprocessor=StandardScaler())
        pd.testing.assert_frame_equal(self.X, originals[0])
        pd.testing.assert_series_equal(self.y, originals[1])
        pd.testing.assert_frame_equal(self.metadata, originals[2])
        pd.testing.assert_frame_equal(self.manifest, originals[3])
        self.assertEqual(self.space, space)

    def test_inconsistent_row_counts_are_rejected(self):
        for shortened in range(3):
            with self.subTest(shortened=shortened):
                args = [self.X, self.y, self.metadata]
                args[shortened] = args[shortened].iloc[:-1]
                with self.assertRaises(ValueError):
                    optimize_hyperparameters(*args, self.manifest)

    def test_search_propagates_failed_fit(self):
        with self.assertRaises(XGBoostError):
            self.optimize(
                n_iter=2,
                param_distributions={"n_estimators": [3], "subsample": [0.8, 2.0]},
            )

    def test_search_cannot_override_model_thread_limit(self):
        with self.assertRaisesRegex(ValueError, "n_jobs"):
            self.optimize(param_distributions={"n_jobs": [2]})

    def test_search_rejects_prefixed_model_parameters(self):
        with self.assertRaisesRegex(ValueError, "model__max_depth"):
            self.optimize(
                preprocessor=StandardScaler(),
                param_distributions={"model__max_depth": [2]},
            )


if __name__ == "__main__":
    unittest.main()
