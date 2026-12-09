import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error

from air_quality.models.gradient_boosting.tuning import (
    hourly_time_splits,
    tune_model,
)


class RecordingTransformer(TransformerMixin, BaseEstimator):
    seen = []

    def fit(self, X, y=None):
        type(self).seen.append(np.asarray(X)[:, 0].copy())
        return self

    def transform(self, X):
        return X


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.times = pd.date_range("2020-01-01", periods=24, freq="h").repeat(2)
        self.X = np.arange(48, dtype=float).reshape(-1, 1)
        self.y = self.X[:, 0] * 2
        self.params = {"n_estimators": [5, 10], "max_depth": [1]}

    def search(self, **kwargs):
        return tune_model(
            self.X, self.y, self.times,
            param_distributions=self.params, n_iter=2, **kwargs
        )

    def test_same_hour_is_never_split_and_gap_is_respected(self):
        for train, val in hourly_time_splits(self.times, gap_hours=2):
            self.assertLess(self.times[train].max(), self.times[val].min() - pd.Timedelta(2, unit="h"))
            for indices in (train, val):
                counts = pd.Series(self.times[indices]).value_counts()
                self.assertTrue((counts == 2).all())

    def test_unsorted_missing_and_subhour_times_are_rejected(self):
        for times in (self.times[::-1], [pd.NaT], [], ["2020-01-01 00:30"]):
            with self.subTest(times=str(times)), self.assertRaises(ValueError):
                hourly_time_splits(times)

    def test_invalid_gap_and_insufficient_hours_are_rejected(self):
        for gap in (-1, 1.5, True, 100):
            with self.subTest(gap=gap), self.assertRaises(ValueError):
                hourly_time_splits(self.times, gap_hours=gap)
        with self.assertRaises(ValueError):
            hourly_time_splits(self.times[:2])

    def test_search_score_matches_manual_fold_rmse_and_is_repeatable(self):
        first, second = self.search(), self.search()
        self.assertEqual(first.best_params_, second.best_params_)
        np.testing.assert_allclose(first.predict(self.X), second.predict(self.X))
        from sklearn.base import clone
        scores = []
        for train, val in hourly_time_splits(self.times):
            model = clone(first.best_estimator_).fit(self.X[train], self.y[train])
            scores.append(-np.sqrt(mean_squared_error(self.y[val], model.predict(self.X[val]))))
        self.assertAlmostEqual(first.best_score_, np.mean(scores))

    def test_preprocessor_fits_only_fold_training_then_full_training(self):
        RecordingTransformer.seen = []
        self.search(preprocessor=RecordingTransformer())
        seen = RecordingTransformer.seen
        folds = hourly_time_splits(self.times)
        self.assertEqual(len(seen), 2 * len(folds) + 1)
        for index, values in enumerate(seen[:-1]):
            np.testing.assert_array_equal(values, self.X[folds[index % 3][0], 0])
        np.testing.assert_array_equal(seen[-1], self.X[:, 0])

    def test_imputer_is_fit_in_pipeline_and_original_is_unfitted(self):
        self.X[4, 0] = np.nan
        imputer = SimpleImputer()
        search = self.search(preprocessor=imputer)
        self.assertFalse(hasattr(imputer, "statistics_"))
        self.assertTrue(np.isfinite(search.predict(self.X)).all())

    def test_length_and_parameter_errors(self):
        with self.assertRaises(ValueError):
            tune_model(self.X, self.y[:-1], self.times)
        for params in ({}, {"unknown": [1]}):
            with self.assertRaises(ValueError):
                tune_model(self.X, self.y, self.times, param_distributions=params)


if __name__ == "__main__":
    unittest.main()
