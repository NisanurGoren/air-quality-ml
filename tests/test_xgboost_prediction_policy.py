import pickle
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from air_quality.models.xgboost.feature_importance import compute_permutation_importance
from air_quality.models.xgboost.model import build_model
from air_quality.models.xgboost.optimization import optimize_hyperparameters
from air_quality.models.xgboost.prediction_policy import (
    apply_prediction_policy,
    compute_rmse,
    make_rmse_scorer,
)


class FitRecordingScaler(StandardScaler):
    def fit(self, X, y=None):
        self.fit_rows.append(tuple(X.index))
        return super().fit(X, y)


def clipped_rmse_reference(actual, predicted):
    return root_mean_squared_error(actual, np.maximum(predicted, 0))


class XGBoostPredictionPolicyTests(unittest.TestCase):
    def test_policies_preserve_input_and_nonnegative_values(self):
        predicted = np.array([-5.0, 0.0, 10.125, 25.0])
        raw = apply_prediction_policy(predicted)
        clipped = apply_prediction_policy(predicted, policy="clip_zero")
        np.testing.assert_array_equal(raw, [-5, 0, 10.125, 25])
        np.testing.assert_array_equal(clipped, [0, 0, 10.125, 25])
        raw[0], clipped[1] = 10, 20
        np.testing.assert_array_equal(predicted, [-5, 0, 10.125, 25])

    def test_rmse_is_unrounded_and_policy_applies_only_to_predictions(self):
        actual = np.array([5, 10, 20])
        predicted = np.array([-5, 10, 25])
        self.assertAlmostEqual(compute_rmse(actual, predicted), np.sqrt(125 / 3))
        self.assertAlmostEqual(compute_rmse(actual, predicted, policy="clip_zero"), np.sqrt(50 / 3))
        self.assertEqual(compute_rmse([-2], [-5], policy="clip_zero"), 2)
        np.testing.assert_array_equal(actual, [5, 10, 20])

    def test_invalid_policy_and_values_raise(self):
        for values in ([np.nan], [np.inf], [-np.inf], [], [[1]], ["5"], [1j]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                apply_prediction_policy(values, policy="clip_zero")
        with self.assertRaises(ValueError):
            compute_rmse([np.nan], [0])
        with self.assertRaises(ValueError):
            compute_rmse([1, 2], [0])
        with self.assertRaisesRegex(ValueError, "politika"):
            apply_prediction_policy([1], policy="unknown")
        with self.assertRaisesRegex(ValueError, "politika"):
            make_rmse_scorer("unknown")

    def test_clipped_scorer_is_serializable_and_returns_negative_rmse(self):
        X = np.arange(6).reshape(-1, 1)
        y = np.arange(6, dtype=float) + 1
        model = build_model(n_estimators=1, learning_rate=0).set_params(base_score=-4).fit(X, y)
        np.testing.assert_array_equal(model.predict(X), np.full(6, -4))
        scorer = pickle.loads(pickle.dumps(make_rmse_scorer("clip_zero")))
        self.assertAlmostEqual(scorer(model, X, y), -np.sqrt(np.mean(y ** 2)))
        self.assertAlmostEqual(make_rmse_scorer()(model, X, y), -np.sqrt(np.mean((y + 4) ** 2)))

    def test_cv_uses_policy_on_each_fold_and_refits_only_training_rows(self):
        hours = pd.date_range("2026-01-01", periods=12, freq="h")
        manifest = pd.DataFrame({"datetime": hours, "split": "train"})
        metadata = pd.DataFrame({"datetime": hours, "station": "A"})
        X = pd.DataFrame({"value": np.arange(12, dtype=float)})
        y = np.arange(12, dtype=float) + 1
        options = {
            "param_distributions": {"n_estimators": [1], "learning_rate": [0]},
            "n_iter": 1, "n_splits": 2,
        }
        fit_rows = []
        with (
            patch.object(FitRecordingScaler, "fit_rows", fit_rows, create=True),
            patch(
                "air_quality.models.xgboost.optimization.build_model",
                side_effect=lambda **params: build_model(**params).set_params(base_score=-4),
            ),
        ):
            clipped = optimize_hyperparameters(
                X, y, metadata, manifest, preprocessor=FitRecordingScaler(),
                prediction_policy="clip_zero", **options,
            )
            raw = optimize_hyperparameters(X, y, metadata, manifest, **options)
        self.assertEqual(
            fit_rows, [tuple(train) for train, _ in clipped.search.cv] + [tuple(X.index)]
        )
        for result, shift in ((clipped, 0), (raw, 4)):
            fold_scores = []
            for index, (_, val) in enumerate(result.search.cv):
                expected = np.sqrt(np.mean((y[val] + shift) ** 2))
                self.assertAlmostEqual(result.search.cv_results_[f"split{index}_test_score"][0], -expected)
                fold_scores.append(expected)
            self.assertAlmostEqual(result.best_cv_rmse, np.mean(fold_scores))
            np.testing.assert_array_equal(result.search.best_estimator_.predict(X), np.full(len(X), -4))
        self.assertLess(clipped.best_cv_rmse, raw.best_cv_rmse)

    def test_permutation_uses_same_policy_for_baseline_and_shuffles(self):
        X = pd.DataFrame({"signal": np.arange(16), "unused": 0})
        model = build_model(n_estimators=15, subsample=1, colsample_bytree=1).fit(
            X, 3 * X["signal"] - 24
        )
        predicted = model.predict(X)
        self.assertLess(predicted.min(), 0)
        self.assertGreater(predicted.max(), 0)
        y = np.linspace(12.0, 0.0, len(X))
        clipped = compute_permutation_importance(
            model, X, y, prediction_policy="clip_zero", n_repeats=3,
        )
        raw = compute_permutation_importance(model, X, y, n_repeats=3)
        for result, policy, scoring, expected_baseline in (
            (clipped, "clip_zero", make_scorer(clipped_rmse_reference, greater_is_better=False),
             clipped_rmse_reference(y, predicted)),
            (raw, "raw", "neg_root_mean_squared_error", root_mean_squared_error(y, predicted)),
        ):
            expected = permutation_importance(
                model, X, y, scoring=scoring, n_repeats=3, random_state=42,
            )
            ordered = result.importance.set_index("feature").loc[X.columns]
            np.testing.assert_allclose(ordered["importance_mean"], expected.importances_mean)
            np.testing.assert_allclose(ordered["importance_std"], expected.importances_std)
            self.assertEqual(result.prediction_policy, policy)
            self.assertAlmostEqual(result.baseline_rmse, expected_baseline)
            self.assertLess(ordered.loc["signal", "importance_mean"], 0)
        self.assertLess(clipped.baseline_rmse, raw.baseline_rmse)
        np.testing.assert_array_equal(model.predict(X), predicted)


if __name__ == "__main__":
    unittest.main()
