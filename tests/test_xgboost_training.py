import unittest

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from xgboost import XGBRegressor

from air_quality.models.xgboost.training import train_and_validate


class XGBoostTrainingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        features = rng.uniform(0, 100, size=(64, 3))
        targets = 2 * features[:, 0] + 0.5 * features[:, 1]
        self.X_train, self.X_val = features[:48], features[48:]
        self.y_train, self.y_val = targets[:48], targets[48:]
        self.model_params = {"n_estimators": 12, "max_depth": 2}

    def test_trains_model_with_requested_parameters_and_predicts(self):
        model, predictions, _ = train_and_validate(
            self.X_train, self.y_train, self.X_val, self.y_val,
            model_params=self.model_params,
        )

        self.assertIsInstance(model, XGBRegressor)
        self.assertEqual(model.get_booster().num_boosted_rounds(), 12)
        self.assertEqual(model.get_params()["max_depth"], 2)
        self.assertEqual(predictions.shape, (len(self.y_val),))
        self.assertTrue(np.isfinite(predictions).all())
        np.testing.assert_array_equal(predictions, model.predict(self.X_val))

    def test_metrics_match_sklearn_and_times_are_nonnegative(self):
        _, predictions, metrics = train_and_validate(
            self.X_train, self.y_train, self.X_val, self.y_val,
        )

        expected = {
            "rmse": root_mean_squared_error(self.y_val, predictions),
            "mae": mean_absolute_error(self.y_val, predictions),
            "mse": mean_squared_error(self.y_val, predictions),
            "r2": r2_score(self.y_val, predictions),
        }
        for name, value in expected.items():
            with self.subTest(metric=name):
                self.assertAlmostEqual(metrics[name], value)
        self.assertGreaterEqual(metrics["training_seconds"], 0)
        self.assertGreaterEqual(metrics["prediction_seconds"], 0)

    def test_validation_targets_only_affect_metrics(self):
        _, predictions, metrics = train_and_validate(
            self.X_train, self.y_train, self.X_val, self.y_val,
            model_params=self.model_params,
        )
        _, other_predictions, other_metrics = train_and_validate(
            self.X_train, self.y_train, self.X_val, self.y_val + 1000,
            model_params=self.model_params,
        )

        np.testing.assert_array_equal(predictions, other_predictions)
        self.assertNotEqual(metrics["rmse"], other_metrics["rmse"])

    def test_training_and_validation_inputs_are_preserved(self):
        inputs = {
            "X_train": self.X_train,
            "y_train": self.y_train,
            "X_val": self.X_val,
            "y_val": self.y_val,
        }
        originals = {name: data.copy() for name, data in inputs.items()}
        train_and_validate(**inputs, model_params=self.model_params)

        for name, data in inputs.items():
            with self.subTest(input=name):
                np.testing.assert_array_equal(data, originals[name])


if __name__ == "__main__":
    unittest.main()
