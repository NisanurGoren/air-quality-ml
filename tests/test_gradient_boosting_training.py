import unittest

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from air_quality.models.gradient_boosting.training import (
    train_and_validate,
)


class GradientBoostingTrainingTests(unittest.TestCase):
    def test_validation_uses_separate_data_and_correct_metrics(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(0, 100, size=(200, 3))
        y = 2 * X[:, 0] + 0.5 * X[:, 1]

        X_train, X_val = X[:150], X[150:]
        y_train, y_val = y[:150], y[150:]

        model, predictions, metrics = train_and_validate(
            X_train,
            y_train,
            X_val,
            y_val,
            model_params={"n_estimators": 50},
        )

        self.assertEqual(model.n_estimators, 50)
        self.assertEqual(predictions.shape, (50,))
        np.testing.assert_allclose(
            predictions,
            model.predict(X_val),
        )

        self.assertAlmostEqual(
            metrics["mse"],
            mean_squared_error(y_val, predictions),
        )
        self.assertAlmostEqual(
            metrics["rmse"],
            np.sqrt(mean_squared_error(y_val, predictions)),
        )
        self.assertAlmostEqual(
            metrics["mae"],
            mean_absolute_error(y_val, predictions),
        )
        self.assertAlmostEqual(
            metrics["r2"],
            r2_score(y_val, predictions),
        )
        self.assertGreaterEqual(metrics["training_seconds"], 0)
        self.assertGreaterEqual(metrics["prediction_seconds"], 0)

        # Doğrulama hedefleri modelin eğitimini etkilememeli.
        second_model, _, _ = train_and_validate(
            X_train,
            y_train,
            X_val,
            y_val + 1000,
            model_params={"n_estimators": 50},
        )
        np.testing.assert_allclose(
            predictions,
            second_model.predict(X_val),
        )


if __name__ == "__main__":
    unittest.main()