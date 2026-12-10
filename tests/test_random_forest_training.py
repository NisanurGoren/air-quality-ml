import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from air_quality.models.random_forest.training import train_and_validate


class RandomForestTrainingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X_train = rng.uniform(0.0, 5.0, size=(72, 3))
        self.X_val = rng.uniform(0.0, 5.0, size=(24, 3))
        self.y_train = (
            1.5 * self.X_train[:, 0]
            + 0.8 * self.X_train[:, 1]
            + 0.2 * self.X_train[:, 2] ** 2
        )
        self.y_val = (
            1.5 * self.X_val[:, 0]
            + 0.8 * self.X_val[:, 1]
            + 0.2 * self.X_val[:, 2] ** 2
        )
        self.model_params = {
            "n_estimators": 18,
            "min_samples_leaf": 1,
            "random_state": 42,
        }

    def test_trains_fitted_estimator_and_returns_valid_predictions(self):
        model, predictions, metrics = train_and_validate(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            model_params=self.model_params,
        )

        self.assertIsInstance(model, RandomForestRegressor)
        check_is_fitted(model)
        self.assertEqual(model.n_estimators, 18)
        self.assertEqual(predictions.shape, (self.X_val.shape[0],))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue(np.all(predictions >= 0.0))
        self.assertEqual(set(metrics), {
            "rmse",
            "mae",
            "mse",
            "r2",
            "training_seconds",
            "prediction_seconds",
        })
        self.assertTrue(all(type(value) is float for value in metrics.values()))
        self.assertGreaterEqual(metrics["training_seconds"], 0.0)
        self.assertGreaterEqual(metrics["prediction_seconds"], 0.0)

    def test_metrics_match_independent_sklearn_calculations(self):
        _, predictions, metrics = train_and_validate(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            model_params=self.model_params,
        )

        expected_mse = mean_squared_error(self.y_val, predictions)
        self.assertEqual(metrics["mse"], float(expected_mse))
        self.assertEqual(metrics["rmse"], float(np.sqrt(expected_mse)))
        self.assertEqual(
            metrics["mae"],
            float(mean_absolute_error(self.y_val, predictions)),
        )
        self.assertEqual(metrics["r2"], float(r2_score(self.y_val, predictions)))

    def test_validation_targets_do_not_change_fitted_predictions(self):
        first_model, first_predictions, _ = train_and_validate(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            model_params=self.model_params,
        )
        second_model, _, _ = train_and_validate(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val + 100.0,
            model_params=self.model_params,
        )

        np.testing.assert_array_equal(
            first_predictions,
            second_model.predict(self.X_val),
        )
        np.testing.assert_array_equal(
            first_model.predict(self.X_val),
            second_model.predict(self.X_val),
        )

    def test_validation_features_do_not_change_learned_model(self):
        first_model, _, _ = train_and_validate(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            model_params=self.model_params,
        )
        second_model, _, _ = train_and_validate(
            self.X_train,
            self.y_train,
            self.X_val + 1000.0,
            self.y_val,
            model_params=self.model_params,
        )

        np.testing.assert_array_equal(
            first_model.predict(self.X_val),
            second_model.predict(self.X_val),
        )

    def test_preprocessor_returns_fitted_pipeline_and_predicts(self):
        preprocessor = SimpleImputer(strategy="median")
        model, predictions, _ = train_and_validate(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            model_params=self.model_params,
            preprocessor=preprocessor,
        )

        self.assertIsInstance(model, Pipeline)
        self.assertIsInstance(model.named_steps["model"], RandomForestRegressor)
        check_is_fitted(model.named_steps["preprocessor"])
        check_is_fitted(model.named_steps["model"])
        self.assertEqual(predictions.shape, (self.X_val.shape[0],))
        self.assertTrue(np.isfinite(predictions).all())

    def test_preprocessor_fits_on_training_data_without_using_original_state(self):
        preprocessor = SimpleImputer(strategy="mean")
        preprocessor.fit(np.array([[100.0], [200.0]]))
        original_statistics = preprocessor.statistics_.copy()
        X_train = np.array([[0.0], [2.0], [4.0], [6.0]])
        y_train = np.array([0.0, 2.0, 1.0, 3.0])
        X_val = np.array([[1000.0], [2000.0]])

        model, _, _ = train_and_validate(
            X_train,
            y_train,
            X_val,
            np.array([1.0, 2.0]),
            model_params=self.model_params,
            preprocessor=preprocessor,
        )

        fitted_preprocessor = model.named_steps["preprocessor"]
        np.testing.assert_array_equal(fitted_preprocessor.statistics_, [3.0])
        np.testing.assert_array_equal(preprocessor.statistics_, original_statistics)
        self.assertIsNot(fitted_preprocessor, preprocessor)

    def test_without_preprocessor_returns_random_forest_not_pipeline(self):
        model, _, _ = train_and_validate(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            model_params=self.model_params,
        )

        self.assertIs(type(model), RandomForestRegressor)
        self.assertNotIsInstance(model, Pipeline)

    def test_negative_predictions_are_clipped_before_metrics(self):
        raw_predictions = np.linspace(-1.0, 1.0, self.y_val.size)
        expected_predictions = np.clip(raw_predictions, 0.0, None)

        with patch.object(
            RandomForestRegressor,
            "predict",
            return_value=raw_predictions,
        ):
            _, predictions, metrics = train_and_validate(
                self.X_train,
                self.y_train,
                self.X_val,
                self.y_val,
                model_params=self.model_params,
            )

        np.testing.assert_array_equal(predictions, expected_predictions)
        self.assertEqual(
            metrics["mse"],
            float(mean_squared_error(self.y_val, expected_predictions)),
        )

    def test_rejects_invalid_training_targets(self):
        invalid_targets = (
            np.append(self.y_train[:-1], -1.0),
            np.append(self.y_train[:-1], np.nan),
            self.y_train.reshape(-1, 1),
        )
        for target in invalid_targets:
            with self.subTest(target=target.shape):
                with self.assertRaises(ValueError):
                    train_and_validate(
                        self.X_train,
                        target,
                        self.X_val,
                        self.y_val,
                        model_params=self.model_params,
                    )

    def test_rejects_invalid_validation_targets(self):
        invalid_targets = (
            np.append(self.y_val[:-1], -1.0),
            np.append(self.y_val[:-1], np.inf),
            self.y_val.reshape(-1, 1),
            self.y_val[:1],
        )
        for target in invalid_targets:
            with self.subTest(target=target.shape):
                with self.assertRaises(ValueError):
                    train_and_validate(
                        self.X_train,
                        self.y_train,
                        self.X_val,
                        target,
                        model_params=self.model_params,
                    )

    def test_rejects_training_and_validation_length_mismatches(self):
        with self.assertRaises(ValueError):
            train_and_validate(
                self.X_train[:-1],
                self.y_train,
                self.X_val,
                self.y_val,
                model_params=self.model_params,
            )

        with self.assertRaises(ValueError):
            train_and_validate(
                self.X_train,
                self.y_train,
                self.X_val[:-1],
                self.y_val,
                model_params=self.model_params,
            )

    def test_training_and_validation_inputs_are_not_modified(self):
        X_train = self.X_train.copy()
        y_train = self.y_train.copy()
        X_val = self.X_val.copy()
        y_val = self.y_val.copy()

        train_and_validate(
            X_train,
            y_train,
            X_val,
            y_val,
            model_params=self.model_params,
        )

        np.testing.assert_array_equal(X_train, self.X_train)
        np.testing.assert_array_equal(y_train, self.y_train)
        np.testing.assert_array_equal(X_val, self.X_val)
        np.testing.assert_array_equal(y_val, self.y_val)


if __name__ == "__main__":
    unittest.main()
