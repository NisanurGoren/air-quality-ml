import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression

from air_quality.models.random_forest.model import (
    build_model,
    load_model,
    save_model,
)


class RandomForestTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        features = rng.uniform(-1.0, 1.0, size=(192, 4))
        target = (
            4.0 * features[:, 0]
            - 2.0 * features[:, 1]
            + np.sin(2.0 * features[:, 2])
            + 0.25 * features[:, 3]
            + rng.normal(0.0, 0.1, size=features.shape[0])
        )
        order = rng.permutation(features.shape[0])
        self.X_train = features[order[:144]]
        self.y_train = target[order[:144]]
        self.X_test = features[order[144:]]
        self.y_test = target[order[144:]]

    def test_build_model_returns_random_forest_with_default_parameters(self):
        model = build_model()
        defaults = RandomForestRegressor().get_params()

        self.assertIsInstance(model, RandomForestRegressor)
        self.assertFalse(hasattr(model, "estimators_"))
        self.assertEqual(model.n_estimators, 120)
        self.assertEqual(model.max_depth, 18)
        self.assertEqual(model.min_samples_leaf, 5)
        self.assertEqual(model.min_samples_split, 2)
        self.assertEqual(model.max_features, 0.7)
        self.assertTrue(model.bootstrap)
        self.assertIsNone(model.max_samples)
        self.assertEqual(model.random_state, 42)
        self.assertEqual(model.n_jobs, 1)
        self.assertEqual(model.criterion, defaults["criterion"])

    def test_build_model_accepts_custom_parameters(self):
        model = build_model(
            n_estimators=17,
            max_depth=7,
            min_samples_leaf=2,
            min_samples_split=4,
            max_features="sqrt",
            bootstrap=False,
            max_samples=None,
            random_state=9,
            n_jobs=2,
        )

        self.assertEqual(
            model.get_params(),
            {
                **RandomForestRegressor().get_params(),
                "n_estimators": 17,
                "max_depth": 7,
                "min_samples_leaf": 2,
                "min_samples_split": 4,
                "max_features": "sqrt",
                "bootstrap": False,
                "max_samples": None,
                "random_state": 9,
                "n_jobs": 2,
            },
        )

    def test_model_is_compatible_with_sklearn_clone(self):
        model = build_model(max_samples=0.8)
        cloned_model = clone(model)

        self.assertIsInstance(cloned_model, RandomForestRegressor)
        self.assertEqual(cloned_model.get_params(), model.get_params())
        self.assertFalse(hasattr(cloned_model, "estimators_"))

    def test_fit_produces_finite_predictions_with_expected_shape(self):
        model = build_model(n_estimators=24, min_samples_leaf=2)
        model.fit(self.X_train, self.y_train)

        predictions = model.predict(self.X_test)

        self.assertEqual(predictions.shape, self.y_test.shape)
        self.assertTrue(np.isfinite(predictions).all())

    def test_model_improves_on_constant_mean_baseline(self):
        model = build_model(n_estimators=40, min_samples_leaf=2)
        model.fit(self.X_train, self.y_train)

        predictions = model.predict(self.X_test)
        model_mse = np.mean((self.y_test - predictions) ** 2)
        baseline_mse = np.mean((self.y_test - np.mean(self.y_train)) ** 2)

        self.assertLess(model_mse, baseline_mse)

    def test_same_random_state_produces_reproducible_predictions(self):
        first_model = build_model(
            n_estimators=24,
            min_samples_leaf=2,
            random_state=17,
        )
        second_model = build_model(
            n_estimators=24,
            min_samples_leaf=2,
            random_state=17,
        )
        first_model.fit(self.X_train, self.y_train)
        second_model.fit(self.X_train, self.y_train)

        np.testing.assert_array_equal(
            first_model.predict(self.X_test),
            second_model.predict(self.X_test),
        )

    def test_save_load_preserves_predictions(self):
        model = build_model(n_estimators=24, min_samples_leaf=2)
        model.fit(self.X_train, self.y_train)
        expected = model.predict(self.X_test)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "model.joblib"
            save_model(model, path)
            restored_model = load_model(path)

            self.assertIsInstance(restored_model, RandomForestRegressor)
            np.testing.assert_array_equal(
                expected,
                restored_model.predict(self.X_test),
            )

    def test_unfitted_model_is_not_saved(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"

            with self.assertRaises(NotFittedError):
                save_model(build_model(), path)

            self.assertFalse(path.exists())

    def test_wrong_estimator_type_is_not_saved(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"

            with self.assertRaises(TypeError):
                save_model(LinearRegression(), path)

            self.assertFalse(path.exists())

    def test_load_rejects_joblib_file_with_wrong_object_type(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrong-type.joblib"
            joblib.dump({"model": "not a regressor"}, path)

            with self.assertRaises(TypeError):
                load_model(path)

    def test_load_rejects_unfitted_random_forest(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "unfitted.joblib"
            joblib.dump(build_model(), path)

            with self.assertRaises(NotFittedError):
                load_model(path)

    def test_load_missing_file_raises_file_not_found_error(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.joblib"

            with self.assertRaises(FileNotFoundError):
                load_model(path)


if __name__ == "__main__":
    unittest.main()
