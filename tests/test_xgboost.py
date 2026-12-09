import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.exceptions import NotFittedError
from xgboost import XGBRegressor

from air_quality.models.xgboost.model import build_model, load_model, save_model


class XGBoostTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        features = rng.uniform(0, 100, size=(64, 3))
        self.X_train = features[:56]
        self.y_train = 2 * self.X_train[:, 0] + 0.5 * self.X_train[:, 1]
        self.X_predict = features[56:]

    def fit_model(self):
        return build_model(n_estimators=12).fit(self.X_train, self.y_train)

    def model_path(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name) / "nested" / "model.joblib"

    def test_build_model_returns_xgbregressor(self):
        self.assertIsInstance(build_model(), XGBRegressor)

    def test_default_parameters(self):
        expected = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "device": "cpu",
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 4,
            "min_child_weight": 1.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": 1,
        }
        actual = build_model().get_params()
        for name, value in expected.items():
            with self.subTest(parameter=name):
                self.assertEqual(actual[name], value)

    def test_custom_hyperparameters(self):
        overrides = {
            "n_estimators": 16,
            "learning_rate": 0.2,
            "max_depth": 2,
            "min_child_weight": 2.5,
            "subsample": 0.9,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.2,
            "reg_lambda": 2.0,
            "random_state": 7,
            "n_jobs": 2,
        }
        actual = build_model(**overrides).get_params()
        for name, value in overrides.items():
            with self.subTest(parameter=name):
                self.assertEqual(actual[name], value)

    def test_training_and_prediction(self):
        model = self.fit_model()
        self.assertEqual(model.get_booster().num_boosted_rounds(), 12)
        predictions = model.predict(self.X_predict)
        self.assertEqual(predictions.shape, (len(self.X_predict),))
        self.assertTrue(np.isfinite(predictions).all())

    def test_reproducible_predictions_with_fixed_random_state(self):
        first = self.fit_model()
        second = self.fit_model()
        np.testing.assert_array_equal(
            first.predict(self.X_predict),
            second.predict(self.X_predict),
        )

    def test_save_and_load_preserve_predictions(self):
        path = self.model_path()
        model = self.fit_model()
        expected = model.predict(self.X_predict)
        self.assertFalse(path.parent.exists())

        save_model(model, path)
        self.assertTrue(path.parent.is_dir())
        self.assertTrue(path.is_file())
        restored = load_model(path)

        self.assertIsInstance(restored, XGBRegressor)
        np.testing.assert_array_equal(expected, restored.predict(self.X_predict))

    def test_untrained_model_is_not_saved(self):
        path = self.model_path()
        with self.assertRaises(NotFittedError):
            save_model(build_model(), path)
        self.assertFalse(path.parent.exists())

    def test_wrong_type_is_not_saved(self):
        path = self.model_path()
        with self.assertRaises(TypeError):
            save_model({"model": "wrong type"}, path)
        self.assertFalse(path.parent.exists())

    def test_wrong_type_is_not_loaded(self):
        path = self.model_path()
        path.parent.mkdir()
        joblib.dump({"model": "wrong type"}, path)
        with self.assertRaises(TypeError):
            load_model(path)

    def test_untrained_model_is_not_loaded(self):
        path = self.model_path()
        path.parent.mkdir()
        joblib.dump(build_model(), path)
        with self.assertRaises(NotFittedError):
            load_model(path)

    def test_missing_model_file_raises_file_not_found(self):
        path = self.model_path()
        path.parent.mkdir()
        with self.assertRaises(FileNotFoundError):
            load_model(path)


if __name__ == "__main__":
    unittest.main()
