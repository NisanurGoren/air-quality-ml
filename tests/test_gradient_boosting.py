import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.exceptions import NotFittedError

from air_quality.models.gradient_boosting.model import (
    build_model,
    load_model,
    save_model,
)


class GradientBoostingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.uniform(0, 100, size=(100, 3))
        self.y = 2 * self.X[:, 0] + 0.5 * self.X[:, 1]

    def test_training_and_prediction(self):
        model = build_model()
        model.fit(self.X, self.y)

        predictions = model.predict(self.X[:5])

        self.assertEqual(predictions.shape, (5,))
        self.assertTrue(np.isfinite(predictions).all())

    def test_save_load_preserves_predictions(self):
        model = build_model()
        model.fit(self.X, self.y)
        expected = model.predict(self.X[:5])

        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "model.joblib"
            save_model(model, path)
            restored = load_model(path)

            np.testing.assert_allclose(
                expected,
                restored.predict(self.X[:5]),
            )

    def test_untrained_model_is_not_saved(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"

            with self.assertRaises(NotFittedError):
                save_model(build_model(), path)

            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
