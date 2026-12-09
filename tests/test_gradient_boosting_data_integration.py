import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from air_quality.models.gradient_boosting.data_integration import FoldPreprocessor, load_split
from air_quality.models.gradient_boosting.model import build_model
from air_quality.models.gradient_boosting.run_real_data import clipped_rmse


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.numeric = ["TEMP", "DEWP", "WSPM", "PM10"]
        self.columns = ["station", "wd", *self.numeric, "PM10_missing", "wd_missing",
                        "TEMP_DEWP_DIFF", "RH", "wind_u", "wind_v", "PM2.5_lag_1"]
        self.X = pd.DataFrame({
            "station": ["A", "A", "B", "B"], "wd": ["N", None, "E", "S"],
            "TEMP": [10., 20., 30., 40.], "DEWP": [0., 1., 2., 3.],
            "WSPM": [1., 2., 3., 4.], "PM10": [2., np.nan, 6., 8.],
            "PM10_missing": [0, 1, 0, 0], "wd_missing": [0, 1, 0, 0],
            "TEMP_DEWP_DIFF": [0.] * 4, "RH": [0.] * 4,
            "wind_u": [0.] * 4, "wind_v": [0.] * 4,
            "PM2.5_lag_1": [np.nan, 3., 5., 7.],
        })[self.columns]

    def processor(self):
        return FoldPreprocessor(self.columns, self.numeric)

    def test_transform_does_not_learn_from_validation_or_mutate_inputs(self):
        original = self.X.copy(deep=True)
        processor = self.processor().fit(self.X)
        medians = processor.pooled_medians_.copy()
        validation = self.X.iloc[:1].copy()
        validation["station"] = "NEW"
        validation["PM10"] = np.nan
        validation["TEMP"] = 10000.
        transformed = processor.transform(validation)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(transformed[0, processor.numeric_columns_.index("PM10")], 6.)
        self.assertEqual(transformed[0, processor.numeric_columns_.index("PM10_missing")], 1.)
        pd.testing.assert_series_equal(medians, processor.pooled_medians_)
        pd.testing.assert_frame_equal(original, self.X)

    def test_physical_features_are_recomputed_after_imputation(self):
        processor = self.processor().fit(self.X)
        output = processor.transform(self.X)
        diff = output[:, processor.numeric_columns_.index("TEMP_DEWP_DIFF")]
        np.testing.assert_allclose(diff, [10., 19., 28., 37.])
        self.assertTrue((output[:, processor.numeric_columns_.index("RH")] > 0).all())

    def test_pipeline_clone_and_saved_predictions(self):
        pipeline = Pipeline([("preprocessing", self.processor()),
                             ("model", build_model(n_estimators=5))])
        fitted = clone(pipeline).fit(self.X, [1., 2., 3., 4.])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(fitted, path)
            np.testing.assert_allclose(fitted.predict(self.X), joblib.load(path).predict(self.X))

    def test_all_missing_training_features_and_wrong_order_are_rejected(self):
        bad = self.X.copy()
        bad["PM10"] = np.nan
        with self.assertRaises(ValueError):
            self.processor().fit(bad)
        with self.assertRaises(ValueError):
            self.processor().fit(self.X[self.columns[::-1]])

    def test_test_split_cannot_be_opened(self):
        with self.assertRaises(ValueError):
            load_split("does-not-exist", "S1", "test")

    def test_scoring_uses_shared_negative_prediction_policy(self):
        self.assertEqual(clipped_rmse([0., 2.], [-5., 2.]), 0.)


if __name__ == "__main__":
    unittest.main()
