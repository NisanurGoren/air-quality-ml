import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from air_quality.models.gradient_boosting.common_preprocessing import CommonFoldPreprocessor
from air_quality.models.gradient_boosting.data_integration import FoldPreprocessor
from air_quality.models.gradient_boosting.model import build_model
from air_quality.models.gradient_boosting.run_real_data import clipped_rmse
from air_quality.models.gradient_boosting.tuning import hourly_time_splits


class CommonPreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            "station": ["A", "A", "A", "B", "B", "B"],
            "wd": ["N", None, "E", "S", "W", "N"],
            "TEMP": [10., np.nan, 30., 40., 50., 60.],
            "DEWP": [0., 5., 10., 15., 20., 25.],
            "WSPM": [1., 2., 3., 4., 5., 6.],
            "PM10": [2., np.nan, 6., 8., 10., 12.],
            "PM10_missing": [0, 1, 0, 0, 0, 0],
            "TEMP_DEWP_DIFF": [0.] * 6,
            "RH": [0.] * 6, "wind_u": [0.] * 6, "wind_v": [0.] * 6,
            "wd_missing": [0, 1, 0, 0, 0, 0],
            "PM2.5_lag_1": [np.nan, 2., 3., 4., 5., 6.],
        })

    def processor(self, **kwargs):
        return CommonFoldPreprocessor(list(self.X.columns), **kwargs)

    def test_constructor_is_cloneable_and_preserves_parameters(self):
        columns = list(self.X.columns)
        original = CommonFoldPreprocessor(columns, scale=False)
        self.assertIs(original.feature_list, columns)
        self.assertEqual(clone(original).get_params(), original.get_params())

    def test_derived_features_use_raw_measurements_then_training_medians(self):
        output = self.processor().fit_transform(self.X)
        # A's observed TEMP-DEWP differences: 10 and 20 -> median 15.
        # The previous approach would impute TEMP=20, then calculate 20-5=15;
        # RH below distinguishes the two nonlinear computations.
        self.assertEqual(output.loc[1, "TEMP_DEWP_DIFF"], 15.)
        known = self.X.iloc[[0, 2]]
        rh = 100 * np.exp(17.67 * known.DEWP / (known.DEWP + 243.5)) / np.exp(17.67 * known.TEMP / (known.TEMP + 243.5))
        self.assertAlmostEqual(output.loc[1, "RH"], float(rh.median()))

    def test_validation_never_changes_fitted_state_or_source(self):
        before = self.X.copy(deep=True)
        transformer = self.processor().fit(self.X)
        medians = transformer.pooled_medians_.copy()
        validation = self.X.iloc[:1].copy()
        validation["station"] = "new"
        validation["wd"] = "new_direction"
        validation["PM10"] = np.nan
        validation["TEMP"] = 9999.
        output = transformer.transform(validation)
        self.assertEqual(output.loc[0, "PM10"], self.X.PM10.median())
        pd.testing.assert_series_equal(medians, transformer.pooled_medians_)
        pd.testing.assert_frame_equal(before, self.X)
        self.assertTrue(np.isfinite(output.to_numpy()).all())

    def test_common_all_missing_fallback_is_zero(self):
        self.X["PM2.5_lag_1"] = np.nan
        output = self.processor().fit_transform(self.X)
        self.assertTrue(output["PM2.5_lag_1"].eq(0).all())

    def test_pipeline_search_and_serialization(self):
        X = pd.concat([self.X.fillna({"TEMP": 20., "PM10": 4.})] * 6, ignore_index=True)
        y = np.arange(len(X), dtype=float)
        times = pd.date_range("2020-01-01", periods=18, freq="h").repeat(2)
        estimator = Pipeline([("preprocessing", self.processor()),
                              ("model", build_model(n_estimators=3))])
        search = RandomizedSearchCV(
            estimator, {"model__max_depth": [1, 2]}, n_iter=2,
            cv=hourly_time_splits(times, n_splits=2),
            scoring=make_scorer(clipped_rmse, greater_is_better=False),
            error_score="raise", random_state=42,
        ).fit(X, y)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.joblib"
            joblib.dump(search.best_estimator_, path)
            np.testing.assert_allclose(search.predict(X), joblib.load(path).predict(X))

    def test_previous_preprocessor_remains_available_for_old_models(self):
        previous = FoldPreprocessor(list(self.X.columns), ["TEMP", "DEWP", "WSPM", "PM10"])
        self.assertEqual(previous.__class__.__name__, "FoldPreprocessor")
        self.assertEqual(previous.__class__.__module__, "air_quality.models.gradient_boosting.data_integration")


if __name__ == "__main__":
    unittest.main()
