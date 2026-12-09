"""Synthetic, in-memory tests for the Phase 2B-2A imputation component."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from air_quality.features.impute_predictors import StationMedianImputer, model_inputs, target_eligibility


PREDICTORS = ("PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM")
MASKS = [f"{column}_missing" for column in PREDICTORS]
START = pd.Timestamp("2020-01-01 00:00")


def synthetic_observations():
    """A and B have different medians, C has a per-column gap, and D is unseen in train."""
    rows = [
        (101, "A", 0, 10, "N", 100),
        (102, "A", 1, 30, "NE", np.nan),
        (103, "B", 0, 90, "SSW", 40),
        (104, "B", 1, 100, "S", 52),
        (105, "B", 2, 110, "SE", 51),
        (106, "C", 1, np.nan, "N", 32),
        (107, "A", 3, np.nan, None, 999),
        (108, "C", 3, np.nan, "NA", np.nan),
        (109, "D", 4, np.nan, "ESE", 40),
        (110, "A", 4, 10_000, "W", 61),
        (111, "B", 5, 20_000, None, 75),
        (112, "B", 6, np.nan, "W", 56),
    ]
    records = []
    for no, station, hour, pm10, wind, pm25 in rows:
        record = dict(zip(PREDICTORS, [pm10, 4.1, 12.0, 400.0, 20.0, -0.5, 1012.1, -1.2, 0.0, 1.2]))
        record.update({"station": station, "datetime": START + pd.Timedelta(hours=hour), "No": no,
                       "PM2.5": pm25, "target_observed": int(pd.notna(pm25)), "wd": wind,
                       "year": 2020, "month": 1, "day": 1, "hour": hour})
        if station == "C":
            record["WSPM"] = 7.0 if hour == 1 else np.nan
        record.update({f"{column}_missing": int(pd.isna(record[column])) for column in PREDICTORS})
        records.append(record)
    observations = pd.DataFrame(records)
    manifest = pd.DataFrame({"datetime": pd.date_range(START, periods=7, freq="h"),
                             "split": ["train"] * 3 + ["validation"] * 2 + ["test"] * 2})
    return observations, manifest


class StationMedianImputerTest(unittest.TestCase):
    def setUp(self):
        self.observations, self.manifest = synthetic_observations()

    def fit(self, observations=None, manifest=None):
        return StationMedianImputer().fit(
            self.observations if observations is None else observations,
            manifest=self.manifest if manifest is None else manifest,
        )

    def test_validation_and_test_values_do_not_affect_fitted_statistics(self):
        baseline = self.fit()
        changed = self.observations.copy()
        changed.loc[changed["No"].eq(110), "PM10"] = -10_000
        changed.loc[changed["No"].eq(111), "PM10"] = -20_000
        fitted = self.fit(changed)
        assert_series_equal(fitted.pooled_medians_, baseline.pooled_medians_)
        assert_frame_equal(fitted.station_medians_, baseline.station_medians_)
        # A's 30 comes from an unlabeled training row and contributes to its predictor median.
        self.assertEqual(fitted.station_medians_.loc["A", "PM10"], 20)
        self.assertEqual(fitted.station_medians_.loc["B", "PM10"], 100)
        self.assertEqual(fitted.pooled_medians_["PM10"], 90)

        for partition in ("validation", "test"):
            times = self.manifest.loc[self.manifest["split"].eq(partition), "datetime"]
            selected = self.observations.loc[self.observations["datetime"].isin(times)]
            assert_frame_equal(fitted.transform(selected), baseline.transform(selected))
        assert_series_equal(fitted.pooled_medians_, baseline.pooled_medians_)

    def test_station_and_training_pooled_fallbacks_are_per_predictor(self):
        transformed = self.fit().transform(self.observations).set_index("No")
        self.assertEqual(transformed.loc[107, "PM10"], 20)
        self.assertEqual(transformed.loc[112, "PM10"], 100)
        self.assertEqual(transformed.loc[108, "PM10"], 90)  # C lacks a PM10 donor.
        self.assertEqual(transformed.loc[109, "PM10"], 90)  # D is absent from train.
        self.assertEqual(transformed.loc[108, "WSPM"], 7.0)  # C has a WSPM donor.

    def test_preserves_observed_measurements_and_original_indicators(self):
        before = self.observations.copy(deep=True)
        transformed = self.fit().transform(self.observations)
        assert_frame_equal(self.observations, before)
        assert_frame_equal(transformed[MASKS], before[MASKS])
        for column in PREDICTORS:
            observed = before[f"{column}_missing"].eq(0)
            assert_series_equal(transformed.loc[observed, column], before.loc[observed, column])
            self.assertFalse(transformed[column].isna().any())

    def test_preserves_exact_raw_text_and_fills_its_missing_tokens(self):
        raw = self.observations.copy()
        raw["PM10"] = raw["PM10"].astype("string").fillna("NA")
        raw.loc[raw["No"].eq(110), "PM10"] = "10000.000000000000000001"
        raw["PM2.5"] = raw["PM2.5"].astype("string").fillna("NA")
        raw["PM10_missing"] = raw["PM10_missing"].astype("string")
        raw["target_observed"] = raw["target_observed"].astype("string")
        transformed = self.fit(raw).transform(raw)
        self.assertEqual(transformed.loc[raw["No"].eq(110), "PM10"].iat[0], "10000.000000000000000001")
        self.assertEqual(transformed.loc[raw["No"].eq(107), "PM10"].iat[0], 20)
        assert_series_equal(transformed["PM10_missing"], raw["PM10_missing"])
        assert_series_equal(transformed["PM2.5"], raw["PM2.5"])
        assert_series_equal(transformed["target_observed"], raw["target_observed"])

    def test_preserves_large_observed_integers_with_a_fractional_fill(self):
        raw = self.observations.copy()
        raw["PM10"] = raw["PM10"].astype("Int64")
        raw.loc[raw["No"].eq(102), "PM10"] = 11
        raw.loc[raw["No"].eq(110), "PM10"] = 2**53 + 1
        output = self.fit(raw).transform(raw).set_index("No")
        self.assertEqual(output.loc[107, "PM10"], 10.5)
        self.assertEqual(output.loc[110, "PM10"], 2**53 + 1)

    def test_wind_uses_reserved_category_and_keeps_observed_labels(self):
        raw = self.observations.copy()
        raw["wd"] = raw["wd"].astype("category")
        result = self.fit(raw).transform(raw).set_index("No")
        self.assertEqual(result.loc[[107, 108, 111], "wd"].tolist(), ["__MISSING__"] * 3)
        self.assertEqual(result.loc[109, "wd"], "ESE")
        self.assertEqual(result.loc[102, "wd"], "NE")
        self.assertTrue(pd.isna(raw.loc[raw["No"].eq(107), "wd"].iat[0]))

    def test_target_and_eligibility_are_preserved(self):
        transformed = self.fit().transform(self.observations)
        assert_series_equal(transformed["PM2.5"], self.observations["PM2.5"])
        assert_series_equal(transformed["target_observed"], self.observations["target_observed"])
        eligible = target_eligibility(transformed)
        self.assertEqual(transformed.loc[~eligible, "No"].tolist(), [102, 108])
        self.assertTrue(transformed.loc[~eligible, "PM2.5"].isna().all())
        self.assertEqual(transformed.loc[transformed["No"].eq(107), "PM2.5"].iat[0], 999)

    def test_model_input_projection_blocks_target_and_all_audit_metadata(self):
        forbidden = ("pm25_high_iqr_candidate", "pm25_gt_pm10", "raw_missing_cell_count",
                     "raw_numeric_predictor_missing_count", "raw_wd_missing", "new_audit_flag")
        observations = self.observations.assign(**dict.fromkeys(forbidden, 1))
        output = self.fit(observations).transform(observations)
        requested = ["wd", "PM10_missing", "PM10", "TEMP"]
        projected = model_inputs(output, columns=requested)
        assert_frame_equal(projected, output[requested])
        for name in (*forbidden, "PM2.5", "target_observed", "No", "station", "datetime"):
            with self.subTest(column=name), self.assertRaisesRegex(ValueError, "outside the model input allowlist"):
                model_inputs(output, columns=["PM10", name])

    def test_transform_is_deterministic_and_preserves_shuffled_row_identity(self):
        rows = self.observations.sample(frac=1, random_state=5).copy()
        rows.index = pd.Index([5, 2, 5, 6, 8, 3, 4, 0, 9, 1, 10, 11], name="source_order")
        manifest = self.manifest.sample(frac=1, random_state=19).copy()
        manifest["datetime"] = manifest["datetime"].dt.strftime("%Y-%m-%d %H:%M")
        fitted = self.fit(rows, manifest)
        result = fitted.transform(rows)
        assert_frame_equal(result, fitted.transform(rows))
        assert_frame_equal(result, self.fit().transform(rows))
        protected = ["No", "station", "datetime", "year", "month", "day", "hour", "PM2.5", "target_observed", *MASKS]
        assert_frame_equal(result[protected], rows[protected])
        self.assertEqual(result.columns.tolist(), rows.columns.tolist())

    def test_rejects_predictors_without_observed_training_values(self):
        changed = self.observations.copy()
        train = changed["datetime"].isin(self.manifest.loc[self.manifest["split"].eq("train"), "datetime"])
        changed.loc[train, "CO"] = np.nan
        changed.loc[train, "CO_missing"] = 1
        self.assertTrue(changed.loc[~train, "CO"].notna().all())
        with self.assertRaisesRegex(ValueError, "No observed training values for predictors: CO"):
            self.fit(changed)

    def test_rejects_invalid_chronological_manifests(self):
        reversed_partitions = self.manifest.assign(split=["train", "validation", "train", "validation", "validation", "test", "test"])
        unknown = self.manifest.copy()
        unknown.loc[0, "split"] = "holdout"
        for manifest, message in (
            (pd.concat([self.manifest, self.manifest.iloc[[0]]]), "exactly once"),
            (self.manifest.drop(index=1), "coverage"),
            (reversed_partitions, "chronological"),
            (unknown, "nonempty train, validation, and test"),
            (self.manifest.assign(datetime=self.manifest["datetime"].dt.tz_localize("UTC")), "timezone-naive"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.fit(manifest=manifest)

    def test_rejects_duplicate_observation_keys_and_inconsistent_masks(self):
        duplicate = pd.concat([self.observations, self.observations.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, r"duplicate \(station, datetime\)"):
            self.fit(duplicate)
        bad = self.observations.copy()
        bad.loc[bad["No"].eq(107), "PM10_missing"] = 0
        with self.assertRaisesRegex(ValueError, "PM10_missing disagrees"):
            self.fit().transform(bad)
        bad.loc[bad["No"].eq(108), "target_observed"] = 1
        with self.assertRaisesRegex(ValueError, "target_observed disagrees"):
            target_eligibility(bad)

    def test_requires_a_fit_before_transform(self):
        with self.assertRaisesRegex(RuntimeError, "Fit the imputer"):
            StationMedianImputer().transform(self.observations)

    def test_requires_a_manifest_before_fitting(self):
        with self.assertRaisesRegex(ValueError, "chronological split manifest is required"):
            StationMedianImputer().fit(self.observations, manifest=None)


if __name__ == "__main__":
    unittest.main()
