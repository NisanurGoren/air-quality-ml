import unittest

import numpy as np
import pandas as pd

from air_quality.models.random_forest.cv import hourly_time_splits


class HourlyTimeSplitsTests(unittest.TestCase):
    def setUp(self):
        self.hours = pd.date_range("2026-01-01", periods=12, freq="h")
        self.timestamps = self.hours.repeat(2)

    def test_creates_expected_number_of_chronological_hour_grouped_folds(self):
        folds = hourly_time_splits(self.timestamps, n_splits=3)

        self.assertEqual(len(folds), 3)
        previous_train = set()
        for (train, validation), start in zip(folds, (3, 6, 9), strict=True):
            self.assertFalse(set(train) & set(validation))
            self.assertLess(self.timestamps[train].max(), self.timestamps[validation].min())
            np.testing.assert_array_equal(
                validation,
                np.flatnonzero(
                    self.timestamps.isin(self.hours[start : start + 3])
                ),
            )
            train_set = set(train)
            self.assertTrue(previous_train.issubset(train_set))
            previous_train = train_set

            for indices in (train, validation):
                counts = pd.Series(self.timestamps[indices]).value_counts()
                self.assertTrue((counts == 2).all())

    def test_returns_original_row_positions_not_dataframe_index_labels(self):
        timestamps = pd.Series(self.timestamps, index=np.arange(500, 524))
        folds = hourly_time_splits(timestamps, n_splits=3)

        all_indices = np.concatenate([np.concatenate(fold) for fold in folds])
        self.assertTrue(np.all(all_indices >= 0))
        self.assertTrue(np.all(all_indices < len(timestamps)))
        np.testing.assert_array_equal(folds[0][1], np.arange(6, 12))

    def test_observed_only_metadata_does_not_claim_a_manifest_axis(self):
        _, metadata = hourly_time_splits(
            self.timestamps,
            n_splits=3,
            return_metadata=True,
        )

        self.assertEqual(metadata[0]["time_axis"], "observed_unique_hours")
        self.assertNotIn("manifest_train_hour_count", metadata[0])

    def test_missing_station_rows_do_not_change_hour_boundaries(self):
        row_hours = []
        for index, hour in enumerate(self.hours):
            row_hours.extend([hour] if index in {2, 5, 9} else [hour, hour])
        timestamps = pd.DatetimeIndex(row_hours)

        folds = hourly_time_splits(timestamps, n_splits=3)

        self.assertEqual(len(folds), 3)
        for train, validation in folds:
            self.assertLess(timestamps[train].max(), timestamps[validation].min())
            self.assertFalse(set(train) & set(validation))
            self.assertFalse(set(timestamps[train]) & set(timestamps[validation]))

    def test_manifest_axis_keeps_equal_validation_folds_when_rows_are_missing(self):
        manifest = pd.date_range("2026-01-01", periods=12, freq="h")
        observed_hours = manifest.delete([2, 5, 9])
        row_hours = observed_hours.repeat(2)
        folds, metadata = hourly_time_splits(
            row_hours,
            manifest,
            n_splits=3,
            return_metadata=True,
        )

        self.assertEqual(len(folds), 3)
        expected_indices = (
            (np.arange(0, 4), np.arange(4, 8)),
            (np.arange(0, 8), np.arange(8, 14)),
            (np.arange(0, 14), np.arange(14, 18)),
        )
        for actual, expected in zip(folds, expected_indices, strict=True):
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
        self.assertEqual(
            [fold["manifest_validation_hour_count"] for fold in metadata],
            [3, 3, 3],
        )
        self.assertEqual(
            [fold["validation_unique_hours"] for fold in metadata],
            [2, 3, 2],
        )

    def test_rejects_sorted_duplicate_discontinuous_and_external_manifest_hours(self):
        manifest = pd.date_range("2026-01-01", periods=8, freq="h")
        observed = manifest[:6].repeat(2)
        with self.assertRaises(ValueError):
            hourly_time_splits(
                observed,
                manifest.insert(5, pd.Timestamp("2026-01-01 04:00")),
                n_splits=2,
            )
        with self.assertRaises(ValueError):
            hourly_time_splits(observed, manifest.delete(4), n_splits=2)
        with self.assertRaises(ValueError):
            hourly_time_splits(
                pd.DatetimeIndex(["2026-01-02"]).repeat(2),
                manifest,
                n_splits=2,
            )

    def test_manifest_gap_uses_manifest_hours_and_reports_the_same_boundaries(self):
        manifest = pd.date_range("2026-01-01", periods=12, freq="h")
        observed_hours = manifest.delete([2, 5, 9])
        row_hours = observed_hours.repeat(2)
        folds, metadata = hourly_time_splits(
            row_hours,
            manifest,
            n_splits=3,
            gap_hours=2,
            return_metadata=True,
        )

        np.testing.assert_array_equal(folds[0][0], [0, 1])
        np.testing.assert_array_equal(folds[0][1], [4, 5, 6, 7])
        self.assertEqual(metadata[0]["manifest_train_hour_count"], 1)
        self.assertEqual(metadata[0]["manifest_train_end"], manifest[0].isoformat())
        self.assertEqual(metadata[0]["manifest_validation_start"], manifest[3].isoformat())
        self.assertEqual(metadata[0]["manifest_validation_hour_count"], 3)
        for train, validation in folds:
            self.assertLess(
                row_hours[train].max(),
                row_hours[validation].min() - pd.Timedelta(2, unit="h"),
            )

    def test_gap_uses_calendar_hours_when_observation_hours_are_missing(self):
        hours = pd.DatetimeIndex(
            [
                "2026-01-01 00:00",
                "2026-01-01 01:00",
                "2026-01-01 02:00",
                "2026-01-01 04:00",
                "2026-01-01 05:00",
                "2026-01-01 06:00",
                "2026-01-01 07:00",
                "2026-01-01 08:00",
                "2026-01-01 09:00",
                "2026-01-01 10:00",
                "2026-01-01 11:00",
                "2026-01-01 12:00",
            ]
        )

        folds = hourly_time_splits(hours, n_splits=3, gap_hours=2)

        np.testing.assert_array_equal(folds[0][0], [0, 1])
        self.assertLess(
            hours[folds[0][0]].max(),
            hours[folds[0][1]].min() - pd.Timedelta(2, unit="h"),
        )
        for train, validation in folds:
            self.assertLess(
                hours[train].max(),
                hours[validation].min() - pd.Timedelta(2, unit="h"),
            )

    def test_gap_that_empties_a_fold_is_rejected(self):
        with self.assertRaises(ValueError):
            hourly_time_splits(self.hours[:6], n_splits=2, gap_hours=2)

    def test_rejects_empty_invalid_nat_unsorted_subhour_and_timezone_times(self):
        invalid_inputs = (
            [],
            ["not a timestamp"],
            [pd.Timestamp("2026-01-01"), pd.NaT],
            self.timestamps[::-1],
            [pd.Timestamp("2026-01-01 00:30")],
            pd.date_range("2026-01-01", periods=8, freq="h", tz="UTC"),
            [0, 1, 2],
        )
        for timestamps in invalid_inputs:
            with self.subTest(timestamps=str(timestamps)), self.assertRaises(ValueError):
                hourly_time_splits(timestamps, n_splits=2)

    def test_rejects_invalid_split_counts_and_insufficient_unique_hours(self):
        for n_splits in (0, 1, -1, 2.5, True, np.bool_(True)):
            with self.subTest(n_splits=n_splits), self.assertRaises(ValueError):
                hourly_time_splits(self.timestamps, n_splits=n_splits)
        with self.assertRaises(ValueError):
            hourly_time_splits(self.hours[:3], n_splits=3)

    def test_rejects_invalid_gap_values(self):
        for gap_hours in (-1, 1.5, True, np.bool_(False), "2"):
            with self.subTest(gap_hours=gap_hours), self.assertRaises(ValueError):
                hourly_time_splits(self.timestamps, gap_hours=gap_hours)


if __name__ == "__main__":
    unittest.main()
