import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import check_cv

from air_quality.models.xgboost.cv import build_time_series_cv


class XGBoostCVTests(unittest.TestCase):
    def setUp(self):
        self.hours = pd.date_range("2026-01-01", periods=12, freq="h")
        self.manifest = pd.DataFrame({"datetime": self.hours, "split": "train"})
        self.metadata = pd.MultiIndex.from_product(
            [["A", "B", "C"], self.hours], names=["station", "datetime"]
        ).to_frame(index=False)
        self.metadata["split"] = "train"

    def assert_expected_folds(self, metadata, manifest):
        folds = build_time_series_cv(metadata, manifest, n_splits=3)
        self.assertEqual(len(folds), 3)
        previous_train = set()
        for cutoff, (train, val) in zip((3, 6, 9), folds, strict=True):
            with self.subTest(cutoff=cutoff):
                expected_train = metadata["datetime"].isin(self.hours[:cutoff])
                expected_val = metadata["datetime"].isin(self.hours[cutoff:cutoff + 3])
                np.testing.assert_array_equal(train, np.flatnonzero(expected_train))
                np.testing.assert_array_equal(val, np.flatnonzero(expected_val))
                self.assertLess(
                    metadata.iloc[train]["datetime"].max(),
                    metadata.iloc[val]["datetime"].min(),
                )
                self.assertFalse(set(train) & set(val))
                self.assertLess(previous_train, set(train))
                previous_train = set(train)

    def test_station_sorted_rows_keep_each_hour_together(self):
        self.assert_expected_folds(self.metadata, self.manifest)

    def test_shuffled_rows_and_manifest_use_original_positions(self):
        metadata = self.metadata.sample(frac=1, random_state=42)
        metadata.index = [100] * len(metadata)
        manifest = self.manifest.sample(frac=1, random_state=7)
        self.assert_expected_folds(metadata, manifest)

    def test_missing_station_rows_do_not_move_boundaries(self):
        missing = self.metadata["station"].eq("A") & self.metadata["datetime"].isin(
            self.hours[[2, 3, 5, 9]]
        )
        self.assert_expected_folds(self.metadata.loc[~missing], self.manifest)

    def test_hour_with_no_observations_does_not_move_boundaries(self):
        metadata = self.metadata.loc[self.metadata["datetime"] != self.hours[3]]
        self.assert_expected_folds(metadata, self.manifest)

    def test_duplicate_station_hour_is_rejected(self):
        metadata = pd.concat([self.metadata, self.metadata.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "yinelenen"):
            build_time_series_cv(metadata, self.manifest, n_splits=3)

    def test_missing_or_invalid_station_is_rejected(self):
        for invalid in (None, "", "  ", 123):
            with self.subTest(station=invalid):
                metadata = self.metadata.copy()
                metadata.loc[0, "station"] = invalid
                with self.assertRaisesRegex(ValueError, "station"):
                    build_time_series_cv(metadata, self.manifest, n_splits=3)

    def test_missing_or_invalid_time_is_rejected_in_both_inputs(self):
        for source in ("metadata", "manifest"):
            for invalid in (None, "unknown", 123, "2026-01-01 00:30"):
                with self.subTest(source=source, time=invalid):
                    metadata = self.metadata.astype({"datetime": "object"})
                    manifest = self.manifest.astype({"datetime": "object"})
                    frame = metadata if source == "metadata" else manifest
                    frame.loc[0, "datetime"] = invalid
                    with self.assertRaisesRegex(ValueError, "saat"):
                        build_time_series_cv(metadata, manifest, n_splits=3)

    def test_metadata_hour_outside_manifest_is_rejected(self):
        metadata = self.metadata.copy()
        metadata.loc[0, "datetime"] = pd.Timestamp("2026-01-01 12:00")
        with self.assertRaisesRegex(ValueError, "manifestosu dışında"):
            build_time_series_cv(metadata, self.manifest, n_splits=3)

    def test_non_training_records_are_rejected_in_both_inputs(self):
        for split in ("validation", "test", None):
            for source in ("metadata", "manifest"):
                with self.subTest(split=split, source=source):
                    metadata = self.metadata.copy()
                    manifest = self.manifest.copy()
                    frame = metadata if source == "metadata" else manifest
                    frame.loc[0, "split"] = split
                    with self.assertRaisesRegex(ValueError, "train"):
                        build_time_series_cv(metadata, manifest, n_splits=3)

    def test_duplicate_or_missing_manifest_hour_is_rejected(self):
        duplicate = pd.concat([self.manifest, self.manifest.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "yalnızca bir kez"):
            build_time_series_cv(self.metadata, duplicate, n_splits=3)
        with self.assertRaisesRegex(ValueError, "kesintisiz"):
            build_time_series_cv(self.metadata, self.manifest.drop(index=4), n_splits=3)

    def test_insufficient_hours_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "en az 4 eğitim saati"):
            build_time_series_cv(self.metadata, self.manifest.iloc[:3], n_splits=3)

    def test_empty_fold_partitions_are_rejected(self):
        for start in (0, 3):
            with self.subTest(start=start):
                excluded = self.hours[start:start + 3]
                metadata = self.metadata.loc[~self.metadata["datetime"].isin(excluded)]
                with self.assertRaisesRegex(ValueError, "1. CV katında"):
                    build_time_series_cv(metadata, self.manifest, n_splits=3)

    def test_inputs_are_preserved_and_sklearn_accepts_positions(self):
        metadata = self.metadata.drop(columns="split").rename(columns={"datetime": "timestamp"})
        manifest = self.manifest.drop(columns="split").rename(columns={"datetime": "timestamp"})
        originals = metadata.copy(), manifest.copy()
        folds = build_time_series_cv(metadata, manifest, n_splits=3, time_column="timestamp")
        sklearn_cv = check_cv(folds)
        self.assertEqual(sklearn_cv.get_n_splits(), 3)
        for expected, actual in zip(folds, sklearn_cv.split(metadata), strict=True):
            np.testing.assert_array_equal(expected[0], actual[0])
            np.testing.assert_array_equal(expected[1], actual[1])
        pd.testing.assert_frame_equal(metadata, originals[0])
        pd.testing.assert_frame_equal(manifest, originals[1])


if __name__ == "__main__":
    unittest.main()
