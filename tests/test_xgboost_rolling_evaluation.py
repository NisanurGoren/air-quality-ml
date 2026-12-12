import unittest

import numpy as np
import pandas as pd

from air_quality.features.fold_preprocessor import compute_24h_time_window_series
from air_quality.models.xgboost.rolling_evaluation import (
    compute_rolling_averages,
    evaluate_rolling_averages,
)


class XGBoostRollingEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.metadata = pd.DataFrame({
            "station": "A",
            "datetime": pd.date_range("2026-01-01", periods=26, freq="h"),
            "split": "validation",
        })
        self.actual = np.arange(26, dtype=float)
        self.predicted = 2 * self.actual + 1

    def test_complete_windows_are_right_aligned_and_averaged_separately(self):
        result = compute_rolling_averages(self.metadata, self.actual, self.predicted)
        self.assertEqual(result["is_valid"].tolist(), [False] * 23 + [True] * 3)
        self.assertEqual(result["n_paired_hours"].tolist(), list(range(1, 25)) + [24, 24])
        columns = ["y_true_24h", "y_pred_24h"]
        self.assertTrue(result.loc[:22, columns].isna().all().all())
        np.testing.assert_array_equal(result.loc[23:, "y_true_24h"], [11.5, 12.5, 13.5])
        np.testing.assert_array_equal(result.loc[23:, "y_pred_24h"], [24, 26, 28])

    def test_future_values_do_not_change_earlier_windows(self):
        altered = self.actual.copy()
        altered[-1] = 10000
        original = compute_rolling_averages(self.metadata, self.actual, self.predicted)
        changed = compute_rolling_averages(self.metadata, altered, self.predicted)
        pd.testing.assert_frame_equal(original.iloc[:-1], changed.iloc[:-1])
        self.assertNotEqual(original.iloc[-1]["y_true_24h"], changed.iloc[-1]["y_true_24h"])

    def test_18_of_24_counts_pairs_and_keeps_real_time_window(self):
        full = pd.concat([self.metadata, self.metadata.iloc[[-1]].assign(
            datetime=self.metadata.datetime.iloc[-1] + pd.Timedelta(hours=1),
        )], ignore_index=True)
        actual = np.r_[self.actual, 26.0]
        keep = actual != 1
        predicted = 2 * actual + 1
        predicted[2] = np.nan
        metadata = full.loc[keep]
        result = evaluate_rolling_averages(
            metadata, actual[keep], predicted[keep], min_periods=18,
        )
        hours = result.windows.set_index("datetime")
        for offset, count, valid in ((18, 17, False), (19, 18, True), (25, 23, True), (26, 24, True)):
            row = hours.loc[full.loc[offset, "datetime"]]
            self.assertEqual(row.n_paired_hours, count)
            self.assertEqual(row.is_valid, valid)
        self.assertTrue(pd.isna(hours.iloc[17].y_true_24h))
        self.assertEqual(result.coverage_ratio, result.valid_windows / len(metadata))
        self.assertEqual(result.min_periods, 18)
        for value in (True, np.bool_(True), 18.0, "18", 0, 25):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "min_periods"):
                compute_rolling_averages(metadata, actual[keep], predicted[keep], min_periods=value)

    def test_shared_helper_matches_finite_shuffled_stations_with_clipping(self):
        keep = self.actual != 3
        metadata = pd.concat([self.metadata.loc[keep], self.metadata.loc[keep].assign(station="B")])
        actual = np.r_[self.actual[keep], 100 + self.actual[keep]]
        predicted = np.tile(np.where(self.actual[keep] % 2 == 0, -10, 10), 2)
        order = np.random.default_rng(4).permutation(len(metadata))
        metadata = metadata.iloc[order].reset_index(drop=True)
        actual, predicted = actual[order], predicted[order]
        result = evaluate_rolling_averages(
            metadata, actual, predicted, min_periods=18, prediction_policy="clip_zero",
            class_policy="shared_upper_inclusive",
        )
        for values, field, clip in ((actual, "y_true_24h", False), (predicted, "y_pred_24h", True)):
            means, mask = compute_24h_time_window_series(
                values, metadata.station, metadata.datetime, min_periods=18, clip_negatives=clip,
            )
            expected = metadata.assign(mean=means, mask=mask).sort_values(["station", "datetime"])
            np.testing.assert_allclose(result.windows[field], expected["mean"])
            np.testing.assert_array_equal(result.windows["is_valid"], expected["mask"])
        last = result.windows.loc[result.windows.is_valid, "y_pred_24h"]
        self.assertTrue((last > 0).all())  # Kırpma ortalamadan sonra yapılsaydı ilk pencere sıfır olurdu.
        self.assertTrue((predicted < 0).any())

    def test_rolling_class_policy_changes_only_class_metrics(self):
        actual = np.full(len(self.metadata), 9.05)
        predicted = np.full(len(self.metadata), 9.0)
        legacy = evaluate_rolling_averages(self.metadata, actual, predicted, min_periods=18)
        shared = evaluate_rolling_averages(
            self.metadata, actual, predicted, min_periods=18, class_policy="shared_upper_inclusive",
        )
        self.assertEqual(legacy.air_quality_metrics["accuracy"], 1)
        self.assertEqual(shared.air_quality_metrics["accuracy"], 0)
        self.assertEqual(legacy.regression_metrics, shared.regression_metrics)
        pd.testing.assert_frame_equal(legacy.windows, shared.windows)

    def test_common_masks_require_matching_source_hours_as_well_as_matching_endpoints(self):
        truth = self.metadata.iloc[:24].rename(columns={"datetime": "timestamp"}).assign(y_true=np.arange(24.0))
        first = truth.assign(y_pred=np.r_[[np.nan] * 4, np.arange(4.0, 24.0)])
        second = truth.assign(y_pred=np.where(truth.y_true.between(4, 7), np.nan, truth.y_true))
        keys = ["station", "timestamp"]

        def aligned(model):
            observed = truth.set_index(keys, verify_integrity=True).sort_index()
            candidate = model.set_index(keys, verify_integrity=True).sort_index()
            if not observed.index.equals(candidate.index) or not observed.equals(candidate[["split", "y_true"]]):
                raise ValueError("Anahtar, split veya hedef uyuşmuyor.")
            return candidate.y_pred.to_numpy()

        def windows(predicted):
            return compute_rolling_averages(
                truth, truth.y_true, predicted, time_column="timestamp", min_periods=18,
            )

        left, right = aligned(first), aligned(second.iloc[::-1])
        left_windows, right_windows = windows(left), windows(right)
        independent = windows(truth.y_true).is_valid & left_windows.is_valid & right_windows.is_valid
        self.assertEqual(int(independent.sum()), 3)
        self.assertNotEqual(left_windows.y_true_24h.iloc[-1], right_windows.y_true_24h.iloc[-1])
        common_hours = np.isfinite(left) & np.isfinite(right)
        common = windows(np.where(common_hours, left, np.nan))
        self.assertEqual(common.n_paired_hours.iloc[-1], 16)
        self.assertEqual(common.is_valid.mean(), 0.0)
        overlapping = aligned(second.assign(y_pred=np.where(truth.y_true.between(2, 5), np.nan, truth.y_true)))
        same_hours = np.isfinite(left) & np.isfinite(overlapping)
        left_common = windows(np.where(same_hours, left, np.nan))
        right_common = windows(np.where(same_hours, overlapping, np.nan))
        self.assertEqual(int(left_common.is_valid.sum()), 1)
        self.assertAlmostEqual(left_common.is_valid.mean(), 1 / 24)
        np.testing.assert_array_equal(left_common.y_true_24h, right_common.y_true_24h)
        for bad in (second.iloc[:-1], pd.concat([second, second.iloc[:1]]),
                    second.assign(split="test"), second.assign(y_true=0.0)):
            with self.assertRaises(ValueError):
                aligned(bad)

    def test_shuffled_stations_use_original_row_positions_independently(self):
        metadata = pd.concat([self.metadata, self.metadata.assign(station="B")])
        actual = np.r_[self.actual, self.actual + 100]
        predicted = np.r_[self.predicted, self.predicted + 200]
        order = np.random.default_rng(42).permutation(len(metadata))
        metadata = metadata.iloc[order].rename(columns={"datetime": "timestamp"})
        y_pred = pd.Series(predicted[order], index=np.arange(len(metadata)) + 300)
        result = compute_rolling_averages(
            metadata, actual[order], y_pred, time_column="timestamp"
        )
        self.assertEqual(result.groupby("station")["is_valid"].sum().to_dict(), {"A": 3, "B": 3})
        np.testing.assert_array_equal(
            result.loc[result["is_valid"], "y_true_24h"],
            [11.5, 12.5, 13.5, 111.5, 112.5, 113.5],
        )
        np.testing.assert_array_equal(
            result.loc[result["is_valid"], "y_pred_24h"], [24, 26, 28, 224, 226, 228]
        )

    def test_missing_hour_invalidates_window_until_it_ages_out(self):
        keep = self.actual != 1
        result = compute_rolling_averages(
            self.metadata.loc[keep], self.actual[keep], self.predicted[keep]
        ).set_index("datetime")
        hour_24, hour_25 = self.metadata.loc[[24, 25], "datetime"]
        self.assertEqual(result.loc[hour_24, "n_paired_hours"], 23)
        self.assertFalse(result.loc[hour_24, "is_valid"])
        self.assertTrue(result.loc[hour_25, "is_valid"])
        self.assertEqual(result.loc[hour_25, "y_true_24h"], 13.5)

    def test_missing_value_on_either_side_invalidates_both_averages(self):
        actual = pd.Series(self.actual, dtype="Float64")
        actual.iloc[0] = pd.NA
        predicted = self.predicted.copy()
        predicted[1] = np.nan
        result = compute_rolling_averages(self.metadata, actual, predicted)
        self.assertEqual(result.loc[23:, "n_paired_hours"].tolist(), [22, 23, 24])
        self.assertTrue(result.loc[23:24, ["y_true_24h", "y_pred_24h"]].isna().all().all())
        self.assertTrue(result.loc[25, "is_valid"])

    def test_split_boundaries_cannot_contribute_history(self):
        metadata = self.metadata.copy()
        metadata.loc[:12, "split"] = "train"
        with self.assertRaisesRegex(ValueError, "tek.*split"):
            compute_rolling_averages(metadata, self.actual, self.predicted)
        validation = metadata.iloc[13:]
        result = evaluate_rolling_averages(validation, self.actual[13:], self.predicted[13:])
        self.assertEqual(result.valid_windows, 0)
        self.assertEqual(result.windows["n_paired_hours"].iloc[0], 1)

    def test_split_metadata_is_validated_or_requires_explicit_partition(self):
        with self.assertRaisesRegex(ValueError, "eşleşmiyor"):
            compute_rolling_averages(self.metadata, self.actual, self.predicted, split="train")
        without_split = self.metadata.drop(columns="split")
        with self.assertRaisesRegex(ValueError, "belirtilmeli"):
            compute_rolling_averages(without_split, self.actual, self.predicted)
        expected = compute_rolling_averages(self.metadata, self.actual, self.predicted)
        actual = compute_rolling_averages(
            without_split, self.actual, self.predicted, split="validation"
        )
        pd.testing.assert_frame_equal(expected, actual)
        for label in (None, "unknown"):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "split"):
                compute_rolling_averages(
                    self.metadata.assign(split=label), self.actual, self.predicted
                )

    def test_invalid_or_duplicate_station_hours_are_rejected(self):
        for timestamp in (None, "invalid", "2026-01-01 00:30", "2026-01-01 00:00"):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                metadata = self.metadata.astype({"datetime": "object"})
                metadata.loc[1, "datetime"] = timestamp
                compute_rolling_averages(metadata, self.actual, self.predicted)

    def test_bad_measurements_or_misaligned_lengths_are_rejected(self):
        for value in ("invalid", np.inf, 1j):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compute_rolling_averages(
                    self.metadata, [value] * len(self.metadata), self.predicted
                )
        with self.assertRaisesRegex(ValueError, "aynı sayıda satır"):
            compute_rolling_averages(self.metadata, self.actual[:-1], self.predicted)

    def test_no_valid_windows_returns_coverage_without_metrics(self):
        result = evaluate_rolling_averages(
            self.metadata, self.actual, np.full(len(self.actual), np.nan)
        )
        self.assertEqual(result.total_observations, 26)
        self.assertEqual(result.valid_windows, 0)
        self.assertTrue(result.windows["n_paired_hours"].eq(0).all())
        self.assertIsNone(result.regression_metrics)
        self.assertIsNone(result.air_quality_metrics)
        self.assertIsNone(result.air_quality_error)

    def test_performance_metrics_use_only_valid_averages(self):
        result = evaluate_rolling_averages(self.metadata, self.actual, self.actual + 40)
        self.assertEqual(result.total_observations, 26)
        self.assertEqual(result.valid_windows, 3)
        self.assertEqual(
            result.regression_metrics,
            {"rmse": 40.0, "mae": 40.0, "mse": 1600.0, "r2": -2399.0},
        )
        quality = result.air_quality_metrics
        self.assertEqual(quality["accuracy"], 0)
        self.assertEqual(quality["macro_f1"], 0)
        self.assertEqual(quality["weighted_f1"], 0)
        self.assertEqual(quality["within_one_level_accuracy"], 1)
        self.assertEqual(quality["per_class"][1]["support"], 3)
        self.assertEqual(quality["per_class"][1]["recall"], 0)
        self.assertEqual(quality["per_class"][2]["precision"], 0)
        self.assertEqual(quality["per_class"][2]["f1"], 0)
        matrix = np.zeros((6, 6), dtype=int)
        matrix[1, 2] = 3
        np.testing.assert_array_equal(quality["confusion_matrix"], matrix)

    def test_negative_average_preserves_regression_and_reports_classification_error(self):
        result = evaluate_rolling_averages(
            self.metadata, self.actual, np.full(len(self.actual), -1.0)
        )
        self.assertEqual(result.regression_metrics["mae"], 13.5)
        self.assertIsNone(result.air_quality_metrics)
        self.assertIn("Negatif", result.air_quality_error)

    def test_inputs_are_preserved(self):
        metadata = self.metadata.copy(deep=True)
        actual = self.actual.copy()
        predicted = self.predicted.copy()
        evaluate_rolling_averages(self.metadata, self.actual, self.predicted)
        pd.testing.assert_frame_equal(metadata, self.metadata)
        np.testing.assert_array_equal(actual, self.actual)
        np.testing.assert_array_equal(predicted, self.predicted)


if __name__ == "__main__":
    unittest.main()
