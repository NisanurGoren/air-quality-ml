import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error

from air_quality.models.xgboost.evaluation import (
    evaluate_air_quality,
    evaluate_by_station_and_hour,
    evaluate_regression,
    pm25_to_levels,
)


class XGBoostEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.metadata = pd.DataFrame(
            {
                "station": ["B", "A", "A", "A"],
                "timestamp": [
                    "2026-01-01 01:00", "2026-01-02 00:00",
                    "2026-01-01 00:00", "2026-01-01 01:00",
                ],
            },
            index=[7, 3, 7, 1],
        )
        self.actual = np.array([40.0, 20.0, 10.0, 30.0])
        self.predicted = np.array([44.0, 18.0, 11.0, 30.0])

    def test_regression_metrics_match_sklearn_and_keep_negative_predictions(self):
        actual, predicted = [1.0, 3.0, 5.0], [-1.0, 4.0, 5.0]
        metrics = evaluate_regression(actual, predicted)
        for key, metric in {
            "rmse": root_mean_squared_error,
            "mae": mean_absolute_error,
            "mse": mean_squared_error,
            "r2": r2_score,
        }.items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(metrics[key], metric(actual, predicted))
        self.assertIsNone(evaluate_regression([5], [5])["r2"])

    def test_perfect_predictions_for_all_levels(self):
        values = [0, 10, 40, 60, 150, 250]
        self.assertEqual(
            evaluate_regression(values, values),
            {"rmse": 0.0, "mae": 0.0, "mse": 0.0, "r2": 1.0},
        )
        result = evaluate_air_quality(values, values)
        for metric in ("accuracy", "macro_f1", "weighted_f1", "within_one_level_accuracy"):
            self.assertEqual(result[metric], 1.0)
        np.testing.assert_array_equal(result["confusion_matrix"], np.eye(6, dtype=int))

    def test_all_class_boundaries_and_extra_decimal_digits(self):
        for dtype in (np.float64, np.float32):
            with self.subTest(dtype=dtype):
                values = np.array(
                    [0, 9.0, 9.05, 9.1, 35.4, 35.45, 35.5, 55.4, 55.49, 55.5,
                     125.4, 125.49, 125.5, 225.4, 225.49, 225.5, 500],
                    dtype=dtype,
                )
                expected = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5]
                np.testing.assert_array_equal(pm25_to_levels(values), expected)

    def test_classification_rejects_negative_actuals_and_predictions(self):
        for actual, predicted in (([-0.01], [0]), ([0], [-0.01])):
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaisesRegex(ValueError, "negatif"):
                    evaluate_air_quality(actual, predicted)

    def test_both_class_policies_at_every_boundary_in_float32_and_float64(self):
        values = [0, 9.0, 9.05, 9.1, 35.4, 35.45, 35.5, 55.4, 55.45, 55.5,
                  125.4, 125.45, 125.5, 225.4, 225.45, 225.5, 300]
        legacy = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5]
        shared = {
            np.float32: [0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5],
            np.float64: [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
        }
        for dtype, expected in shared.items():
            with self.subTest(dtype=dtype):
                array = np.array(values, dtype=dtype)
                np.testing.assert_array_equal(pm25_to_levels(array, class_policy="truncate_to_one_decimal"), legacy)
                actual = pm25_to_levels(array, class_policy="shared_upper_inclusive")
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(actual, np.digitize(array, [9, 35.4, 55.4, 125.4, 225.4], right=True))

    def test_shared_class_metrics_and_invalid_policy(self):
        result = evaluate_air_quality(
            [0, 9.05, 35.45, 125.45], [9.0, 9.1, 35.4, 225.45],
            class_policy="shared_upper_inclusive",
        )
        matrix = np.zeros((6, 6), dtype=int)
        matrix[0, 0] = matrix[1, 1] = matrix[2, 1] = matrix[4, 5] = 1
        np.testing.assert_array_equal(result["confusion_matrix"], matrix)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["within_one_level_accuracy"], 1)
        self.assertEqual(result["per_class"][1], {"precision": 0.5, "recall": 1, "f1": 2 / 3, "support": 1})
        self.assertAlmostEqual(result["macro_f1"], (1 + 2 / 3) / 6)
        self.assertAlmostEqual(result["weighted_f1"], (1 + 2 / 3) / 4)
        for value in (-1, np.nan, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pm25_to_levels([value], class_policy="shared_upper_inclusive")
        with self.assertRaisesRegex(ValueError, "sınıf politikası"):
            evaluate_air_quality([0], [0], class_policy="unknown")

    def test_invalid_or_nonfinite_numbers_are_rejected(self):
        for value in (None, np.nan, np.inf, -np.inf, "invalid", 1 + 2j):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    pm25_to_levels([value])
                with self.assertRaises(ValueError):
                    evaluate_regression([0], [value])

    def test_air_quality_metrics_include_absent_classes(self):
        result = evaluate_air_quality([0, 10, 10, 40], [0, 0, 10, 0])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["within_one_level_accuracy"], 0.75)
        self.assertEqual(list(result["per_class"]), list(range(6)))
        for level, precision, recall, f1, support in (
            (0, 1 / 3, 1, 0.5, 1),
            (1, 1, 0.5, 2 / 3, 2),
            (2, 0, 0, 0, 1),
            (5, 0, 0, 0, 0),
        ):
            with self.subTest(level=level):
                scores = result["per_class"][level]
                self.assertAlmostEqual(scores["precision"], precision)
                self.assertAlmostEqual(scores["recall"], recall)
                self.assertAlmostEqual(scores["f1"], f1)
                self.assertEqual(scores["support"], support)
        self.assertAlmostEqual(result["macro_f1"], (0.5 + 2 / 3) / 6)
        self.assertAlmostEqual(result["weighted_f1"], (0.5 + 2 * (2 / 3)) / 4)
        expected = np.zeros((6, 6), dtype=int)
        expected[0, 0] = expected[1, 0] = expected[1, 1] = expected[2, 0] = 1
        np.testing.assert_array_equal(result["confusion_matrix"], expected)

    def test_station_and_hour_metrics_keep_positions_and_counts(self):
        station, hour = evaluate_by_station_and_hour(
            self.metadata, self.actual, self.predicted, time_column="timestamp"
        )
        self.assertEqual(station["n_samples"].to_dict(), {"A": 3, "B": 1})
        expected = evaluate_regression(self.actual[1:], self.predicted[1:])
        for metric, value in expected.items():
            self.assertAlmostEqual(station.loc["A", metric], value)
        self.assertEqual(station.loc["B", "rmse"], 4)
        self.assertTrue(pd.isna(station.loc["B", "r2"]))
        self.assertEqual(hour.index.tolist(), list(range(24)))
        self.assertEqual(hour["n_samples"].tolist(), [2, 2] + [0] * 22)
        self.assertAlmostEqual(hour.loc[0, "mae"], 1.5)
        self.assertAlmostEqual(hour.loc[1, "mse"], 8)
        self.assertTrue(hour.loc[2:, ["rmse", "mae", "mse", "r2"]].isna().all().all())

    def test_single_observation_hour_has_undefined_r2(self):
        _, hour = evaluate_by_station_and_hour(
            self.metadata.iloc[:1].rename(columns={"timestamp": "datetime"}), [40], [44]
        )
        self.assertEqual(hour.loc[1, "n_samples"], 1)
        self.assertTrue(pd.isna(hour.loc[1, "r2"]))

    def test_empty_or_mismatched_inputs_are_rejected(self):
        for evaluate in (evaluate_regression, evaluate_air_quality):
            with self.subTest(evaluate=evaluate.__name__):
                for actual, predicted in (([], []), ([1, 2], [1]), ([[1]], [[1]])):
                    with self.assertRaises(ValueError):
                        evaluate(actual, predicted)
        with self.assertRaisesRegex(ValueError, "aynı sayıda satır"):
            evaluate_by_station_and_hour(
                self.metadata.iloc[:-1], self.actual, self.predicted, time_column="timestamp"
            )

    def test_invalid_metadata_keys_are_rejected(self):
        examples = [
            ("station", None),
            ("station", " "),
            ("timestamp", None),
            ("timestamp", "bad-time"),
            ("timestamp", "2026-01-01 01:30"),
            ("timestamp", "2026-01-01T01:00Z"),
            ("timestamp", "2026-01-01 00:00"),  # duplicate station A/hour
        ]
        for column, invalid in examples:
            with self.subTest(column=column, invalid=invalid):
                metadata = self.metadata.copy()
                metadata.loc[3, column] = invalid
                with self.assertRaises(ValueError):
                    evaluate_by_station_and_hour(
                        metadata, self.actual, self.predicted, time_column="timestamp"
                    )
        with self.assertRaisesRegex(ValueError, "station"):
            evaluate_by_station_and_hour(
                self.metadata.drop(columns="station"),
                self.actual, self.predicted, time_column="timestamp",
            )

    def test_inputs_are_preserved(self):
        metadata, actual, predicted = self.metadata.copy(), self.actual.copy(), self.predicted.copy()
        evaluate_by_station_and_hour(
            self.metadata, self.actual, self.predicted, time_column="timestamp"
        )
        evaluate_air_quality(self.actual, self.predicted)
        evaluate_regression(self.actual, self.predicted)
        pd.testing.assert_frame_equal(metadata, self.metadata)
        np.testing.assert_array_equal(actual, self.actual)
        np.testing.assert_array_equal(predicted, self.predicted)


if __name__ == "__main__":
    unittest.main()
