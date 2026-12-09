import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

from air_quality.models.xgboost.evaluation import evaluate_air_quality
from air_quality.models.xgboost.rolling_evaluation import evaluate_rolling_averages
from air_quality.models.xgboost.visualization import (
    plot_actual_vs_predicted,
    plot_confusion_matrix,
    plot_residuals,
    plot_rolling_station_timeseries,
    plot_station_timeseries,
    save_figure,
)


class XGBoostVisualizationTests(unittest.TestCase):
    def setUp(self):
        self.metadata = pd.DataFrame({
            "station": ["A", "B", "A", "A", "A"],
            "timestamp": [
                "2026-01-02 03:00", "2026-01-02 02:00", "2026-01-02 00:00",
                "2026-01-01 23:00", "2026-01-02 02:00",
            ],
            "split": "validation",
        }, index=[5, 3, 5, 2, 7])
        self.actual = np.array([30.0, 90.0, 10.0, 8.0, 20.0])
        self.predicted = np.array([31.0, 99.0, -2.0, 7.0, 18.0])

    def plot_station(self, **changes):
        options = {"station": "A", "time_column": "timestamp", **changes}
        return plot_station_timeseries(self.metadata, self.actual, self.predicted, **options)

    def test_scatter_uses_correct_axes_and_identity_line(self):
        figure = plot_actual_vs_predicted(self.actual, self.predicted, metric="rmse")
        self.assertIsInstance(figure.canvas, FigureCanvasAgg)
        ax = figure.axes[0]
        np.testing.assert_array_equal(
            ax.collections[0].get_offsets(), np.column_stack([self.actual, self.predicted])
        )
        line, = ax.lines
        np.testing.assert_array_equal(line.get_xdata(), [-2, 99])
        np.testing.assert_array_equal(line.get_xdata(), line.get_ydata())
        self.assertIn("Gerçek", ax.get_xlabel())
        self.assertIn("Tahmin", ax.get_ylabel())
        self.assertIn("µg/m³", ax.get_xlabel())
        self.assertTrue(ax.texts[0].get_text().startswith("RMSE"))

    def test_residual_sign_and_zero_reference(self):
        ax = plot_residuals([10, 10, 10], [7, 9, 12], bins=[-4, -2, 0, 3, 4]).axes[0]
        self.assertEqual([bar.get_height() for bar in ax.patches], [1, 1, 1, 0])
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 0])
        self.assertIn("y_pred - y_true", ax.get_xlabel())

    def test_station_selection_sorting_date_filter_and_hour_gap(self):
        ax = self.plot_station(start="2026-01-02", end="2026-01-02").axes[0]
        actual, predicted = ax.lines
        self.assertEqual(
            pd.DatetimeIndex(actual.get_xdata()).tolist(),
            pd.date_range("2026-01-02", periods=4, freq="h").tolist(),
        )
        np.testing.assert_array_equal(actual.get_ydata(), [10, np.nan, 20, 30])
        np.testing.assert_array_equal(predicted.get_ydata(), [-2, np.nan, 18, 31])
        self.assertIn("A · Saatlik", ax.get_title())
        station_b = self.plot_station(station="B").axes[0]
        np.testing.assert_array_equal(station_b.lines[0].get_ydata(), [90])

    def test_rolling_plot_breaks_line_at_invalid_windows(self):
        metadata = pd.DataFrame({
            "station": "A", "datetime": pd.date_range("2026-01-01", periods=50, freq="h"),
            "split": "validation",
        })
        actual = np.arange(50, dtype=float)
        predicted = actual + 1
        predicted[24] = np.nan
        windows = evaluate_rolling_averages(metadata, actual, predicted).windows
        ax = plot_rolling_station_timeseries(windows, station="A").axes[0]
        self.assertIn("24 saatlik", ax.get_title())
        np.testing.assert_array_equal(
            np.flatnonzero(np.isfinite(ax.lines[0].get_ydata())), [23, 48, 49]
        )
        np.testing.assert_array_equal(
            ax.lines[1].get_ydata()[[23, 48, 49]], [12.5, 37.5, 38.5]
        )
        with self.assertRaisesRegex(ValueError, "geçerli 24 saatlik"):
            plot_rolling_station_timeseries(windows.iloc[:23], station="A")

    def test_confusion_matrix_uses_evaluation_rows_columns_and_counts(self):
        metrics = evaluate_air_quality([0, 10, 10, 40], [0, 0, 10, 0])
        for aggregation, title in (("hourly", "Saatlik"), ("24h", "24 saatlik")):
            with self.subTest(aggregation=aggregation):
                ax = plot_confusion_matrix(metrics, aggregation=aggregation).axes[0]
                np.testing.assert_array_equal(ax.images[0].get_array(), metrics["confusion_matrix"])
                self.assertEqual(ax.get_xticks().tolist(), list(range(6)))
                self.assertEqual(ax.get_yticks().tolist(), list(range(6)))
                self.assertIn("Tahmin", ax.get_xlabel())
                self.assertIn("Gerçek", ax.get_ylabel())
                self.assertIn(title, ax.get_title())
                labels = {item.get_position(): item.get_text() for item in ax.texts}
                self.assertEqual(len(labels), 36)
                self.assertEqual(labels[0, 2], "1")
                self.assertEqual(labels[2, 0], "0")
        with self.assertRaisesRegex(ValueError, "sınıflandırma"):
            plot_confusion_matrix(None)

    def test_png_names_resolution_and_figure_cleanup(self):
        backend = matplotlib.get_backend()
        figures = plt.get_fignums()
        with TemporaryDirectory() as directory:
            root = Path(directory) / "figures"
            hourly = plot_actual_vs_predicted([1, 2], [2, 3])
            path = save_figure(
                hourly, run_id="xgboost_S1_v1", scenario="S1", split="validation",
                plot_type="actual_vs_predicted", output_dir=root,
            )
            self.assertEqual(path, root / "xgboost_S1_v1_validation_actual_vs_predicted.png")
            with Image.open(path) as png:
                self.assertEqual(png.format, "PNG")
                self.assertAlmostEqual(png.info["dpi"][0], 300, places=1)
                self.assertEqual(png.size[0], 2400)
            self.assertEqual(hourly.axes, [])
            path = save_figure(
                self.plot_station(), run_id="xgboost_S2_v1", scenario="S2", split="test",
                plot_type="timeseries", variant="A_20260102", output_dir=root, dpi=90,
            )
            self.assertEqual(path.name, "xgboost_S2_v1_test_timeseries__A_20260102.png")
            metrics = evaluate_air_quality([1, 2], [2, 3])
            path = save_figure(
                plot_confusion_matrix(metrics, aggregation="24h"),
                run_id="xgboost_S2_v1", scenario="S2", split="test",
                plot_type="confusion_matrix", aggregation="24h", output_dir=root, dpi=90,
            )
            self.assertEqual(path.name, "xgboost_S2_v1_test_confusion_matrix_24h.png")
        self.assertEqual(plt.get_fignums(), figures)
        self.assertEqual(matplotlib.get_backend(), backend)

    def test_existing_files_are_preserved_and_scale_names_do_not_collide(self):
        with TemporaryDirectory() as directory:
            options = {
                "run_id": "xgboost_S1_v1", "scenario": "S1", "split": "validation",
                "plot_type": "timeseries", "output_dir": directory, "dpi": 80,
            }
            first = save_figure(self.plot_station(), variant="24h", **options)
            original = first.read_bytes()
            with self.assertRaises(FileExistsError):
                save_figure(self.plot_station(), variant="24h", **options)
            second = save_figure(self.plot_station(), aggregation="24h", **options)
            self.assertEqual(first.read_bytes(), original)
            self.assertNotEqual(first, second)

    def test_invalid_observations_metadata_and_periods_are_rejected(self):
        for function in (plot_actual_vs_predicted, plot_residuals):
            for actual, predicted in (([1], [1, 2]), ([np.nan], [1]), ([1], [np.inf])):
                with self.subTest(plot=function, actual=actual), self.assertRaises(ValueError):
                    function(actual, predicted)
        for metadata in (
            self.metadata.assign(timestamp=None),
            self.metadata.assign(timestamp="2026-01-01 00:00"),
            self.metadata.assign(split=["test", "validation", "validation", "validation", "validation"]),
        ):
            with self.assertRaises(ValueError):
                plot_station_timeseries(
                    metadata, self.actual, self.predicted, station="A", time_column="timestamp"
                )
        for options in ({"station": "missing"}, {"start": "bad-date"}, {"split": "test"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plot_station(**options)
        with self.assertRaises(ValueError):
            plot_confusion_matrix({"confusion_matrix": np.zeros((5, 5), dtype=int)})

    def test_invalid_filename_does_not_create_directories(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "figures"
            options = {
                "run_id": "xgboost_S1_v1", "scenario": "S1", "split": "validation",
                "plot_type": "residuals", "output_dir": root,
            }
            for change in (
                {"run_id": "../escape"}, {"scenario": "S2"}, {"split": "train"},
                {"plot_type": "other.png"}, {"variant": "../station"}, {"dpi": 0},
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    save_figure(plot_residuals([1], [2]), **(options | change))
            self.assertFalse(root.exists())

    def test_inputs_are_preserved(self):
        metadata = self.metadata.copy(deep=True)
        actual, predicted = self.actual.copy(), self.predicted.copy()
        self.plot_station()
        plot_actual_vs_predicted(self.actual, self.predicted)
        plot_residuals(self.actual, self.predicted)
        pd.testing.assert_frame_equal(self.metadata, metadata)
        np.testing.assert_array_equal(self.actual, actual)
        np.testing.assert_array_equal(self.predicted, predicted)


if __name__ == "__main__":
    unittest.main()
