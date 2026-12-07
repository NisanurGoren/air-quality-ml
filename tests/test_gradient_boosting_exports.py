import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from air_quality.models.gradient_boosting.exports import (
    save_validation_outputs,
)


class GradientBoostingExportTests(unittest.TestCase):
    def export(self, directory, **changes):
        arguments = {
            "run_id": "gradient_boosting_S1_check",
            "metrics": {"rmse": 1.0, "mae": 1.0},
            "metadata": pd.DataFrame({
                "station": ["A", "A"],
                "timestamp": ["2016-01-01 00:00", "2016-01-01 01:00"],
            }, index=[10, 20]),
            "y_true": [10.0, 20.0],
            "y_pred": [11.0, 19.0],
            "output_dir": directory,
        }
        arguments.update(changes)
        return save_validation_outputs(**arguments)

    def test_saved_values_and_row_alignment(self):
        with TemporaryDirectory() as directory:
            metrics_path, predictions_path = self.export(directory)

            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["split"], "validation")
            self.assertEqual(payload["n_samples"], 2)
            self.assertEqual(payload["metrics"]["rmse"], 1.0)

            frame = pd.read_csv(predictions_path)
            self.assertEqual(
                list(frame.columns),
                ["station", "timestamp", "y_true", "y_pred"],
            )
            self.assertEqual(frame["y_true"].tolist(), [10.0, 20.0])
            self.assertEqual(frame["y_pred"].tolist(), [11.0, 19.0])

    def test_mismatched_lengths_create_no_files(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.export(directory, y_pred=[11.0])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_existing_outputs_are_not_overwritten(self):
        with TemporaryDirectory() as directory:
            metrics_path, predictions_path = self.export(directory)
            original = predictions_path.read_bytes()

            with self.assertRaises(FileExistsError):
                self.export(directory, y_pred=[100.0, 200.0])

            self.assertEqual(predictions_path.read_bytes(), original)

    def test_nonfinite_metrics_create_no_files(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.export(directory, metrics={"rmse": float("nan")})
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
