import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from air_quality.models.gradient_boosting.validation_report import (
    generate_report, load_results, run_name,
)


class ValidationReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "metrics").mkdir()
        (self.root / "predictions").mkdir()
        for scenario in ("S1", "S2"):
            frame = pd.DataFrame({"station": ["A"] * 6,
                                  "timestamp": pd.date_range("2020-01-01", periods=6, freq="h"),
                                  "y_true": [1., 2., 3., 4., 5., 6.],
                                  "y_pred": [1.1, 2.1, 3.1, 4.1, 5.1, 6.1]})
            mse = mean_squared_error(frame.y_true, frame.y_pred)
            metrics = {"rmse": float(np.sqrt(mse)), "mse": float(mse),
                       "mae": float(mean_absolute_error(frame.y_true, frame.y_pred)),
                       "r2": float(r2_score(frame.y_true, frame.y_pred))}
            for mode in ("baseline", "tuned"):
                run_id = run_name(scenario, mode)
                record = {"run_id": run_id, "scenario": scenario,
                          "mode": "tune" if mode == "tuned" else mode,
                          "split": "validation", "metrics": metrics,
                          "data_version": "fixture", "preprocessing_version": "fixture",
                          "negative_prediction_policy": "np.clip(y_pred, 0.0, None)",
                          "n_samples": len(frame), "feature_order": ["TEMP"],
                          "input_sha256": {"input": "fixture"}}
                (self.root / "metrics" / f"{run_id}_validation.json").write_text(json.dumps(record))
            frame.to_csv(self.csv_path(scenario), index=False)

    def csv_path(self, scenario):
        return self.root / "predictions" / f"{run_name(scenario, 'tuned')}_validation.csv"

    def test_report_writes_four_images_and_preserves_inputs(self):
        before = self.csv_path("S1").read_bytes()
        out = generate_report(self.root, self.root / "figures")
        self.assertEqual(len(list(out.glob("*.png"))), 4)
        self.assertTrue((out / "validation_comparison.csv").exists())
        self.assertEqual(before, self.csv_path("S1").read_bytes())
        with self.assertRaises(FileExistsError):
            generate_report(self.root, out)

    def test_prediction_and_metric_mismatch_is_rejected_before_output(self):
        frame = pd.read_csv(self.csv_path("S1"))
        frame.loc[0, "y_pred"] += 10
        frame.to_csv(self.csv_path("S1"), index=False)
        with self.assertRaises(ValueError):
            generate_report(self.root, self.root / "figures")
        self.assertFalse((self.root / "figures").exists())

    def test_duplicate_keys_are_rejected(self):
        frame = pd.read_csv(self.csv_path("S2"))
        frame.loc[1, "timestamp"] = frame.loc[0, "timestamp"]
        frame.to_csv(self.csv_path("S2"), index=False)
        with self.assertRaises(ValueError):
            load_results(self.root)

    def test_preprocessing_version_mismatch_is_rejected(self):
        path = self.root / "metrics" / f"{run_name('S2', 'tuned')}_validation.json"
        content = json.loads(path.read_text())
        content["preprocessing_version"] = "other"
        path.write_text(json.dumps(content))
        with self.assertRaises(ValueError):
            load_results(self.root)

    def test_scenarios_must_have_same_row_keys(self):
        frame = pd.read_csv(self.csv_path("S2"))
        frame["station"] = "B"
        frame.to_csv(self.csv_path("S2"), index=False)
        with self.assertRaises(AssertionError):
            load_results(self.root)


if __name__ == "__main__":
    unittest.main()
