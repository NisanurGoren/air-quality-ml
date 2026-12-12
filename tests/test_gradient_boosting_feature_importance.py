import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from air_quality.models.gradient_boosting.common_preprocessing import CommonFoldPreprocessor
from air_quality.models.gradient_boosting.feature_importance import generate_importance, importance_tables
from air_quality.models.gradient_boosting.model import build_model


class FeatureImportanceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = pd.DataFrame({"TEMP": rng.uniform(1, 30, 40),
                               "station": ["A", "B"] * 20,
                               "wd": ["N", "S", "E", "W"] * 10,
                               "wd_missing": [0] * 40})
        self.features = list(self.X.columns)
        self.pipeline = Pipeline([
            ("preprocessing", CommonFoldPreprocessor(self.features)),
            ("model", build_model(n_estimators=5)),
        ]).fit(self.X, self.X.TEMP * 2 + self.X.station.eq("A") * 3)

    def test_names_order_and_grouped_sums_match_model(self):
        transformed, grouped = importance_tables(self.pipeline, self.features)
        self.assertEqual(set(grouped.feature), set(self.features))
        self.assertIn("wd_missing", set(grouped.feature))
        self.assertIn("wd", set(grouped.feature))
        self.assertAlmostEqual(grouped.importance.sum(), 1.)
        for row in grouped.itertuples():
            self.assertAlmostEqual(row.importance, transformed.loc[transformed.source_feature.eq(row.feature), "importance"].sum())
        self.assertEqual(transformed.feature.tolist(), transformed.sort_values(["importance", "feature"], ascending=[False, True]).feature.tolist())

    def test_metadata_feature_order_is_checked(self):
        with self.assertRaises(ValueError):
            importance_tables(self.pipeline, self.features[::-1])

    def test_feature_name_length_is_checked(self):
        self.pipeline.named_steps["preprocessing"].feature_names_out_.append("bad")
        with self.assertRaises(ValueError):
            importance_tables(self.pipeline, self.features)

    def prepare_models(self, root, second_version="fixture"):
        for scenario in ("S1", "S2"):
            run_id = f"gradient_boosting_{scenario}_common_tuned_v1"
            folder = root / run_id
            folder.mkdir()
            joblib.dump(self.pipeline, folder / "pipeline.joblib")
            metadata = {"run_id": run_id, "scenario": scenario, "mode": "tune", "split": "validation",
                        "data_version": "fixture", "preprocessing_version": "fixture" if scenario == "S1" else second_version,
                        "feature_order": self.features}
            (folder / "metadata.json").write_text(json.dumps(metadata))

    def test_export_reads_saved_model_without_training_and_never_overwrites(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.prepare_models(root)
            with patch.object(GradientBoostingRegressor, "fit", side_effect=AssertionError("Training forbidden")):
                out = generate_importance(root, root / "report")
            self.assertEqual(len(list(out.glob("*.csv"))), 4)
            self.assertEqual(len(list(out.glob("*.png"))), 1)
            self.assertTrue((out / "importance_sources.json").exists())
            with self.assertRaises(FileExistsError):
                generate_importance(root, out)

    def test_incompatible_versions_fail_before_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.prepare_models(root, second_version="new_protocol")
            with self.assertRaises(ValueError):
                generate_importance(root, root / "report")
            self.assertFalse((root / "report").exists())


if __name__ == "__main__":
    unittest.main()
