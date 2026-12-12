import hashlib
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
from air_quality.models.gradient_boosting.model import build_model
from air_quality.models.gradient_boosting.permutation_importance import generate_report, grouped_permutation


class LinearModel:
    def predict(self, frame):
        return frame["signal"].to_numpy()


class OneHotModel:
    def predict(self, frame):
        if not np.array_equal((frame["A"] + frame["B"]).to_numpy(), np.ones(len(frame))):
            raise AssertionError("One-hot group was broken")
        return frame["A"].to_numpy()


class PermutationTests(unittest.TestCase):
    def test_signal_noise_repeatability_and_input_preservation(self):
        matrix = np.column_stack([np.arange(20, dtype=float), np.zeros(20)])
        original = matrix.copy()
        kwargs = {"n_repeats": 3, "random_state": 42}
        a, table = grouped_permutation(LinearModel(), matrix, matrix[:, 0], ["signal", "noise"],
                                       {"signal": [0], "noise": [1]}, **kwargs)
        b, repeated = grouped_permutation(LinearModel(), matrix, matrix[:, 0], ["signal", "noise"],
                                          {"signal": [0], "noise": [1]}, **kwargs)
        self.assertEqual(a, 0.)
        self.assertEqual(a, b)
        pd.testing.assert_frame_equal(table, repeated)
        np.testing.assert_array_equal(matrix, original)
        by_feature = table.set_index("feature")
        self.assertGreater(by_feature.loc["signal", "importance_mean_rmse_increase"], 0.)
        self.assertEqual(by_feature.loc["noise", "importance_mean_rmse_increase"], 0.)

    def test_one_hot_columns_are_permuted_together(self):
        matrix = np.array([[1., 0.], [0., 1.]] * 10)
        baseline, table = grouped_permutation(OneHotModel(), matrix, matrix[:, 0], ["A", "B"],
                                              {"station": [0, 1]}, n_repeats=3)
        self.assertEqual(baseline, 0.)
        self.assertEqual(table.n_columns.iloc[0], 2)

    def test_negative_importance_is_not_discarded(self):
        matrix = np.arange(20, dtype=float).reshape(-1, 1)
        _, table = grouped_permutation(LinearModel(), matrix, matrix[::-1, 0], ["signal"],
                                       {"signal": [0]}, n_repeats=5)
        self.assertLess(table.importance_mean_rmse_increase.iloc[0], 0.)

    def test_invalid_inputs_and_overlapping_groups_are_rejected(self):
        for groups in ({"x": [0, 0]}, {}, {"x": [1]}):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                grouped_permutation(LinearModel(), np.ones((4, 1)), np.ones(4), ["signal"], groups)
        with self.assertRaises(ValueError):
            grouped_permutation(LinearModel(), np.ones((4, 1)), np.ones(4), ["signal"], {"x": [0]}, n_repeats=0)

    def test_export_uses_only_transform_predict_and_retains_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            X = pd.DataFrame({"TEMP": np.arange(1, 41, dtype=float),
                              "station": ["A", "B"] * 20, "wd": ["N", "S"] * 20})
            y = X.TEMP.to_numpy() * 2
            keys = pd.DataFrame({"station": X.station,
                                 "datetime": pd.date_range("2020-01-01", periods=40, freq="h")})
            pipeline = Pipeline([("preprocessing", CommonFoldPreprocessor(list(X.columns))),
                                 ("model", build_model(n_estimators=3))]).fit(X, y)
            for scenario in ("S1", "S2"):
                filenames = ["tuning_contract_manifest.json", "split_manifest.csv", "keys_val.parquet",
                             "y_val.parquet", f"{scenario}_X_val_raw_pretransform.parquet"]
                for name in filenames:
                    (data / name).write_bytes(b"fixture")
                run_id = f"gradient_boosting_{scenario}_common_tuned_v1"
                folder = root / run_id
                folder.mkdir()
                joblib.dump(pipeline, folder / "pipeline.joblib")
                metadata = {"run_id": run_id, "scenario": scenario, "mode": "tune", "split": "validation",
                            "data_version": "fixture", "preprocessing_version": "fixture",
                            "negative_prediction_policy": "np.clip(y_pred, 0.0, None)",
                            "feature_order": list(X.columns),
                            "input_sha256": {name: hashlib.sha256(b"fixture").hexdigest() for name in filenames}}
                (folder / "metadata.json").write_text(json.dumps(metadata))
            with patch("air_quality.models.gradient_boosting.permutation_importance.load_split",
                       return_value=(X, y, keys, {"data_version": "fixture"})), patch.object(
                    GradientBoostingRegressor, "fit", side_effect=AssertionError("Training forbidden")):
                out = generate_report(data_dir=data, artifacts_dir=root, output_dir=root / "report",
                                      sample_size=20, n_repeats=2)
            self.assertEqual(len(list(out.iterdir())), 5)
            self.assertEqual(len(pd.read_csv(out / "sample_keys.csv")), 20)
            meta = json.loads((out / "permutation_sources.json").read_text())
            self.assertEqual(meta["sample_size"], 20)
            self.assertEqual(meta["split"], "validation")
            with self.assertRaises(FileExistsError):
                generate_report(output_dir=out)


if __name__ == "__main__":
    unittest.main()
