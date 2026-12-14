import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

from air_quality.features.fold_preprocessor import FoldPreprocessor
from air_quality.models.random_forest import explainability as analysis


class OneHotIntegrityModel:
    def predict(self, frame):
        indicators = frame[["station_A", "station_B"]].to_numpy()
        if not np.all(indicators.sum(axis=1) == 1):
            raise AssertionError("station one-hot group was split")
        return indicators[:, 0]


class RandomForestExplainabilityTests(unittest.TestCase):
    def setUp(self):
        self.features = ["station", "wd", "wd_missing", "PM10", "PM10_missing", "PM2.5_lag_1"]
        raw = pd.DataFrame({
            "station": ["A", "B", "A", "B", "A", "B"],
            "wd": ["N", "S", "N", "S", "N", "S"],
            "wd_missing": [0, 0, 0, 0, 0, 0],
            "PM10": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "PM10_missing": [0, 0, 0, 0, 0, 0],
            "PM2.5_lag_1": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
        })[self.features]
        self.preprocessor = FoldPreprocessor(self.features, scale=False).fit(raw)
        transformed = self.preprocessor.transform(raw)
        self.model = RandomForestRegressor(n_estimators=8, random_state=42, n_jobs=1).fit(
            transformed, np.arange(len(raw), dtype=float)
        )
        self.raw = raw
        self.transformed = transformed
        self.names = list(self.preprocessor.get_feature_names_out())
        self.groups = analysis._groups_for_preprocessor(self.preprocessor, self.features)

    def test_feature_mapping_uses_encoder_categories_and_keeps_flags_separate(self):
        mapping = analysis.grouped_feature_map(self.preprocessor, self.features)
        self.assertEqual(len(mapping), self.transformed.shape[1])
        self.assertEqual(mapping.transformed_feature.tolist(), self.names)
        station = mapping.loc[mapping.source_feature.eq("station"), "transformed_feature"].tolist()
        wind = mapping.loc[mapping.source_feature.eq("wd"), "transformed_feature"].tolist()
        self.assertEqual(station, ["station_A", "station_B"])
        self.assertEqual(wind, ["wd_N", "wd_S"])
        self.assertNotIn("wd_missing", station)
        self.assertEqual(
            mapping.loc[mapping.transformed_feature.eq("wd_missing"), "source_feature"].item(),
            "wd_missing",
        )
        self.assertEqual(set(mapping.source_feature), set(self.features))

    def test_incomplete_or_duplicate_feature_mapping_is_rejected(self):
        with self.assertRaises(ValueError):
            analysis._groups_for_preprocessor(self.preprocessor, self.features[:-1])
        with self.assertRaises(ValueError):
            analysis._groups_for_preprocessor(self.preprocessor, self.features + ["PM10"])
        original = self.preprocessor.get_feature_names_out
        with patch.object(self.preprocessor, "get_feature_names_out", return_value=np.array(["unmapped"])):
            with self.assertRaises(ValueError):
                analysis.grouped_feature_map(self.preprocessor, self.features)
        self.assertEqual(list(original()), self.names)

    def test_mdi_grouping_preserves_total_and_keeps_zero_importance_features(self):
        class FakeModel:
            feature_importances_ = np.zeros(len(self.names), dtype=float)

        model = FakeModel()
        model.feature_importances_[0] = 0.6
        model.feature_importances_[1] = 0.4
        with patch.object(RandomForestRegressor, "fit", side_effect=AssertionError("fit forbidden")):
            transformed, grouped = analysis.mdi_importance(model, self.preprocessor, self.features)
        self.assertAlmostEqual(transformed.importance.sum(), 1.0)
        self.assertAlmostEqual(grouped.importance.sum(), 1.0)
        self.assertEqual(set(grouped.feature), set(self.features))
        self.assertTrue((grouped.importance == 0).any())

    def test_permutation_is_deterministic_grouped_and_preserves_input(self):
        names = ["station_A", "station_B"]
        matrix = np.array([[1., 0.], [0., 1.]] * 10)
        original = matrix.copy()
        target = matrix[:, 0].copy()
        groups = {"station": [0, 1]}
        permutations = analysis._shared_permutations(20, 4, 42)
        first = analysis.grouped_permutation_importance(
            OneHotIntegrityModel(), matrix, target, names, groups, permutations
        )
        second = analysis.grouped_permutation_importance(
            OneHotIntegrityModel(), matrix, target, names, groups, permutations
        )
        self.assertEqual(first[0], second[0])
        pd.testing.assert_frame_equal(first[1], second[1])
        np.testing.assert_array_equal(matrix, original)
        self.assertEqual(first[1].n_columns.iloc[0], 2)

    def test_permutation_matches_independent_rmse_and_retains_negative_importance(self):
        class SignalModel:
            def predict(self, frame):
                return frame["signal"].to_numpy()

        matrix = np.column_stack([np.arange(12, dtype=float), np.zeros(12)])
        target = matrix[:, 0].copy()
        permutations = np.array([np.roll(np.arange(12), 1), np.roll(np.arange(12), 2)])
        baseline, table = analysis.grouped_permutation_importance(
            SignalModel(), matrix, target, ["signal", "noise"],
            {"signal": [0], "noise": [1]}, permutations,
        )
        independent = [
            np.sqrt(np.mean((target - matrix[p, 0]) ** 2)) - baseline
            for p in permutations
        ]
        signal = table.set_index("feature").loc["signal"]
        noise = table.set_index("feature").loc["noise"]
        np.testing.assert_allclose(
            [signal[f"repeat_{index + 1}"] for index in range(2)], independent
        )
        self.assertLess(noise.importance_mean_rmse_increase, 1e-12)
        negative = analysis.grouped_permutation_importance(
            SignalModel(), matrix[:, :1], target[::-1], ["signal"],
            {"signal": [0]}, permutations,
        )[1]
        self.assertLess(negative.importance_mean_rmse_increase.iloc[0], 0)
        self.assertEqual(analysis.common_permutation_sample().size, 2000)
        np.testing.assert_array_equal(
            analysis.common_permutation_sample(),
            np.sort(np.random.default_rng(42).choice(61823, 2000, replace=False)),
        )

    def test_permutation_invalid_groups_rejected(self):
        with self.assertRaises(ValueError):
            analysis.grouped_permutation_importance(
                self.model, self.transformed, np.arange(len(self.raw)), self.names,
                {"incomplete": [0]}, analysis._shared_permutations(len(self.raw), 2, 42),
            )

    def test_common_validation_rejects_key_and_target_mismatch(self):
        first = SimpleNamespace(
            keys=pd.DataFrame({
                "station": ["A", "B"],
                "datetime": pd.date_range("2020-01-01", periods=2, freq="h"),
            }),
            y=np.array([1.0, 2.0]),
        )
        second = SimpleNamespace(
            keys=first.keys.copy(),
            y=first.y.copy(),
        )
        analysis._verify_paired_validation(first, second)
        second.keys.loc[0, "station"] = "changed"
        with self.assertRaises(AssertionError):
            analysis._verify_paired_validation(first, second)
        second.keys = first.keys.copy()
        second.y = np.array([1.0, 99.0])
        with self.assertRaises(AssertionError):
            analysis._verify_paired_validation(first, second)

    def test_validation_source_mismatch_stops_before_loading_data(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(analysis, "load_predictor", return_value=object()), patch.object(
                analysis, "check_validation", side_effect=ValueError("validation source hash mismatch")
            ), patch.object(analysis, "load_random_forest_data") as load_data:
                with self.assertRaisesRegex(ValueError, "source hash"):
                    analysis._prepare_contexts(Path(directory), Path(directory), Path(directory))
            load_data.assert_not_called()

    def test_shap_shapes_additivity_and_group_signed_reduction(self):
        values_matrix = self.transformed.iloc[:4]
        explainer = shap.TreeExplainer(
            self.model,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
        values = analysis._shap_array(explainer, values_matrix, check_additivity=True)
        base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        np.testing.assert_allclose(
            base + values.sum(axis=1), self.model.predict(values_matrix), atol=1e-3, rtol=1e-5
        )
        transformed, grouped, row_groups = analysis.shap_grouped_tables(
            values, self.names, self.groups
        )
        self.assertEqual(values.shape, (4, len(self.names)))
        self.assertEqual(len(transformed), len(self.names))
        self.assertEqual(len(grouped), len(self.features))
        np.testing.assert_allclose(row_groups.sum(axis=1), values.sum(axis=1), atol=1e-10)

        synthetic = np.array([[2.0, -2.0, 4.0], [-3.0, 1.0, -2.0]])
        _, summary, group_values = analysis.shap_grouped_tables(
            synthetic, ["station_A", "station_B", "PM10"],
            {"station": [0, 1], "PM10": [2]},
        )
        station = summary.set_index("feature").loc["station"]
        self.assertEqual(station.mean_abs_shap, 1.0)
        self.assertEqual(station.mean_signed_shap, -1.0)
        np.testing.assert_array_equal(group_values[:, 0], [0.0, -2.0])

    def test_shap_scenario_provenance_records_dimensions_timings_and_errors(self):
        metadata = {
            "S1": {
                "matrix_shape": [300, 62],
                "pilot_seconds": 2.5,
                "analysis_seconds": 12.0,
                "max_additivity_error": 1e-11,
                "mean_absolute_additivity_error": 2e-12,
                "pilot_max_additivity_error": 3e-12,
            },
            "S2": {
                "matrix_shape": [300, 100],
                "pilot_seconds": 1.0,
                "analysis_seconds": 8.0,
                "max_additivity_error": 2e-11,
                "mean_absolute_additivity_error": 4e-12,
                "pilot_max_additivity_error": 5e-12,
            },
        }
        provenance = analysis._shap_scenario_provenance(metadata)
        self.assertEqual(provenance, metadata)

    def test_local_sample_selection_is_deterministic_and_breaks_ties_by_position(self):
        keys = pd.DataFrame({
            "datetime": pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-01"]),
            "validation_position": [3, 10, 2],
        })
        self.assertEqual(analysis._select_local_index(keys), 2)
        self.assertEqual(analysis._select_local_index(keys), 2)

    def test_existing_output_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "existing"
            destination.mkdir()
            marker = destination / "keep.txt"
            marker.write_text("unchanged", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                analysis._publish_analysis(destination, lambda staging: marker.write_text("bad"))
            self.assertEqual(marker.read_text(encoding="utf-8"), "unchanged")

    def test_importance_and_permutation_do_not_fit_models(self):
        permutations = analysis._shared_permutations(len(self.raw), 2, 42)
        with patch.object(RandomForestRegressor, "fit", side_effect=AssertionError("fit forbidden")):
            analysis.mdi_importance(self.model, self.preprocessor, self.features)
            analysis.grouped_permutation_importance(
                self.model, self.transformed, np.arange(len(self.raw)), self.names,
                self.groups, permutations,
            )


if __name__ == "__main__":
    unittest.main()
