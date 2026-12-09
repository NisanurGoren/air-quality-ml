import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from air_quality.models.xgboost.model import build_model
from air_quality.models.xgboost.shap_analysis import (
    compute_shap_analysis,
    plot_shap_bar,
    plot_shap_summary,
    plot_shap_waterfall,
)
from air_quality.models.xgboost.visualization import save_figure


class XGBoostShapAnalysisTests(unittest.TestCase):
    def setUp(self):
        signal = np.arange(24, dtype=float)
        self.train = pd.DataFrame({"measurement": signal, "unused": 0.0})
        self.validation = self.train.iloc[::-1].copy()
        self.validation.index = [25] * len(self.validation)
        self.target = 4 * signal - 40
        self.options = {
            "n_estimators": 12, "max_depth": 2, "subsample": 1, "colsample_bytree": 1,
        }

    def fit(self, X=None):
        return build_model(**self.options).fit(self.train if X is None else X, self.target)

    def assert_additivity(self, result):
        np.testing.assert_allclose(
            result.base_values + result.shap_values.sum(axis=1),
            result.predictions, atol=1e-3, rtol=1e-5,
        )
        self.assertTrue(result.additivity_passed)
        self.assertLess(result.max_additivity_error, 1e-3)

    def test_raw_regression_explanation_preserves_signed_values_and_feature_order(self):
        model = self.fit()
        result = compute_shap_analysis(model, self.validation)
        self.assertEqual(result.feature_names, ("measurement", "unused"))
        self.assertEqual(result.shap_values.shape, (24, 2))
        self.assertEqual(result.base_values.shape, (24,))
        np.testing.assert_array_equal(result.feature_values, self.validation.to_numpy())
        np.testing.assert_array_equal(result.predictions, model.predict(self.validation))
        self.assertLess(result.predictions.min(), 0)
        self.assertTrue((result.shap_values[:, 0] > 0).any())
        self.assertTrue((result.shap_values[:, 0] < 0).any())
        np.testing.assert_array_equal(result.shap_values[:, 1], np.zeros(24))
        np.testing.assert_allclose(
            result.importance["mean_abs_shap"], np.abs(result.shap_values).mean(axis=0)
        )
        self.assertEqual(result.importance["feature"].tolist(), ["measurement", "unused"])
        self.assertEqual(result.feature_perturbation, "tree_path_dependent")
        self.assertEqual(result.background_n_samples, 0)
        self.assertEqual((result.n_samples, result.split, result.sampling_method),
                         (24, "validation", "all"))
        self.assert_additivity(result)

    def test_pipeline_uses_fitted_transform_and_matches_model_without_refitting(self):
        train = self.train.assign(station=["A", "B"] * 12)
        validation = self.validation.assign(station=["B", "A"] * 12)
        transformer = ColumnTransformer([
            ("station", OneHotEncoder(), ["station"]),
            ("measurement", "passthrough", ["measurement"]),
        ], sparse_threshold=1.0)
        model = build_model(**self.options)
        pipeline = make_pipeline(transformer, model).fit(train, self.target)
        raw_model = model.get_booster().save_raw()
        original = validation.copy(deep=True)
        categories = transformer.named_transformers_["station"].categories_[0].copy()
        with (
            patch.object(ColumnTransformer, "fit", side_effect=AssertionError("unexpected fit")),
            patch.object(ColumnTransformer, "fit_transform", side_effect=AssertionError("unexpected fit")),
        ):
            result = compute_shap_analysis(pipeline, validation, sample_size=8)
        self.assertEqual(result.feature_names, (
            "station__station_A", "station__station_B", "measurement__measurement",
        ))
        sample = validation.iloc[result.row_positions]
        self.assertTrue(np.isnan(result.feature_values[:, :2]).any())
        np.testing.assert_array_equal(result.predictions, pipeline.predict(sample))
        np.testing.assert_array_equal(result.predictions, model.predict(transformer.transform(sample)))
        np.testing.assert_array_equal(categories, transformer.named_transformers_["station"].categories_[0])
        self.assertEqual(raw_model, model.get_booster().save_raw())
        pd.testing.assert_frame_equal(original, validation)
        self.assert_additivity(result)

    def test_sampling_is_reproducible_and_preserves_original_positions(self):
        model = self.fit()
        validation = pd.concat([self.validation] * 23)
        first = compute_shap_analysis(model, validation)
        second = compute_shap_analysis(model, validation, random_state=42)
        expected = np.sort(np.random.default_rng(42).choice(len(validation), size=500, replace=False))
        np.testing.assert_array_equal(first.row_positions, expected)
        np.testing.assert_array_equal(first.row_positions, second.row_positions)
        np.testing.assert_array_equal(first.shap_values, second.shap_values)
        np.testing.assert_array_equal(first.feature_values, validation.iloc[expected].to_numpy())
        self.assertEqual((first.n_samples, first.random_state, first.sampling_method),
                         (500, 42, "random_without_replacement"))

    def test_explicit_training_background_switches_method(self):
        model = self.fit()
        for source in (None, "validation", "test"):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "train"):
                compute_shap_analysis(model, self.validation, background=self.train, background_split=source)
        result = compute_shap_analysis(
            model, self.validation, sample_size=6,
            background=pd.concat([self.train] * 5), background_split="train",
        )
        self.assertEqual(result.feature_perturbation, "interventional")
        self.assertEqual(result.background_n_samples, 100)
        self.assert_additivity(result)

    def test_invalid_models_splits_feature_counts_and_names_are_rejected(self):
        for estimator in (build_model(), make_pipeline(OneHotEncoder(), build_model())):
            with self.assertRaises(NotFittedError):
                compute_shap_analysis(estimator, self.validation)
        model = self.fit()
        with self.assertRaisesRegex(ValueError, "validation"):
            compute_shap_analysis(model, self.validation, split="test")
        with self.assertRaisesRegex(ValueError, "özellik sayısı"):
            compute_shap_analysis(model, self.validation.iloc[:, :1])
        with self.assertRaisesRegex(ValueError, "sırası"):
            compute_shap_analysis(model, self.validation.iloc[:, ::-1])
        with self.assertRaisesRegex(ValueError, "benzersiz"):
            compute_shap_analysis(model, self.validation, feature_names=["measurement"] * 2)

    def test_anonymous_model_requires_reliable_feature_names(self):
        model = self.fit(self.train.to_numpy())
        X = self.validation.to_numpy()
        with self.assertRaisesRegex(ValueError, "isimleri bilinmiyor"):
            compute_shap_analysis(model, X)
        result = compute_shap_analysis(model, X, feature_names=["measurement", "unused"])
        self.assertEqual(result.feature_names, ("measurement", "unused"))
        self.assert_additivity(result)

    def test_additivity_mismatch_and_nonfinite_values_are_rejected(self):
        model = self.fit()
        X = self.validation.iloc[:3]
        with patch.object(shap, "TreeExplainer") as factory:
            explainer = factory.return_value
            explainer.expected_value = 100.0
            explainer.shap_values.return_value = np.zeros((3, 2))
            with self.assertRaisesRegex(ValueError, "additivity"):
                compute_shap_analysis(model, X)
            explainer.shap_values.return_value[0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "sonlu"):
                compute_shap_analysis(model, X)
        with self.assertRaisesRegex(ValueError, "sonsuz"):
            compute_shap_analysis(model, X.assign(measurement=np.inf))

    def test_plots_preserve_sign_sum_and_original_row_identity(self):
        result = compute_shap_analysis(self.fit(), self.validation)
        summary = plot_shap_summary(result, top_n=1).axes[0]
        self.assertEqual([label.get_text() for label in summary.get_yticklabels()], ["measurement"])
        np.testing.assert_array_equal(summary.collections[0].get_offsets()[:, 0], result.shap_values[:, 0])
        bar = plot_shap_bar(result, top_n=1).axes[0]
        self.assertTrue(bar.yaxis_inverted())
        self.assertAlmostEqual(bar.patches[0].get_width(), result.importance.iloc[0]["mean_abs_shap"])
        with self.assertRaisesRegex(ValueError, "örneklemde"):
            plot_shap_waterfall(result, row_position=99)
        for position in (0, 23):
            waterfall = plot_shap_waterfall(result, row_position=position, top_n=1).axes[0]
            self.assertIn("Diğer özellikler", waterfall.get_yticklabels()[1].get_text())
            amounts = [item.get_width() for item in waterfall.patches]
            self.assertAlmostEqual(amounts[0], result.shap_values[position, 0])
            self.assertAlmostEqual(sum(amounts) + result.base_values[position],
                                   result.predictions[position], places=4)

    def test_png_names_overwrite_protection_and_figure_cleanup(self):
        result = compute_shap_analysis(self.fit(), self.validation)
        existing_figures = plt.get_fignums()
        backend = matplotlib.get_backend()
        with TemporaryDirectory() as directory:
            for kind, figure, scenario, variant in (
                ("shap_summary", plot_shap_summary(result), "S1", None),
                ("shap_bar", plot_shap_bar(result), "S2", None),
                ("shap_waterfall", plot_shap_waterfall(result, row_position=2), "S2", "row_2"),
            ):
                options = {
                    "run_id": f"xgboost_{scenario}_v1", "scenario": scenario, "split": "validation",
                    "plot_type": kind, "variant": variant, "output_dir": directory,
                }
                path = save_figure(figure, **options)
                qualifier = f"__{variant}" if variant else ""
                self.assertEqual(path, Path(directory) / f"xgboost_{scenario}_v1_validation_{kind}{qualifier}.png")
                with Image.open(path) as png:
                    self.assertEqual(png.format, "PNG")
                    self.assertAlmostEqual(png.info["dpi"][0], 300, places=1)
                self.assertFalse(figure.axes)
                original = path.read_bytes()
                with self.assertRaises(FileExistsError):
                    save_figure(plot_shap_bar(result), **options)
                self.assertEqual(path.read_bytes(), original)
        self.assertEqual(plt.get_fignums(), existing_figures)
        self.assertEqual(matplotlib.get_backend(), backend)


if __name__ == "__main__":
    unittest.main()
