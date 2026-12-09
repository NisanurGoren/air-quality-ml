import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.inspection import permutation_importance
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from air_quality.models.xgboost.feature_importance import (
    compute_gain_importance,
    compute_permutation_importance,
    plot_gain_importance,
    plot_permutation_importance,
)
from air_quality.models.xgboost.model import build_model
from air_quality.models.xgboost.visualization import save_figure


class XGBoostFeatureImportanceTests(unittest.TestCase):
    def setUp(self):
        x = np.tile(np.arange(12, dtype=float), 2)
        self.X = pd.DataFrame({"z_signal": x, "a_unused": np.zeros_like(x), "b_unused": 1.0})
        self.y = 5 * x
        self.model_options = {
            "n_estimators": 8, "max_depth": 2, "subsample": 1, "colsample_bytree": 1,
        }

    def fit_model(self, X=None, y=None):
        return build_model(**self.model_options).fit(
            self.X if X is None else X, self.y if y is None else y
        )

    def fit_pipeline(self, X):
        return make_pipeline(
            ColumnTransformer([
                ("station", OneHotEncoder(sparse_output=False), ["station"]),
                ("measurements", "passthrough", ["z_signal"]),
            ]),
            build_model(**self.model_options),
        ).fit(X, self.y)

    def test_named_booster_gain_and_unused_features(self):
        model = self.fit_model()
        frame = compute_gain_importance(model)
        self.assertEqual(frame["feature"].tolist(), list(self.X.columns))
        expected = model.get_booster().get_score(importance_type="gain")
        self.assertGreater(expected["z_signal"], 0)
        np.testing.assert_array_equal(frame["gain"], [expected["z_signal"], 0, 0])
        np.testing.assert_array_equal(frame["normalized_gain"], [1, 0, 0])

    def test_anonymous_booster_keys_map_to_training_positions(self):
        X = self.X[["a_unused", "z_signal", "b_unused"]]
        model = self.fit_model(X.to_numpy())
        with self.assertRaisesRegex(ValueError, "isimleri bilinmiyor"):
            compute_gain_importance(model)
        frame = compute_gain_importance(model, feature_names=list(X.columns))
        score = model.get_booster().get_score(importance_type="gain")["f1"]
        self.assertEqual(frame["feature"].tolist(), ["z_signal", "a_unused", "b_unused"])
        self.assertEqual(frame.iloc[0]["gain"], score)

    def test_gain_normalization_matches_booster_for_multiple_used_features(self):
        X = pd.DataFrame({
            "x": np.tile(np.arange(8), 8),
            "z": np.repeat(np.arange(8), 8),
        })
        model = self.fit_model(X, X["x"] + 2 * X["z"])
        frame = compute_gain_importance(model)
        self.assertTrue((frame["gain"] > 0).all())
        self.assertTrue(frame["gain"].is_monotonic_decreasing)
        np.testing.assert_allclose(frame["normalized_gain"], frame["gain"] / frame["gain"].sum())

    def test_zero_gain_and_ties_preserve_training_order(self):
        frame = compute_gain_importance(self.fit_model(y=np.ones_like(self.y)))
        self.assertEqual(frame["feature"].tolist(), list(self.X.columns))
        self.assertTrue((frame[["gain", "normalized_gain"]] == 0).all().all())

    def test_invalid_feature_names_and_unfitted_estimators_are_rejected(self):
        for estimator in (build_model(), make_pipeline(OneHotEncoder(), build_model())):
            with self.subTest(estimator=type(estimator)):
                with self.assertRaises(NotFittedError):
                    compute_gain_importance(estimator)
                with self.assertRaises(NotFittedError):
                    compute_permutation_importance(estimator, self.X, self.y)
        model = self.fit_model()
        for names in (
            ["z_signal"], ["z_signal", "z_signal", "b_unused"], list(reversed(self.X.columns)),
        ):
            with self.subTest(names=names), self.assertRaises(ValueError):
                compute_gain_importance(model, feature_names=names)
        with self.assertRaisesRegex(ValueError, "sırası"):
            compute_permutation_importance(model, self.X.iloc[:, ::-1], self.y)
        with self.assertRaisesRegex(ValueError, "özellik sayısı"):
            compute_permutation_importance(model, self.X.iloc[:, :2], self.y)

    def test_pipeline_keeps_transformed_and_raw_feature_spaces_distinct_without_refit(self):
        X = self.X[["z_signal"]].assign(station=["A", "B"] * 12)
        pipeline = self.fit_pipeline(X)
        transformer, model = pipeline.steps[0][1], pipeline.steps[-1][1]
        raw_model = model.get_booster().save_raw()
        categories = transformer.named_transformers_["station"].categories_[0].copy()
        original_X, original_y = X.copy(), self.y.copy()
        with (
            patch.object(ColumnTransformer, "fit", side_effect=AssertionError("unexpected fit")),
            patch.object(ColumnTransformer, "fit_transform", side_effect=AssertionError("unexpected fit")),
        ):
            gain = compute_gain_importance(pipeline)
            permutation = compute_permutation_importance(pipeline, X, self.y, n_repeats=2)
        self.assertEqual(
            set(gain["feature"]), {"station__station_A", "station__station_B", "measurements__z_signal"},
        )
        self.assertEqual(set(permutation.importance["feature"]), {"z_signal", "station"})
        self.assertEqual(raw_model, model.get_booster().save_raw())
        np.testing.assert_array_equal(categories, transformer.named_transformers_["station"].categories_[0])
        pd.testing.assert_frame_equal(X, original_X)
        np.testing.assert_array_equal(self.y, original_y)

    def test_permutation_scores_report_positive_rmse_increase_and_negative_values(self):
        model = self.fit_model()
        result = compute_permutation_importance(model, self.X, self.y, n_repeats=3)
        reference = permutation_importance(
            model, self.X, self.y, scoring="neg_root_mean_squared_error", n_repeats=3, random_state=42
        )
        frame = result.importance.set_index("feature").loc[self.X.columns]
        np.testing.assert_allclose(frame["importance_mean"], reference.importances_mean)
        np.testing.assert_allclose(frame["importance_std"], reference.importances_std)
        self.assertAlmostEqual(result.baseline_rmse, root_mean_squared_error(self.y, model.predict(self.X)))
        self.assertGreater(frame.loc["z_signal", "importance_mean"], 0)
        negative = compute_permutation_importance(
            model, self.X, -model.predict(self.X), n_repeats=3
        ).importance.set_index("feature")
        self.assertLess(negative.loc["z_signal", "importance_mean"], 0)

    def test_sampling_repeats_and_baseline_is_computed_on_same_rows(self):
        model = self.fit_model(self.X.to_numpy())
        options = {
            "feature_names": list(self.X.columns), "sample_size": 8,
            "n_repeats": 2, "random_state": 17,
        }
        first = compute_permutation_importance(model, self.X.to_numpy(), self.y, **options)
        second = compute_permutation_importance(model, self.X.to_numpy(), self.y, **options)
        pd.testing.assert_frame_equal(first.importance, second.importance)
        self.assertEqual(first[1:], second[1:])
        self.assertEqual(
            (first.n_samples, first.sampling_method, first.random_state, first.n_repeats, first.split),
            (8, "random_without_replacement", 17, 2, "validation"),
        )
        rows = np.sort(np.random.default_rng(17).choice(len(self.y), size=8, replace=False))
        self.assertAlmostEqual(
            first.baseline_rmse,
            root_mean_squared_error(self.y[rows], model.predict(self.X.to_numpy()[rows])),
        )
        full = compute_permutation_importance(model, self.X.to_numpy(), self.y,
                                              feature_names=list(self.X.columns), n_repeats=2)
        self.assertEqual((full.n_samples, full.sampling_method), (24, "all"))

    def test_permutation_rejects_test_metadata_and_invalid_samples(self):
        model = self.fit_model(self.X.to_numpy())
        for options, message in (
            ({"split": "test"}, "validation"),
            ({"feature_names": ["datetime", "station", "value"]}, "Metadata"),
            ({"sample_size": 25}, "sample_size"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                kwargs = {"feature_names": list(self.X.columns), **options}
                compute_permutation_importance(model, self.X.to_numpy(), self.y, **kwargs)

    def test_graphs_top_n_order_signed_bars_and_png_storage(self):
        gain = pd.DataFrame({
            "feature": ["a", "b"], "gain": [2.0, 6.0], "normalized_gain": [0.25, 0.75],
        })
        permutation = pd.DataFrame({
            "feature": ["a", "b"], "importance_mean": [-1.0, 2.0], "importance_std": [0.1, 0.2],
        })
        gain_fig = plot_gain_importance(gain, top_n=1, normalized=True)
        bars = gain_fig.axes[0].containers[0]
        self.assertEqual([bar.get_width() for bar in bars], [0.75])
        self.assertIn("Normalize", gain_fig.axes[0].get_xlabel())
        permutation_fig = plot_permutation_importance(permutation)
        ax = permutation_fig.axes[0]
        self.assertEqual([label.get_text() for label in ax.get_yticklabels()], ["b", "a"])
        self.assertTrue(ax.yaxis_inverted())
        bars = ax.containers[-1]
        self.assertEqual([bar.get_width() for bar in bars], [2.0, -1.0])
        self.assertIsNotNone(bars.errorbar)
        self.assertIn("RMSE artışı (µg/m³)", ax.get_xlabel())
        with TemporaryDirectory() as directory:
            for figure, scenario, name in (
                (gain_fig, "S1", "feature_importance"),
                (permutation_fig, "S2", "permutation_importance"),
            ):
                options = {
                    "run_id": f"xgboost_{scenario}_v1", "scenario": scenario,
                    "split": "validation", "plot_type": name, "output_dir": directory,
                }
                path = save_figure(figure, **options)
                original = path.read_bytes()
                self.assertTrue(original.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertEqual(path, Path(directory) / f"xgboost_{scenario}_v1_validation_{name}.png")
                with self.assertRaises(FileExistsError):
                    save_figure(plot_gain_importance(gain), **options)
                self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
