import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.preprocessing import StandardScaler

from air_quality.models.xgboost.data_integration import DATA_VERSION, LoadedSplit, load_split
from air_quality.models.xgboost.exports import save_evaluation_outputs
from air_quality.models.xgboost.model import build_model
from air_quality.models.xgboost.optimization import DEFAULT_PARAM_DISTRIBUTIONS
from air_quality.models.xgboost.run_real_data import main, run_training


class XGBoostRealDataRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.artifacts = self.root / "artifacts"
        self.results = self.root / "results"
        hours = pd.date_range("2026-01-01", periods=16, freq="h")
        manifest = pd.DataFrame({"datetime": hours[:12], "split": "train"})
        source_hashes = {"tuning_contract_manifest.json": "contract", "split_manifest.csv": "hours"}
        self.train = LoadedSplit(
            pd.DataFrame({"value": np.arange(12, dtype=float)}),
            np.arange(1, 13, dtype=float),
            pd.DataFrame({"station": "A", "datetime": hours[:12], "split": "train"}),
            "S1", "train", DATA_VERSION, ("value",), ("value",), "clip_zero",
            manifest, {**source_hashes, "keys_train.parquet": "train-keys"}, True, True,
        )
        self.validation = replace(
            self.train, split="validation", y=np.array([1.0, 2.0, 4.0, 5.0]),
            X=pd.DataFrame({"value": [20.0, 21.0, 22.0, 23.0]}),
            metadata=pd.DataFrame({"station": "A", "datetime": hours[12:], "split": "validation"}),
            source_sha256={**source_hashes, "keys_val.parquet": "validation-keys"},
        )
        loader = patch(
            "air_quality.models.xgboost.run_real_data.load_split", side_effect=self.load_fixture,
        )
        self.loader = loader.start()
        self.addCleanup(loader.stop)

    def load_fixture(self, scenario, split, *, directory):
        self.assertEqual(scenario, "S1")
        self.assertIn(split, ("train", "validation"))
        return self.train if split == "train" else self.validation

    def run_baseline(self, **overrides):
        options = {
            "preprocessor": StandardScaler(), "preprocessing_version": "synthetic-v1",
            "run_id": "xgboost_S1_synthetic", "artifacts_dir": self.artifacts,
            "output_dir": self.results, "model_params": {"n_estimators": 1, "learning_rate": 0},
        }
        with patch(
            "air_quality.models.xgboost.pipeline.build_model",
            side_effect=lambda **params: build_model(**params).set_params(base_score=-4),
        ):
            return run_training("S1", "baseline", **(options | overrides))

    def test_cli_check_does_not_fit_write_or_open_test_split(self):
        with (
            patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError("fit")),
            patch("pandas.read_parquet", side_effect=AssertionError("test parquet")),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            main(["--scenario", "S1", "--data-dir", str(self.root)])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["train_shape"], [12, 1])
        self.assertEqual(payload["validation_shape"], [4, 1])
        self.assertEqual(payload["prediction_policy"], "clip_zero")
        self.assertEqual(payload["cv_folds"], [
            {"train_rows": 3, "validation_rows": 3},
            {"train_rows": 6, "validation_rows": 3},
            {"train_rows": 9, "validation_rows": 3},
        ])
        self.assertEqual(payload["input_sha256"]["validation"]["keys_val.parquet"], "validation-keys")
        self.assertEqual([call.args[1] for call in self.loader.call_args_list], ["train", "validation"])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cli_rejects_bad_arguments_and_training_without_run_id(self):
        for args, message in (
            (["--scenario", "S3"], "invalid choice"),
            (["--scenario", "S1", "--mode", "test"], "invalid choice"),
            (["--scenario", "S1", "--n-splits", "1"], "n_splits"),
            (["--scenario", "S1", "--n-jobs", "0"], "n_jobs"),
            (["--scenario", "S1", "--run-id", "xgboost_S2_invalid"], "scenario"),
            (["--scenario", "S1", "--mode", "baseline"], "--run-id zorunlu"),
            (["--scenario", "S1", "--mode", "tune"], "--run-id zorunlu"),
            (["--scenario", "S1", "--class-policy", "unknown"], "invalid choice"),
            (["--scenario", "S1", "--rolling-min-periods", "25"], "invalid choice"),
        ):
            with self.subTest(args=args), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    main(args)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
        self.loader.assert_not_called()

    def test_cli_passes_evaluation_policies(self):
        with patch("air_quality.models.xgboost.run_real_data.run_training") as train:
            main([
                "--scenario", "S1", "--mode", "baseline", "--run-id", "xgboost_S1_cli",
                "--class-policy", "shared_upper_inclusive", "--rolling-min-periods", "18",
            ])
        self.assertEqual(train.call_args.kwargs["class_policy"], "shared_upper_inclusive")
        self.assertEqual(train.call_args.kwargs["rolling_min_periods"], 18)

    def test_evaluation_policies_do_not_change_tuning_or_hourly_regression(self):
        hours = pd.date_range(self.validation.metadata.datetime.iloc[0], periods=24, freq="h")
        self.validation = replace(
            self.validation, y=np.full(24, 9.05), X=pd.DataFrame({"value": np.arange(24.0)}),
            metadata=pd.DataFrame({"station": "A", "datetime": hours, "split": "validation"}),
        )
        outputs = []
        for name, class_policy, minimum in (
            ("legacy", "truncate_to_one_decimal", 24), ("shared", "shared_upper_inclusive", 18),
        ):
            run_id = f"xgboost_S1_{name}"
            progress = []
            result = run_training(
                "S1", "tune", preprocessor=StandardScaler(), preprocessing_version="synthetic-v1",
                run_id=run_id, artifacts_dir=self.artifacts, output_dir=self.results,
                param_distributions={"n_estimators": [2, 3]}, n_iter=2, n_splits=2,
                class_policy=class_policy, rolling_min_periods=minimum, progress=progress.append,
            )
            metrics = json.loads((self.results / "metrics" / f"{run_id}_validation.json").read_text("utf-8"))
            artifact = json.loads((self.artifacts / run_id / "metadata.json").read_text("utf-8"))
            self.assertEqual(metrics["policies"]["class_conversion"], class_policy)
            self.assertEqual(metrics["rolling_24h"]["valid_windows"], 25 - minimum)
            self.assertEqual(metrics["rolling_24h"]["min_periods"], minimum)
            self.assertEqual(artifact["experiment"]["rolling_min_periods"], minimum)
            self.assertEqual(artifact["experiment"]["class_conversion_policy"], class_policy)
            self.assertTrue(artifact["experiment"]["class_metrics_provisional"])
            self.assertTrue(any(class_policy in message for message in progress))
            self.assertTrue(any(f"{minimum}/24" in message for message in progress))
            outputs.append((result, artifact, metrics))
        (legacy, legacy_artifact, legacy_metrics), (shared, shared_artifact, shared_metrics) = outputs
        self.assertEqual(legacy_artifact["model_parameters"], shared_artifact["model_parameters"])
        self.assertEqual(legacy.best_params, shared.best_params)
        self.assertEqual(legacy.best_cv_rmse, shared.best_cv_rmse)
        np.testing.assert_array_equal(legacy.cv_results["mean_test_score"], shared.cv_results["mean_test_score"])
        np.testing.assert_array_equal(legacy.raw_predictions, shared.raw_predictions)
        np.testing.assert_array_equal(legacy.evaluation_predictions, shared.evaluation_predictions)
        self.assertEqual(legacy.regression_metrics, shared.regression_metrics)
        self.assertNotEqual(legacy_metrics["air_quality_metrics"]["confusion_matrix"],
                            shared_metrics["air_quality_metrics"]["confusion_matrix"])

    def test_missing_pyarrow_has_an_actionable_error(self):
        with patch(
            "air_quality.models.xgboost.data_integration.import_module",
            side_effect=ModuleNotFoundError("pyarrow"),
        ):
            with self.assertRaisesRegex(ImportError, "etkin Python ortamında PyArrow"):
                load_split("S1", "train", directory=self.root)

    def test_noninteger_training_options_fail_before_loading(self):
        for params in ({"n_iter": 1.5}, {"n_splits": True}, {"random_state": "42"},
                       {"n_jobs": False}, {"verbose": None}):
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, "tam sayı"):
                self.run_baseline(**params)
        self.loader.assert_not_called()

    def test_baseline_outputs_clipped_metrics_raw_diagnostics_and_metadata(self):
        result = self.run_baseline()
        run_id = "xgboost_S1_synthetic"
        run_dir = self.artifacts / run_id
        shared = pd.read_csv(self.results / "predictions" / f"{run_id}_validation.csv")
        raw = pd.read_csv(self.results / "predictions" / f"{run_id}_validation_raw.csv")
        metrics = json.loads((self.results / "metrics" / f"{run_id}_validation.json").read_text("utf-8"))
        metadata = json.loads((run_dir / "metadata.json").read_text("utf-8"))
        self.assertEqual(list(shared), ["station", "timestamp", "y_true", "y_pred", "level_true", "level_pred"])
        self.assertEqual(list(raw), ["station", "timestamp", "y_pred_raw"])
        pd.testing.assert_frame_equal(shared[["station", "timestamp"]], raw[["station", "timestamp"]])
        np.testing.assert_array_equal(raw["y_pred_raw"], [-4] * 4)
        np.testing.assert_array_equal(shared["y_pred"], [0] * 4)
        np.testing.assert_array_equal(result.raw_predictions, raw["y_pred_raw"])
        self.assertAlmostEqual(metrics["regression_metrics"]["rmse"], np.sqrt(11.5))
        self.assertEqual(metrics["regression_metrics"]["mae"], 3)
        self.assertEqual(metrics["regression_metrics"]["mse"], 11.5)
        self.assertAlmostEqual(metrics["regression_metrics"]["r2"], -3.6)
        self.assertEqual(metrics["air_quality_metrics"]["accuracy"], 1)
        self.assertEqual(metrics["prediction_policy"], "clip_zero")
        self.assertEqual(metrics["policies"]["negative_predictions"], "clip_zero_before_evaluation")
        self.assertIsNone(metrics["rolling_24h"])
        self.assertIn("ertelendi", metrics["experiment"]["rolling_24h_status"])
        self.assertIsNone(metrics["best_cv_rmse"])
        self.assertFalse((run_dir / "cv_results.csv").exists())
        self.assertEqual(metadata["model_parameters"]["missing"], {"nonfinite_float": "NaN"})
        self.assertIsNotNone(metadata["dependency_versions"]["python"])
        self.assertEqual(metadata["experiment"]["contract_id"], list(self.train.contract_id))
        self.assertEqual(metadata["experiment"]["raw_feature_names"], ["value"])
        self.assertEqual(metadata["experiment"]["transformed_feature_names"], ["value"])
        self.assertEqual(metadata["experiment"]["preprocessing_version"], "synthetic-v1")
        self.assertIn("StandardScaler", metadata["experiment"]["preprocessor_class"])

        code = (
            "import json,sys,pandas as pd; "
            "from air_quality.models.xgboost.exports import load_model_artifact; "
            "p=load_model_artifact(sys.argv[1],artifacts_dir=sys.argv[2]); "
            "print(json.dumps(p.predict(pd.DataFrame({'value':[20.,21.,22.,23.]})).tolist()))"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code, run_id, str(self.artifacts)],
            check=True, capture_output=True, text=True,
        )
        np.testing.assert_array_equal(json.loads(completed.stdout), result.raw_predictions)

    def test_tuning_saves_cv_results_and_reports_refit_separately(self):
        result = run_training(
            "S1", "tune", preprocessor=StandardScaler(), preprocessing_version="synthetic-v1",
            run_id="xgboost_S1_synthetic_tune", artifacts_dir=self.artifacts, output_dir=self.results,
            param_distributions={
                "n_estimators": [2, 3], "max_depth": np.array([2]), "learning_rate": (0.1,),
            },
            n_iter=2, n_splits=2,
        )
        folder = self.artifacts / "xgboost_S1_synthetic_tune"
        table = pd.read_csv(folder / "cv_results.csv")
        metadata = json.loads((folder / "metadata.json").read_text("utf-8"))["experiment"]
        self.assertEqual(len(table), 2)
        self.assertAlmostEqual(-table["mean_test_score"].max(), result.best_cv_rmse)
        self.assertEqual(metadata["best_params"], result.best_params)
        self.assertEqual(metadata["search_settings"]["param_distributions"], {
            "n_estimators": [2, 3], "max_depth": [2], "learning_rate": [0.1],
        })
        self.assertEqual(metadata["training_seconds"], result.training_seconds)
        self.assertEqual(metadata["optimization_seconds"], result.optimization_seconds)
        self.assertTrue(metadata["optimization_includes_refit"])
        self.assertGreaterEqual(result.optimization_seconds, result.training_seconds)

    def test_distribution_is_rejected_before_loading_data_or_fitting(self):
        with patch.object(StandardScaler, "fit") as fit, self.assertRaisesRegex(
            ValueError, "max_depth.*list.*tuple"
        ):
            run_training(
                "S1", "tune", preprocessor=StandardScaler(), preprocessing_version="synthetic-v1",
                run_id="xgboost_S1_invalid", artifacts_dir=self.artifacts, output_dir=self.results,
                param_distributions={"max_depth": randint(3, 9)}, n_iter=1, n_splits=2,
            )
        self.loader.assert_not_called()
        fit.assert_not_called()

    def test_invalid_search_spaces_are_rejected_before_loading_data_or_fitting(self):
        for space, message in (
            ({}, "boş olmayan"),
            ({"max_depth": []}, "boş"),
            ({"max_depth": "234"}, "list"),
            ({"max_depth": np.array(2)}, "tek boyutlu"),
            ({"max_depth": np.array([[2, 3]])}, "tek boyutlu"),
            ({"max_depth": [object()]}, "JSON"),
            ({1: [2]}, "adları metin"),
            ({"unknown": [2]}, "Bilinmeyen"),
            ({"n_jobs": [2]}, "değiştirilemez"),
            ({"random_state": [7]}, "değiştirilemez"),
            ({"seed": [7]}, "değiştirilemez"),
        ):
            with self.subTest(space=space), patch.object(StandardScaler, "fit") as fit:
                with self.assertRaisesRegex(ValueError, message):
                    run_training(
                        "S1", "tune", preprocessor=StandardScaler(), preprocessing_version="synthetic-v1",
                        run_id="xgboost_S1_invalid", artifacts_dir=self.artifacts, output_dir=self.results,
                        param_distributions=space,
                    )
                self.loader.assert_not_called()
                fit.assert_not_called()

    def test_default_search_space_is_saved(self):
        run_id = "xgboost_S1_default_search"
        run_training(
            "S1", "tune", preprocessor=StandardScaler(), preprocessing_version="synthetic-v1",
            run_id=run_id, artifacts_dir=self.artifacts, output_dir=self.results, n_iter=1, n_splits=2,
        )
        metadata = json.loads((self.artifacts / run_id / "metadata.json").read_text("utf-8"))
        self.assertEqual(metadata["experiment"]["search_settings"]["param_distributions"], {
            name: list(values) for name, values in DEFAULT_PARAM_DISTRIBUTIONS.items()
        })

    def test_existing_output_and_bad_contract_stop_before_fit(self):
        existing = self.results / "predictions" / "xgboost_S1_synthetic_validation_raw.csv"
        existing.parent.mkdir(parents=True)
        existing.write_text("keep", encoding="utf-8")
        with patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError("fit")):
            with self.assertRaises(FileExistsError):
                self.run_baseline()
            with self.assertRaisesRegex(FileExistsError, "bir dizin değil"):
                self.run_baseline(output_dir=existing)
            self.loader.assert_not_called()
            self.validation = replace(self.validation, scenario="S2")
            with self.assertRaisesRegex(ValueError, "scenario"):
                self.run_baseline(run_id="xgboost_S1_bad_contract")
        self.assertEqual(existing.read_text(encoding="utf-8"), "keep")
        self.assertFalse(self.artifacts.exists())

    def test_publication_failure_rolls_back_only_new_files(self):
        self.results.mkdir()
        keep = self.results / "keep.txt"
        keep.write_text("keep", encoding="utf-8")
        real_link = os.link

        def fail_final_raw(staged, target):
            if target.parent == self.results / "predictions" and target.name.endswith("_raw.csv"):
                raise OSError("simulated failure")
            return real_link(staged, target)

        with patch("os.link", side_effect=fail_final_raw), self.assertRaisesRegex(OSError, "simulated"):
            self.run_baseline()
        self.assertEqual([path for path in self.root.rglob("*") if path.is_file()], [keep])

    def test_export_rejects_clipped_predictions_that_do_not_match_raw(self):
        with self.assertRaisesRegex(ValueError, "politikasıyla eşleşmiyor"):
            save_evaluation_outputs(
                run_id="xgboost_S1_mismatch", scenario="S1", split="validation",
                metadata=self.validation.metadata, y_true=self.validation.y,
                y_pred=[1, 0, 0, 0], raw_predictions=[-4, -4, -4, -4],
                prediction_policy="clip_zero", output_dir=self.results,
            )
        self.assertFalse(self.results.exists())


if __name__ == "__main__":
    unittest.main()
