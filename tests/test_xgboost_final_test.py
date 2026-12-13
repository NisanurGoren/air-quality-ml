import json
import os
import shutil
import unittest
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from air_quality.features.fold_preprocessor import FoldPreprocessor
from air_quality.models.xgboost import run_final_test as final, run_real_data as training
from air_quality.models.xgboost.data_integration import (
    DATA_VERSION, MISSING_INDICATORS, NUMERIC_PREDICTORS, WIND_MISSING, _FEATURES, load_split,
)


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class XGBoostFinalTestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.fixture = root = Path(temp.name)
        data = root / "data"
        data.mkdir()
        hours = pd.date_range("2026-01-01", periods=42, freq="h")
        manifest = pd.DataFrame({
            "datetime": hours, "split": ["train"] * 12 + ["validation"] * 6 + ["test"] * 24,
        })
        manifest.to_csv(data / "split_manifest.csv", index=False)
        contract = {
            "data_version": DATA_VERSION,
            "negative_prediction_policy": "np.clip(y_pred, 0.0, None)",
            "allow_boundary_history": True, "use_lagged_pm25": True,
            "categorical_columns": ["station", "wd"], "numeric_predictors": list(NUMERIC_PREDICTORS),
            "missing_indicators": list(MISSING_INDICATORS), "wind_missing_category": WIND_MISSING,
            "cv_leakage_rules": {
                "group_key_same_hour_together": "time_group (datetime)",
                "fit_imputers_encoders_scalers_only_on_fold_train": True,
                "target_eligibility_after_split": "target_observed == 1 (PM2.5 notna)",
                "excluded_from_features": ["target_observed", "quality_flags"],
            },
            "row_counts": {"train": 12, "validation": 6, "test": 24},
        }
        for scenario, names in _FEATURES.items():
            prefix = scenario.lower()
            contract[f"{prefix}_pretransform_feature_order"] = list(names)
            contract[f"{prefix}_pretransform_feature_count"] = len(names)
            contract[f"{prefix}_feature_order_sha256"] = sha256(
                json.dumps(names, ensure_ascii=False).encode()
            ).hexdigest()
        _write_json(data / "tuning_contract_manifest.json", contract)
        for split, tag in (("train", "train"), ("validation", "val"), ("test", "test")):
            clock = manifest.loc[manifest["split"].eq(split), "datetime"].iloc[::-1].reset_index(drop=True)
            X = pd.DataFrame(0.0, index=clock.index, columns=_FEATURES["S2"])
            X["station"], X["wd"] = "A", "N"
            X["PM10"] = np.arange(len(X)) + 10.
            targets = np.full(len(X), 9.05)
            keys = pd.DataFrame({
                "row_idx": np.arange(len(X)), "station": X.station, "datetime": clock,
                "split": split, "time_group": clock.dt.strftime("%Y-%m-%d %H:%M:%S"),
            })
            for name, frame in {
                f"keys_{tag}.parquet": keys,
                f"y_{tag}.parquet": pd.DataFrame({"PM2.5": targets}),
                f"S2_full_context_{tag}_pretransform.parquet": X.assign(
                    datetime=clock, split=split, target_observed=1, **{"PM2.5": targets},
                ),
                **{f"{s}_X_{tag}_raw_pretransform.parquet": X[list(features)]
                   for s, features in _FEATURES.items()},
            }.items():
                frame.to_parquet(data / name, index=False)

        selection = {
            "schema_version": 1, "model_family": "XGBoost", "selection_split": "validation",
            "selection_metric": "hourly_rmse", "direction": "minimize", "selection_scope": "within_scenario",
            "validation_observations": 6, "training_state": "existing_outer_train_fit",
            "train_validation_refit_decision": "pending", "final_test_evaluated": False, "scenarios": {},
        }
        with patch.object(training, "load_split", partial(load_split, strict_dimensions=False)):
            for scenario, names in _FEATURES.items():
                run = f"xgboost_{scenario}_common_tuned_v1"
                training.run_training(
                    scenario, "tune", preprocessor=FoldPreprocessor(feature_list=names, scale=False),
                    preprocessing_version="common_fold_preprocessor", run_id=run, data_dir=data,
                    artifacts_dir=root / "artifacts", output_dir=root / "results",
                    param_distributions={"n_estimators": [1], "learning_rate": [0.0], "base_score": [-4.0]},
                    n_iter=1, n_splits=2, class_policy="shared_upper_inclusive", rolling_min_periods=18,
                )
                artifact = root / "artifacts" / run
                metadata = json.loads((artifact / "metadata.json").read_bytes())
                validation_path = root / "results" / "metrics" / f"{run}_validation.json"
                validation = json.loads(validation_path.read_bytes())
                exp = metadata["experiment"]
                pre = exp["preprocessor"]
                entry = {
                    "run_id": run, "validation_rmse": validation["regression_metrics"]["rmse"],
                    "model_parameters": metadata["model_parameters"],
                }
                for field, path in (
                    ("model", artifact / "model.joblib"), ("metadata", artifact / "metadata.json"),
                    ("validation_metrics", validation_path), ("cv_results", artifact / "cv_results.csv"),
                ):
                    entry[field] = {"path": path.relative_to(root).as_posix(), "sha256": _sha(path)}
                entry["metadata"].update(
                    run_id=run, scenario=scenario, code_commit=exp["git"]["xgboost_code_commit"],
                    raw_feature_order_sha256=exp["raw_feature_order_sha256"],
                    preprocessor_source_commit=pre["source_commit"], preprocessor_source_sha256=pre["local_source_sha256"],
                )
                entry["cv_results"].update(best_cv_rmse=exp["best_cv_rmse"], best_params=exp["best_params"])
                selection["scenarios"][scenario] = entry
                selection["evaluation_protocol"] = {
                    "data_version": DATA_VERSION, "contract_id": exp["contract_id"],
                    "search": {"candidates": 1, "cv_folds": 2, "refit_scope": "outer_train"},
                }
        _write_json(root / final.DEFAULT_SELECTION, selection)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copytree(self.fixture, self.root, dirs_exist_ok=True)
        self.selection_path = self.root / final.DEFAULT_SELECTION
        self.selection = json.loads(self.selection_path.read_bytes())
        self.protocol_path = self.root / "protocol.json"
        self.protocol = {
            "schema_version": 1, "approved": True, "approval_reference": "synthetic-fixture",
            "train_validation_refit_decision": "keep_outer_train",
            "prediction_policy": "clip_zero", "class_policy": "shared_upper_inclusive",
            "rolling": {"window": "(t-24h,t]", "group_key": "station", "same_split": True, "min_paired_hours": 18},
            "success_criterion": {
                "comparison_model": "linear_regression", "min_relative_rmse_reduction": 0.10,
                "min_level_accuracy": 0.80, "accuracy_scale": "hourly",
            },
            "test_parquet_sha256": {
                path.name: _sha(path) for path in (self.root / "data").glob("*_test*.parquet")
            },
        }
        self.lock_protocol()

    def lock_protocol(self):
        self.protocol["selection_sha256"] = _sha(self.selection_path)
        _write_json(self.protocol_path, self.protocol)

    def update_metadata(self, update):
        entry = self.selection["scenarios"]["S1"]["metadata"]
        path = self.root / entry["path"]
        metadata = json.loads(path.read_bytes())
        update(metadata)
        _write_json(path, metadata)
        entry["sha256"] = _sha(path)
        _write_json(self.selection_path, self.selection)
        self.lock_protocol()

    def evaluate(self, scenario="S1", **kwargs):
        options = {
            "root": self.root, "data_dir": "data", "protocol_path": self.protocol_path,
            "protocol_sha256": _sha(self.protocol_path), "approve_final_test": True,
        }
        with patch.object(final, "_load_test", partial(final._load_test, strict_dimensions=False)):
            return final.run_final_test(scenario, **(options | kwargs))

    def test_both_scenarios_evaluate_without_fit_and_clip_before_rolling(self):
        existing = {p: _sha(p) for p in self.root.rglob("*") if p.is_file()}
        with (
            patch.object(Pipeline, "fit", side_effect=AssertionError("Pipeline fit")),
            patch.object(FoldPreprocessor, "fit", side_effect=AssertionError("Transformer fit")),
            patch.object(FoldPreprocessor, "fit_transform", side_effect=AssertionError("fit_transform")),
            patch.object(XGBRegressor, "fit", side_effect=AssertionError("XGBoost fit")),
            patch("pandas.read_parquet", wraps=pd.read_parquet) as reader,
        ):
            for scenario in _FEATURES:
                metrics_path, csv_path, raw_path = self.evaluate(scenario)
                self.assertTrue(metrics_path.name.endswith("_test.json"))
                metrics = json.loads(metrics_path.read_bytes())
                csv = pd.read_csv(csv_path, float_precision="round_trip")
                raw = pd.read_csv(raw_path, float_precision="round_trip")
                self.assertTrue(raw.y_pred_raw.eq(-4).all())
                self.assertTrue(csv.y_pred.eq(0).all())
                self.assertTrue(csv.y_true.eq(9.05).all())
                pd.testing.assert_frame_equal(csv[["station", "timestamp"]], raw[["station", "timestamp"]])
                self.assertTrue(csv.timestamp.is_monotonic_increasing)
                self.assertTrue(csv.level_true.eq(1).all() and csv.level_pred.eq(0).all())
                self.assertEqual(metrics["air_quality_metrics"]["confusion_matrix"][1][0], 24)
                self.assertAlmostEqual(metrics["regression_metrics"]["rmse"], 9.05)
                self.assertAlmostEqual(metrics["rolling_24h"]["regression_metrics"]["rmse"], 9.05)
                self.assertEqual(metrics["rolling_24h"]["valid_windows"], 7)
                self.assertEqual(metrics["rolling_24h"]["coverage_ratio"], 7 / 24)
                self.assertGreaterEqual(metrics["prediction_seconds"], 0)
                exp = metrics["experiment"]
                self.assertEqual(exp["selection_sha256"], _sha(self.selection_path))
                self.assertEqual(exp["protocol_sha256"], _sha(self.protocol_path))
                self.assertEqual(exp["approved_protocol"], self.protocol)
                self.assertFalse(exp["team_common_coverage_verified"])
                self.assertEqual(exp["project_success"]["status"], "pending")
                self.assertIn("linear_regression", exp["project_success"]["reason"])
                self.assertNotIn("hourly_rmse_success", exp)
                self.assertEqual(exp["approved_protocol"]["success_criterion"], {
                    "comparison_model": "linear_regression", "min_relative_rmse_reduction": 0.10,
                    "min_level_accuracy": 0.80, "accuracy_scale": "hourly",
                })
                self.assertEqual(len([name for name in exp["test_input_sha256"] if name.endswith(".parquet")]), 4)
                self.assertTrue(all(
                    digest == self.protocol["test_parquet_sha256"][name]
                    for name, digest in exp["test_input_sha256"].items() if name.endswith(".parquet")
                ))
            self.assertEqual(reader.call_count, 8)
            self.assertTrue(all("_test" in Path(c.args[0].name).name for c in reader.call_args_list))
        self.assertEqual(existing, {p: _sha(p) for p in existing})

    def test_no_approval_or_repinning_reads_no_test_files(self):
        with patch.object(final, "_read_split_tables", side_effect=AssertionError("test IO")):
            with self.assertRaisesRegex(ValueError, "onay"):
                self.evaluate(approve_final_test=False)
            with self.assertRaisesRegex(ValueError, "Protokol SHA256"):
                self.evaluate(protocol_sha256="0" * 64)
            self.protocol["approved"] = False
            self.lock_protocol()
            with self.assertRaisesRegex(ValueError, "onay"):
                self.evaluate()
            self.protocol["approved"] = True
            self.lock_protocol()
            self.selection_path.write_bytes(self.selection_path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "onay"):
                self.evaluate()

    def test_pending_or_refit_protocol_cannot_read_test_data(self):
        for decision in ("pending", "refit_train_validation"):
            self.protocol["train_validation_refit_decision"] = decision
            self.lock_protocol()
            with (
                self.subTest(decision=decision),
                patch.object(final, "_read_split_tables", side_effect=AssertionError("test IO")),
                self.assertRaisesRegex(ValueError, "Refit kararı"),
            ):
                self.evaluate()

    def test_invalid_success_criterion_blocks_test_access(self):
        valid = self.protocol["success_criterion"]
        for changes in (
            {"comparison_model": "random_forest"}, {"min_relative_rmse_reduction": 0.05},
            {"min_level_accuracy": 0.85}, {"accuracy_scale": None}, {"accuracy_scale": "unspecified"},
        ):
            self.protocol["success_criterion"] = valid | changes
            self.lock_protocol()
            with (
                self.subTest(changes=changes),
                patch.object(final, "_read_split_tables", side_effect=AssertionError("test IO")),
                self.assertRaisesRegex(ValueError, "Başarı ölçütü"),
            ):
                self.evaluate()

    def test_missing_test_hash_reference_blocks_test_access(self):
        # S1 çalıştırılsa da onaylı paket referansı iki senaryoyu kapsamalı.
        del self.protocol["test_parquet_sha256"]["S2_X_test_raw_pretransform.parquet"]
        self.lock_protocol()
        with (
            patch.object(final, "_read_split_tables", side_effect=AssertionError("test IO")),
            self.assertRaisesRegex(ValueError, "Test Parquet SHA256"),
        ):
            self.evaluate()

    def test_last_test_hash_mismatch_blocks_all_parquet_decoding_and_prediction(self):
        path = self.root / "data" / "S2_full_context_test_pretransform.parquet"
        path.write_bytes(path.read_bytes() + b"unexpected test bytes")
        with (
            patch("pandas.read_parquet", side_effect=AssertionError("Parquet decoding")),
            patch.object(Pipeline, "predict", side_effect=AssertionError("unexpected prediction")),
            self.assertRaisesRegex(ValueError, "SHA256.*S2_full_context_test_pretransform"),
        ):
            self.evaluate()

    def test_all_pinned_artifact_hashes_are_checked_before_test_io(self):
        entry = self.selection["scenarios"]["S1"]
        for field in ("model", "metadata", "validation_metrics", "cv_results"):
            path = self.root / entry[field]["path"]
            original = path.read_bytes()
            path.write_bytes(original + b"modified")
            with (
                self.subTest(field=field),
                patch.object(final, "_read_split_tables", side_effect=AssertionError("test IO")),
                patch("joblib.load", side_effect=AssertionError("unverified model")),
                self.assertRaisesRegex(ValueError, f"{field} SHA256"),
            ):
                self.evaluate()
            path.write_bytes(original)

    def test_scenario_and_feature_order_are_validated_even_with_matching_hash(self):
        with patch.object(final, "_read_split_tables", side_effect=AssertionError("test IO")):
            self.update_metadata(lambda m: m.update(scenario="S2"))
            with self.assertRaisesRegex(ValueError, "senaryo"):
                self.evaluate()
            self.update_metadata(lambda m: m.update(scenario="S1", feature_names=m["feature_names"][::-1]))
            with self.assertRaisesRegex(ValueError, "özellik sırası"):
                self.evaluate()

    def test_wrong_transformer_source_is_rejected_before_test_io(self):
        self.update_metadata(lambda m: m["experiment"]["preprocessor"].update(local_source_sha256="0" * 64))
        with (
            patch.object(final, "_read_split_tables", side_effect=AssertionError("test IO")),
            self.assertRaisesRegex(ValueError, "Transformer kaynak"),
        ):
            self.evaluate()

    def test_different_local_contract_is_rejected_before_parquet(self):
        path = self.root / "data" / "tuning_contract_manifest.json"
        path.write_bytes(path.read_bytes() + b"\n")
        with (
            patch.object(final, "_read_split_tables", side_effect=AssertionError("test IO")),
            self.assertRaisesRegex(ValueError, "manifesto SHA256"),
        ):
            self.evaluate()

    def test_missing_duplicate_and_early_test_keys_are_rejected(self):
        path = self.root / "data" / "keys_test.parquet"
        keys = pd.read_parquet(path)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.evaluate()
        duplicate = keys.copy()
        duplicate.loc[0, "datetime"] = duplicate.loc[1, "datetime"]
        duplicate.to_parquet(path, index=False)
        self.protocol["test_parquet_sha256"][path.name] = _sha(path)
        self.lock_protocol()
        with self.assertRaisesRegex(ValueError, "yinelenen"):
            self.evaluate()
        early = keys.copy()
        early.loc[0, "datetime"] = pd.Timestamp("2026-01-01 05:00:00")
        early.loc[0, "time_group"] = "2026-01-01 05:00:00"
        early.to_parquet(path, index=False)
        self.protocol["test_parquet_sha256"][path.name] = _sha(path)
        self.lock_protocol()
        with self.assertRaisesRegex(ValueError, "saat manifestosu"):
            self.evaluate()
        self.assertFalse(list((self.root / "results").rglob("*_test*")))

    def test_test_feature_order_is_checked_before_predict(self):
        path = self.root / "data" / "S1_X_test_raw_pretransform.parquet"
        pd.read_parquet(path).iloc[:, ::-1].to_parquet(path, index=False)
        self.protocol["test_parquet_sha256"][path.name] = _sha(path)
        self.lock_protocol()
        with (
            patch.object(Pipeline, "predict", side_effect=AssertionError("unexpected prediction")),
            self.assertRaisesRegex(ValueError, "özellik sırası"),
        ):
            self.evaluate()

    def test_existing_output_blocks_test_io_and_publication_failure_rolls_back(self):
        path = self.root / "results/metrics/xgboost_S1_common_tuned_v1_test.json"
        path.write_text("existing", encoding="utf-8")
        with (
            patch.object(final, "_read_split_tables", side_effect=AssertionError("test IO")),
            self.assertRaises(FileExistsError),
        ):
            self.evaluate()
        self.assertEqual(path.read_text(encoding="utf-8"), "existing")
        path.unlink()
        link = os.link

        def fail_raw(source, target):
            if target.name.endswith("_test_raw.csv"):
                raise OSError("synthetic publication failure")
            return link(source, target)

        with patch("os.link", side_effect=fail_raw), self.assertRaisesRegex(OSError, "publication"):
            self.evaluate()
        self.assertFalse(list((self.root / "results").rglob("*_test*")))

    def test_training_loader_still_rejects_test_before_opening_any_file(self):
        with patch.object(Path, "open", side_effect=AssertionError("test IO")):
            with self.assertRaisesRegex(ValueError, "train/validation"):
                training.load_split("S1", "test", directory=self.root / "data")
