import hashlib
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from air_quality.features.fold_preprocessor import FoldPreprocessor
from air_quality.models.random_forest.data_integration import (
    build_preprocessor,
    feature_order_hash,
    load_random_forest_data,
    load_split,
    preprocessing_metadata,
)
from air_quality.models.random_forest.training import (
    _validate_target,
    train_and_validate,
)
from air_quality.models.random_forest.tuning import tune_model


class RandomForestDataIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.s1_features = [
            "station", "wd", "TEMP", "DEWP", "WSPM",
            "TEMP_missing", "wd_missing", "TEMP_DEWP_DIFF", "RH",
            "wind_u", "wind_v",
        ]
        self.s2_history_features = [
            "PM2.5_lag_1", "PM2.5_lag_2", "PM2.5_lag_3",
            "PM2.5_lag_1_missing", "PM2.5_lag_2_missing", "PM2.5_lag_3_missing",
            "PM2.5_roll_mean_3", "PM2.5_roll_std_3", "PM2.5_diff_1_2",
        ]
        self.s2_features = self.s1_features + self.s2_history_features
        self.contract = self.make_contract()

    def make_contract(self):
        contract = {
            "data_version": "air_quality_s1_s2_v5_unimputed_pretransform_contract",
            "negative_prediction_policy": "np.clip(y_pred, 0.0, None)",
            "row_counts": {"train": 4, "validation": 2, "test": 2},
            "numeric_predictors": ["TEMP", "DEWP", "WSPM"],
            "missing_indicators": ["TEMP_missing", "DEWP_missing", "WSPM_missing"],
            "s1_pretransform_feature_order": self.s1_features,
            "s1_pretransform_feature_count": len(self.s1_features),
            "s1_feature_order_sha256": feature_order_hash(self.s1_features),
            "s2_pretransform_feature_order": self.s2_features,
            "s2_pretransform_feature_count": len(self.s2_features),
            "s2_feature_order_sha256": feature_order_hash(self.s2_features),
        }
        return contract

    def frame_for(self, scenario, split):
        train = split == "train"
        dates = (
            pd.date_range("2026-01-01", periods=4, freq="h")
            if train
            else pd.date_range("2026-01-01 04:00", periods=2, freq="h")
        )
        length = len(dates)
        frame = pd.DataFrame({
            "station": ["A", "A", "B", "B"][:length],
            "wd": ["N", None, "E", "S"][:length],
            "TEMP": [10.0, np.nan, 30.0, 40.0][:length],
            "DEWP": [5.0, 10.0, 15.0, 20.0][:length],
            "WSPM": [1.0, 2.0, 3.0, 4.0][:length],
            "TEMP_missing": [0, 1, 0, 0][:length],
            "wd_missing": [0, 1, 0, 0][:length],
            "TEMP_DEWP_DIFF": [5.0, 5.0, 15.0, 20.0][:length],
            "RH": [50.0, 50.0, 50.0, 50.0][:length],
            "wind_u": [0.0, 0.0, 0.0, 0.0][:length],
            "wind_v": [0.0, 0.0, 0.0, 0.0][:length],
        })
        if scenario == "S2":
            frame["PM2.5_lag_1"] = [4.0, 8.0, 12.0, 16.0][:length]
            frame["PM2.5_lag_2"] = [3.0, 7.0, 11.0, 15.0][:length]
            frame["PM2.5_lag_3"] = [2.0, 6.0, 10.0, 14.0][:length]
            frame["PM2.5_lag_1_missing"] = [0, 0, 0, 0][:length]
            frame["PM2.5_lag_2_missing"] = [0, 0, 0, 0][:length]
            frame["PM2.5_lag_3_missing"] = [0, 0, 0, 0][:length]
            frame["PM2.5_roll_mean_3"] = [3.0, 7.0, 11.0, 15.0][:length]
            frame["PM2.5_roll_std_3"] = [1.0, 1.0, 1.0, 1.0][:length]
            frame["PM2.5_diff_1_2"] = [1.0, 1.0, 1.0, 1.0][:length]
        features = self.s1_features if scenario == "S1" else self.s2_features
        return frame[features], dates

    def write_split(self, root, split, scenario="S1"):
        tag = "train" if split == "train" else "val"
        X, dates = self.frame_for(scenario, split)
        y = pd.DataFrame({"PM2.5": [10.0, 20.0, 30.0, 40.0][:len(dates)]})
        keys = pd.DataFrame({
            "station": X["station"].to_numpy(),
            "datetime": dates,
            "split": split,
            "time_group": dates.strftime("%Y-%m-%d %H:%M:%S"),
            "row_idx": np.arange(len(dates)),
        })
        context = X.copy()
        context["datetime"] = dates
        context["PM2.5"] = y["PM2.5"].to_numpy()
        context["target_observed"] = 1
        context["quality_flags"] = 0
        X.to_parquet(root / f"{scenario}_X_{tag}_raw_pretransform.parquet")
        y.to_parquet(root / f"y_{tag}.parquet")
        keys.to_parquet(root / f"keys_{tag}.parquet")
        context.to_parquet(root / f"S2_full_context_{tag}_pretransform.parquet")

    def make_fixture(self, root, scenarios=("S1",)):
        for scenario in scenarios:
            for split in ("train", "validation"):
                self.write_split(root, split, scenario)
        (root / "tuning_contract_manifest.json").write_text(
            json.dumps(self.contract), encoding="utf-8"
        )
        pd.DataFrame({
            "datetime": list(pd.date_range("2026-01-01", periods=8, freq="h")),
            "split": ["train"] * 4 + ["validation"] * 2 + ["test"] * 2,
        }).to_csv(root / "split_manifest.csv", index=False)

    def test_loads_small_synthetic_s1_split(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            X, y, keys, manifest = load_split(root, "S1", "train")
            preprocessor = build_preprocessor("S1", manifest)
            self.assertEqual(X.shape, (4, len(self.s1_features)))
            np.testing.assert_array_equal(y, [10.0, 20.0, 30.0, 40.0])
            self.assertTrue(keys["datetime"].is_monotonic_increasing)
            self.assertIsInstance(preprocessor, FoldPreprocessor)
            self.assertFalse(preprocessor.scale)
            self.assertIs(clone(preprocessor).__class__, FoldPreprocessor)

    def test_loads_s2_parquet_and_preserves_history_features(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root, scenarios=("S2",))
            X, _, _, _ = load_split(root, "S2", "train")
            self.assertEqual(X.columns.tolist(), self.s2_features)
            np.testing.assert_array_equal(X["PM2.5_lag_1"], [4.0, 8.0, 12.0, 16.0])
            np.testing.assert_array_equal(X["PM2.5_roll_mean_3"], [3.0, 7.0, 11.0, 15.0])
            np.testing.assert_array_equal(X["PM2.5_diff_1_2"], [1.0] * 4)

    def test_rejects_test_split_and_invalid_scenario_before_file_access(self):
        with patch(
            "air_quality.models.random_forest.data_integration._gradient_load_split"
        ) as loader:
            for scenario, split in (("S1", "test"), ("S3", "train")):
                with self.subTest(scenario=scenario, split=split), self.assertRaises(ValueError):
                    load_split("unused", scenario, split)
            loader.assert_not_called()

    def test_rejects_invalid_data_version_and_preprocessor_contract(self):
        invalid = dict(self.contract, data_version="unknown")
        with self.assertRaises(ValueError):
            build_preprocessor("S1", invalid)

    def test_rejects_feature_count_order_and_hash_errors(self):
        bad_count = dict(self.contract, s1_pretransform_feature_count=1)
        with self.assertRaises(ValueError):
            build_preprocessor("S1", bad_count)

        bad_hash = dict(self.contract, s1_feature_order_sha256="wrong")
        with self.assertRaises(ValueError):
            build_preprocessor("S1", bad_hash)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            path = root / "S1_X_train_raw_pretransform.parquet"
            pd.read_parquet(path)[self.s1_features[::-1]].to_parquet(path)
            with self.assertRaises(ValueError):
                load_split(root, "S1", "train")

    def test_rejects_version_and_hash_errors_in_loaded_contract(self):
        for field, value in (
            ("data_version", "unknown"),
            ("s1_feature_order_sha256", "wrong"),
        ):
            with self.subTest(field=field), TemporaryDirectory() as directory:
                root = Path(directory)
                self.make_fixture(root)
                contract = dict(self.contract, **{field: value})
                (root / "tuning_contract_manifest.json").write_text(
                    json.dumps(contract), encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    load_split(root, "S1", "train")

    def test_rejects_train_validation_time_overlap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            path = root / "keys_val.parquet"
            keys = pd.read_parquet(path)
            keys.loc[:, "datetime"] = pd.Timestamp("2026-01-01 03:00")
            keys.loc[:, "time_group"] = "2026-01-01 03:00:00"
            keys.to_parquet(path)
            with self.assertRaises(ValueError):
                load_split(root, "S1", "train")

    def test_rejects_misaligned_x_y_and_keys_rows(self):
        for filename in (
            "S1_X_train_raw_pretransform.parquet",
            "y_train.parquet",
            "keys_train.parquet",
        ):
            with self.subTest(filename=filename), TemporaryDirectory() as directory:
                root = Path(directory)
                self.make_fixture(root)
                path = root / filename
                frame = pd.read_parquet(path)
                frame.iloc[:-1].to_parquet(path)
                with self.assertRaises(ValueError):
                    load_split(root, "S1", "train")

    def test_rejects_duplicate_station_datetime_key(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            path = root / "keys_train.parquet"
            keys = pd.read_parquet(path)
            keys.loc[1, ["station", "datetime"]] = keys.loc[0, ["station", "datetime"]]
            keys.loc[1, "time_group"] = keys.loc[0, "time_group"]
            keys.to_parquet(path)
            context_path = root / "S2_full_context_train_pretransform.parquet"
            context = pd.read_parquet(context_path)
            context.loc[1, ["station", "datetime"]] = context.loc[0, ["station", "datetime"]]
            context.to_parquet(context_path)
            with self.assertRaises(ValueError):
                load_split(root, "S1", "train")

    def test_rejects_negative_parquet_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            y_path = root / "y_train.parquet"
            y = pd.read_parquet(y_path)
            y.loc[0, "PM2.5"] = -1.0
            y.to_parquet(y_path)
            context_path = root / "S2_full_context_train_pretransform.parquet"
            context = pd.read_parquet(context_path)
            context.loc[0, "PM2.5"] = -1.0
            context.to_parquet(context_path)
            with self.assertRaises(ValueError):
                load_split(root, "S1", "train")

    def test_nan_and_negative_targets_are_rejected_independently(self):
        for values in (
            np.array([1.0, np.nan]),
            np.array([1.0, -1.0]),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                _validate_target(values, "target", min_samples=1)

    def test_bundle_fields_and_separate_unfitted_preprocessors(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root, scenarios=("S1", "S2"))
            s1 = load_random_forest_data(root, "S1", "train")
            s2 = load_random_forest_data(root, "S2", "train")

            for bundle, feature_count in ((s1, len(self.s1_features)), (s2, len(self.s2_features))):
                self.assertEqual(len(bundle.X), len(bundle.y))
                self.assertEqual(len(bundle.X), len(bundle.keys))
                pd.testing.assert_index_equal(
                    bundle.timestamps,
                    pd.DatetimeIndex(bundle.keys["datetime"]),
                )
                self.assertEqual(bundle.X.shape[1], feature_count)
                self.assertEqual(bundle.manifest["data_version"], self.contract["data_version"])
                self.assertIsInstance(bundle.preprocessor, FoldPreprocessor)
                self.assertFalse(bundle.preprocessor.scale)
                self.assertFalse(hasattr(bundle.preprocessor, "feature_names_out_"))
                self.assertEqual(bundle.preprocessor.feature_list, bundle.X.columns.tolist())

            self.assertIsNot(s1.preprocessor, s2.preprocessor)
            self.assertIsNot(s1.preprocessor, clone(s1.preprocessor))
            pd.testing.assert_index_equal(
                s1.train_manifest_hours,
                s2.train_manifest_hours,
            )
            pd.testing.assert_index_equal(
                s1.train_manifest_hours,
                pd.date_range("2026-01-01", periods=4, freq="h", name="datetime"),
            )

    def test_real_data_loading_does_not_open_test_parquets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            original_read_parquet = pd.read_parquet
            accessed = []

            def tracked_read_parquet(path, *args, **kwargs):
                name = Path(path).name
                accessed.append(name)
                if "_test" in name or name.endswith("_test.parquet"):
                    self.fail(f"Test parquet accessed: {name}")
                return original_read_parquet(path, *args, **kwargs)

            with patch("pandas.read_parquet", side_effect=tracked_read_parquet):
                load_split(root, "S1", "train")
                load_split(root, "S1", "validation")
            self.assertTrue(accessed)
            self.assertFalse(any("_test" in name for name in accessed))

    def test_shared_preprocessor_training_validation_and_tuning_use_separate_periods(self):
        rng = np.random.default_rng(42)
        train_hours = pd.date_range("2026-01-01", periods=24, freq="h")
        validation_hours = pd.date_range("2026-01-02", periods=6, freq="h")

        def features(hours, offset):
            length = len(hours)
            return pd.DataFrame({
                "station": np.where(np.arange(length) % 2, "A", "B"),
                "wd": np.where(np.arange(length) % 3, "N", "E"),
                "TEMP": rng.normal(15 + offset, 3, length),
                "DEWP": rng.normal(8 + offset, 2, length),
                "WSPM": rng.uniform(0.5, 5, length),
                "TEMP_missing": np.zeros(length, dtype=int),
                "wd_missing": np.zeros(length, dtype=int),
                "TEMP_DEWP_DIFF": np.zeros(length),
                "RH": np.zeros(length),
                "wind_u": np.zeros(length),
                "wind_v": np.zeros(length),
            })

        X_train = features(train_hours, 0)
        X_train.loc[3, "TEMP"] = np.nan
        X_train.loc[3, "TEMP_missing"] = 1
        X_val = features(validation_hours, 10)
        y_train = np.linspace(10, 40, len(X_train))
        y_val = np.linspace(20, 45, len(X_val))
        preprocessor = build_preprocessor("S1", self.contract)
        fitted = clone(preprocessor).fit(X_train)
        transformed = fitted.transform(X_val)
        self.assertTrue(np.isfinite(transformed.to_numpy()).all())
        self.assertEqual(
            transformed.columns.tolist(),
            fitted.get_feature_names_out().tolist(),
        )

        model, predictions, _ = train_and_validate(
            X_train,
            y_train,
            X_val,
            y_val,
            model_params={"n_estimators": 3, "random_state": 42},
            preprocessor=preprocessor,
        )
        self.assertIsInstance(model, Pipeline)
        self.assertFalse(model.named_steps["preprocessor"].scale)
        self.assertTrue(np.isfinite(predictions).all())

        search = tune_model(
            X_train,
            y_train,
            train_hours,
            preprocessor=preprocessor,
            param_distributions={"n_estimators": [2], "max_depth": [3]},
            n_iter=1,
            n_splits=2,
            random_state=42,
        )
        self.assertTrue(np.isfinite(search.best_estimator_.predict(X_val)).all())

    def test_preprocessing_source_hash_and_git_metadata(self):
        source = (
            Path(__file__).parents[1]
            / "src"
            / "air_quality"
            / "features"
            / "fold_preprocessor.py"
        ).resolve()
        self.assertTrue(source.is_file(), f"Missing preprocessor source: {source}")
        repository_root = Path(__file__).resolve().parents[1]
        expected_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        tracked_status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        untracked_files = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        metadata = preprocessing_metadata("S1", self.contract)
        self.assertEqual(
            metadata["fold_preprocessor_sha256"],
            hashlib.sha256(source.read_bytes()).hexdigest(),
        )
        self.assertEqual(metadata["git_commit"], expected_commit)
        self.assertEqual(metadata["tracked_files_dirty"], bool(tracked_status.strip()))
        self.assertEqual(metadata["untracked_files_present"], bool(untracked_files.strip()))
        self.assertEqual(
            metadata["working_tree_dirty"],
            metadata["tracked_files_dirty"] or metadata["untracked_files_present"],
        )
        self.assertEqual(metadata["data_version"], self.contract["data_version"])
        self.assertEqual(
            metadata["feature_order_sha256"],
            self.contract["s1_feature_order_sha256"],
        )
        self.assertEqual(
            metadata["preprocessor_module"],
            "air_quality.features.fold_preprocessor.FoldPreprocessor",
        )
        self.assertFalse(metadata["scale"])


if __name__ == "__main__":
    unittest.main()
