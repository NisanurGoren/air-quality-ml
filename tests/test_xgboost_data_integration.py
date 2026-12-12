import json
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from air_quality.models.xgboost.cv import build_time_series_cv
from air_quality.models.xgboost.data_integration import (
    DATA_VERSION,
    MISSING_INDICATORS,
    NUMERIC_PREDICTORS,
    WIND_MISSING,
    _FEATURES,
    load_split,
)


class XGBoostDataIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.hours = pd.date_range("2026-01-01", periods=10, freq="h")
        self.hours_frame = pd.DataFrame({
            "datetime": self.hours,
            "split": ["train"] * 8 + ["validation", "test"],
        })
        self.hours_frame.to_csv(self.root / "split_manifest.csv", index=False)
        self.contract = {
            "data_version": DATA_VERSION,
            "negative_prediction_policy": "np.clip(y_pred, 0.0, None)",
            "allow_boundary_history": True,
            "use_lagged_pm25": True,
            "categorical_columns": ["station", "wd"],
            "numeric_predictors": list(NUMERIC_PREDICTORS),
            "missing_indicators": list(MISSING_INDICATORS),
            "wind_missing_category": WIND_MISSING,
            "cv_leakage_rules": {
                "group_key_same_hour_together": "time_group (datetime)",
                "fit_imputers_encoders_scalers_only_on_fold_train": True,
                "target_eligibility_after_split": "target_observed == 1 (PM2.5 notna)",
                "excluded_from_features": ["target_observed", "quality_flags"],
            },
            "row_counts": {"train": 14, "validation": 2, "test": 2},
        }
        for scenario, features in _FEATURES.items():
            prefix = scenario.lower()
            self.contract[f"{prefix}_pretransform_feature_order"] = list(features)
            self.contract[f"{prefix}_pretransform_feature_count"] = len(features)
            self.contract[f"{prefix}_feature_order_sha256"] = self.digest_features(features)
        self.write_contract(self.contract)
        self.write_split("train", "train", [7, 6, 5, 3, 2, 1, 0])
        self.write_split("val", "validation", [8])

    @staticmethod
    def digest_features(features):
        return sha256(json.dumps(list(features), ensure_ascii=False).encode("utf-8")).hexdigest()

    def write_contract(self, contract):
        (self.root / "tuning_contract_manifest.json").write_text(
            json.dumps(contract), encoding="utf-8"
        )

    def write_split(self, tag, split, hours):
        stations = ["B"] * len(hours) + ["A"] * len(hours)
        keys = pd.DataFrame({
            "station": stations, "datetime": self.hours[hours * 2], "split": split,
        })
        keys["row_idx"] = np.arange(len(keys))
        keys["time_group"] = keys["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
        y = np.arange(10, 10 + len(keys), dtype=float)
        X = pd.DataFrame(0.0, index=keys.index, columns=list(_FEATURES["S2"]))
        X["station"] = stations
        X["wd"] = "N"
        X["PM10"] = y + 2
        X.loc[0, "PM10"] = np.nan
        X.loc[0, "PM10_missing"] = 1
        context = X.assign(datetime=keys["datetime"], split=split, target_observed=1)
        context["PM2.5"] = y
        for name, frame in {
            f"keys_{tag}.parquet": keys[["row_idx", "station", "datetime", "split", "time_group"]],
            f"y_{tag}.parquet": pd.DataFrame({"PM2.5": y}),
            f"S1_X_{tag}_raw_pretransform.parquet": X[list(_FEATURES["S1"])],
            f"S2_X_{tag}_raw_pretransform.parquet": X,
            f"S2_full_context_{tag}_pretransform.parquet": context,
        }.items():
            frame.to_parquet(self.root / name, index=False)

    def load(self, scenario="S1", split="train"):
        return load_split(scenario, split, directory=self.root, strict_dimensions=False)

    def rewrite(self, file, transform):
        path = self.root / file
        transform(pd.read_parquet(path)).to_parquet(path, index=False)

    def test_loads_both_scenarios_and_splits_with_common_contract(self):
        for split, n_rows in (("train", 14), ("validation", 2)):
            with self.subTest(split=split):
                s1, s2 = self.load("S1", split), self.load("S2", split)
                self.assertEqual(s1.X.shape, (n_rows, 35))
                self.assertEqual(s2.X.shape, (n_rows, 73))
                self.assertEqual(s1.n_samples, n_rows)
                self.assertEqual(s1.contract_id, s2.contract_id)
                self.assertEqual(s1.data_version, DATA_VERSION)
                self.assertEqual(s1.prediction_policy, "clip_zero")
                self.assertTrue(s1.allow_boundary_history and s1.use_lagged_pm25)
                pd.testing.assert_frame_equal(s1.metadata, s2.metadata)
                np.testing.assert_array_equal(s1.y, s2.y)
                pd.testing.assert_frame_equal(s1.X, s2.X[list(s1.feature_names)])
        self.assertEqual(self.load().contract_id, self.load(split="validation").contract_id)

    def test_source_files_are_unchanged_and_only_requested_parquets_are_opened(self):
        path = self.root / "keys_test.parquet"
        path.write_bytes(b"must not be parsed")
        before = {p.name: sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()}
        with patch("pandas.read_parquet", wraps=pd.read_parquet) as reader:
            result = self.load("S2", "validation")
        expected = {
            "S2_X_val_raw_pretransform.parquet", "y_val.parquet", "keys_val.parquet",
            "S2_full_context_val_pretransform.parquet",
        }
        self.assertEqual(reader.call_count, 4)
        self.assertEqual({Path(call.args[0].name).name for call in reader.call_args_list}, expected)
        self.assertEqual(
            result.source_sha256,
            {name: before[name] for name in expected | {"tuning_contract_manifest.json", "split_manifest.csv"}},
        )
        self.assertEqual(before, {p.name: sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()})

    def test_test_split_and_invalid_scenario_are_rejected_before_io(self):
        with patch.object(Path, "open", side_effect=AssertionError("unexpected input access")):
            for scenario, split in (("S1", "test"), ("S3", "train")):
                with self.subTest(scenario=scenario, split=split), self.assertRaises(ValueError):
                    self.load(scenario, split)

    def test_missing_file_and_production_sizes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "satır sayıları"):
            load_split("S1", "train", directory=self.root)
        (self.root / "y_train.parquet").unlink()
        with self.assertRaises(FileNotFoundError):
            self.load()

    def test_invalid_contract_fields_are_rejected(self):
        for changes, message in (
            ({"data_version": "other"}, "sürümü"),
            ({"negative_prediction_policy": "raw"}, "politikası"),
            ({"allow_boundary_history": False}, "erişim"),
            ({"numeric_predictors": []}, "tahmin ediciler"),
            ({"cv_leakage_rules": {}}, "CV"),
            ({"s1_feature_order_sha256": "wrong"}, "SHA-256"),
            ({"s1_pretransform_feature_count": 1}, "sayısı"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                self.write_contract({**self.contract, **changes})
                self.load()

    def test_rehashed_feature_leakage_and_wrong_order_are_rejected(self):
        for replacement in ("PM2.5", "target_observed", "row_idx", "datetime", "timestamp",
                            "time_group", "split", "No", "pm25_gt_pm10"):
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, "sözleşmesi"):
                contract = deepcopy(self.contract)
                features = contract["s1_pretransform_feature_order"]
                features[-1] = replacement
                contract["s1_feature_order_sha256"] = self.digest_features(features)
                self.write_contract(contract)
                self.load()

        self.write_contract(self.contract)
        self.rewrite("S1_X_train_raw_pretransform.parquet", lambda df: df.iloc[:, ::-1])
        with self.assertRaisesRegex(ValueError, "özellik sırası"):
            self.load()

    def test_target_or_metadata_length_mismatch_is_rejected(self):
        for file in ("y_train.parquet", "keys_train.parquet"):
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, "satır sayıları"):
                self.write_split("train", "train", [7, 6, 5, 3, 2, 1, 0])
                self.rewrite(file, lambda df: df.iloc[:-1])
                self.load()

    def test_same_length_misaligned_target_or_features_are_rejected(self):
        self.rewrite("y_train.parquet", lambda df: df.iloc[::-1])
        with self.assertRaisesRegex(ValueError, "hedefleri satır"):
            self.load()
        self.write_split("train", "train", [7, 6, 5, 3, 2, 1, 0])
        self.rewrite("S1_X_train_raw_pretransform.parquet", lambda df: df.assign(PM10=999))
        with self.assertRaisesRegex(ValueError, "Context ve X"):
            self.load()

    def test_invalid_target_values_or_eligibility_are_rejected(self):
        for value in (np.inf, np.nan, -1.0):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "PM2.5"):
                self.rewrite("y_train.parquet", lambda df: df.assign(**{"PM2.5": value}))
                self.load()
        self.write_split("train", "train", [7, 6, 5, 3, 2, 1, 0])
        self.rewrite("S2_full_context_train_pretransform.parquet", lambda df: df.assign(target_observed=0))
        with self.assertRaisesRegex(ValueError, "gözlenmiş"):
            self.load()

    def test_key_and_split_errors_are_rejected(self):
        for change, message in (
            (lambda df: df.assign(row_idx=df["row_idx"] + 1), "row_idx"),
            (lambda df: df.assign(time_group="wrong"), "time_group"),
            (lambda df: df.assign(split="validation"), "split üyeliği"),
            (lambda df: df.assign(datetime=self.hours[0]), "yinelenen"),
            (lambda df: df.assign(station=None), "station"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.write_split("train", "train", [7, 6, 5, 3, 2, 1, 0])
                self.rewrite("keys_train.parquet", change)
                self.load()
        self.write_split("train", "train", [7, 6, 5, 3, 2, 1, 0])
        self.rewrite(
            "S2_full_context_train_pretransform.parquet", lambda df: df.assign(datetime=self.hours[0])
        )
        with self.assertRaisesRegex(ValueError, "satır anahtarları"):
            self.load()

    def test_hour_manifest_rejects_gaps_duplicates_and_wrong_split_order(self):
        for invalid in (
            self.hours_frame.drop(index=2),
            self.hours_frame.assign(datetime=self.hours[0]),
            self.hours_frame.iloc[::-1],
            self.hours_frame.assign(split=["test"] + self.hours_frame["split"].iloc[1:].tolist()),
        ):
            with self.subTest(rows=len(invalid)), self.assertRaisesRegex(ValueError, "manifestosu"):
                invalid.to_csv(self.root / "split_manifest.csv", index=False)
                self.load()

    def test_sort_keeps_alignment_raw_missingness_and_complete_cv_hours(self):
        result = self.load()
        keys = result.metadata
        self.assertEqual(keys.index.tolist(), list(range(14)))
        self.assertEqual(keys.iloc[0][["station", "row_idx"]].tolist(), ["A", 13])
        self.assertEqual(result.y[0], 23)
        self.assertTrue(keys.set_index(["datetime", "station"]).index.is_monotonic_increasing)
        self.assertEqual(result.X["PM10"].isna().sum(), 1)
        np.testing.assert_array_equal(result.X["station"], keys["station"])
        present = result.X["PM10"].notna()
        np.testing.assert_array_equal(result.X.loc[present, "PM10"], result.y[present] + 2)
        self.assertEqual(len(result.train_manifest), 8)
        self.assertEqual(keys["datetime"].nunique(), 7)
        folds = build_time_series_cv(keys, result.train_manifest, n_splits=3)
        self.assertEqual([(len(train), len(val)) for train, val in folds], [(4, 4), (8, 2), (10, 4)])


if __name__ == "__main__":
    unittest.main()
