"""S1/S2 data loading integration for Random Forest."""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from air_quality.features.fold_preprocessor import FoldPreprocessor
from air_quality.models.gradient_boosting.data_integration import load_split as _gradient_load_split
from air_quality.models.random_forest.cv import hourly_time_splits
from air_quality.models.random_forest.training import _validate_target


DATA_VERSION = "air_quality_s1_s2_v5_unimputed_pretransform_contract"
PREPROCESSOR_MODULE = "air_quality.features.fold_preprocessor"


@dataclass(frozen=True)
class RandomForestDataBundle:
    X: pd.DataFrame
    y: np.ndarray
    keys: pd.DataFrame
    manifest: dict
    timestamps: pd.DatetimeIndex
    preprocessor: FoldPreprocessor
    train_manifest_hours: pd.DatetimeIndex | None = None
    source_sha256: dict[str, str] | None = None


def feature_order_hash(feature_list) -> str:
    features = list(feature_list)
    payload = json.dumps(features, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_split(directory, scenario: str, split: str):
    """Load and validate one train or validation contract split."""
    if split not in ("train", "validation"):
        raise ValueError("Yalnızca train/validation bölmeleri açılabilir.")
    if scenario not in ("S1", "S2"):
        raise ValueError("Yalnızca S1/S2 senaryoları desteklenir.")

    X, y_array, keys, contract = _gradient_load_split(directory, scenario, split)
    target = _validate_target(y_array, "y", min_samples=1)

    forbidden = {"PM2.5", "target_observed", "quality_flags"}
    present = forbidden.intersection(X.columns)
    if present:
        raise ValueError(
            "Aynı saatlik hedef veya kalite girdileri model özelliklerinde bulunamaz: "
            + ", ".join(sorted(present))
        )

    root = Path(directory)
    if split == "train":
        val_keys = pd.read_parquet(root / "keys_val.parquet")
        train_max = keys["datetime"].max()
        val_min = val_keys["datetime"].min()
        if pd.Timestamp(train_max) >= pd.Timestamp(val_min):
            raise ValueError("Train ve validation dönemleri kronolojik olarak ayrılmalı.")
    else:
        train_keys = pd.read_parquet(root / "keys_train.parquet")
        train_max = pd.to_datetime(train_keys["datetime"]).max()
        val_min = keys["datetime"].min()
        if pd.Timestamp(train_max) >= pd.Timestamp(val_min):
            raise ValueError("Train ve validation dönemleri kronolojik olarak ayrılmalı.")

    if scenario == "S2":
        pm25_lag_columns = [
            column for column in contract["s2_pretransform_feature_order"]
            if column.startswith("PM2.5_lag_") or column.startswith("PM2.5_roll_")
            or column == "PM2.5_diff_1_2"
        ]
        missing = [column for column in pm25_lag_columns if column not in X.columns]
        if missing:
            raise ValueError("Manifestteki S2 geçmiş PM2.5 özellikleri eksik.")

    manifest_features = list(contract[f"{scenario.lower()}_pretransform_feature_order"])
    if X.columns.tolist() != manifest_features:
        raise ValueError("Özellik sırası sözleşmeyle uyuşmuyor.")
    if feature_order_hash(manifest_features) != contract[
        f"{scenario.lower()}_feature_order_sha256"
    ]:
        raise ValueError("Özellik sırası hash değeri uyuşmuyor.")

    return X, target, keys, contract


def load_random_forest_data(directory, scenario: str, split: str):
    """Convenience API returning the four contract objects and preprocessor."""
    X, y, keys, contract = load_split(directory, scenario, split)
    preprocessor = build_preprocessor(scenario, contract)
    timestamps = pd.DatetimeIndex(keys["datetime"])
    train_manifest_hours = None
    if split == "train":
        split_manifest = pd.read_csv(Path(directory) / "split_manifest.csv")
        split_manifest["datetime"] = pd.to_datetime(
            split_manifest["datetime"], errors="raise"
        )
        train_rows = split_manifest["split"].eq("train")
        train_manifest_hours = pd.DatetimeIndex(
            split_manifest.loc[train_rows, "datetime"]
        )
        if not train_manifest_hours.is_unique:
            raise ValueError("Train manifest hours must be unique.")
        if train_manifest_hours.hasnans:
            raise ValueError("Train manifest hours must not contain NaT.")
        if train_manifest_hours.tz is not None:
            raise ValueError("Train manifest hours must be timezone-naive.")
        if not train_manifest_hours.equals(train_manifest_hours.floor("h")):
            raise ValueError("Train manifest hours must be aligned to exact hours.")
    root = Path(directory)
    tag = "val" if split == "validation" else "train"
    source_names = [
        "tuning_contract_manifest.json",
        f"{scenario}_X_{tag}_raw_pretransform.parquet",
        f"y_{tag}.parquet",
        f"keys_{tag}.parquet",
        "split_manifest.csv",
    ]
    if scenario == "S2":
        source_names.append(f"S2_full_context_{tag}_pretransform.parquet")
    source_sha256 = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in source_names
    }
    return RandomForestDataBundle(
        X=X,
        y=y,
        keys=keys,
        manifest=contract,
        timestamps=timestamps,
        preprocessor=preprocessor,
        train_manifest_hours=train_manifest_hours,
        source_sha256=source_sha256,
    )


def build_preprocessor(scenario: str, manifest: dict) -> FoldPreprocessor:
    if scenario not in ("S1", "S2"):
        raise ValueError("Yalnızca S1/S2 senaryoları desteklenir.")
    if manifest.get("data_version") != DATA_VERSION:
        raise ValueError("Beklenmeyen veri sürümü.")
    prefix = scenario.lower()
    features = manifest.get(f"{prefix}_pretransform_feature_order")
    feature_count = manifest.get(f"{prefix}_pretransform_feature_count")
    expected_hash = manifest.get(f"{prefix}_feature_order_sha256")
    if not isinstance(features, list) or not features or not all(
        isinstance(feature, str) and feature for feature in features
    ):
        raise ValueError("Manifestte geçerli özellik sırası bulunmalı.")
    if len(set(features)) != len(features):
        raise ValueError("Manifest özellik adları benzersiz olmalı.")
    if feature_count != len(features):
        raise ValueError("Manifest özellik sayısı özellik sırasıyla uyuşmuyor.")
    if feature_order_hash(features) != expected_hash:
        raise ValueError("Özellik sırası hash değeri uyuşmuyor.")
    preprocessor = FoldPreprocessor(features, scale=False)
    clone(preprocessor)
    return preprocessor


def preprocessing_metadata(scenario: str, manifest: dict) -> dict:
    preprocessor = build_preprocessor(scenario, manifest)
    source = Path(inspect.getsourcefile(FoldPreprocessor)).resolve()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    repository_root = Path(__file__).resolve().parents[4]
    git_commit = subprocess.run(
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
    tracked_files_dirty = bool(tracked_status.strip())
    untracked_files_present = bool(untracked_files.strip())
    return {
        "data_version": manifest["data_version"],
        "feature_order_sha256": feature_order_hash(preprocessor.feature_list),
        "fold_preprocessor_sha256": source_hash,
        "preprocessor_module": f"{PREPROCESSOR_MODULE}.FoldPreprocessor",
        "scale": False,
        "git_commit": git_commit,
        "working_tree_dirty": tracked_files_dirty or untracked_files_present,
        "tracked_files_dirty": tracked_files_dirty,
        "untracked_files_present": untracked_files_present,
    }


def validate_cv_splits(
    timestamps,
    *,
    n_splits: int = 3,
    gap_hours: int = 0,
    manifest_hours=None,
    train_manifest=None,
    return_metadata: bool = False,
) -> list[tuple[np.ndarray, np.ndarray]] | tuple[
    list[tuple[np.ndarray, np.ndarray]], list[dict]
]:
    return hourly_time_splits(
        timestamps,
        manifest_hours=manifest_hours,
        train_manifest=train_manifest,
        n_splits=n_splits,
        gap_hours=gap_hours,
        return_metadata=return_metadata,
    )
