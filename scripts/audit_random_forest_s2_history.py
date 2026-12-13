"""Read-only comparison of S2 historical features with raw observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OBSERVATIONS = ROOT / "data" / "interim" / "observations.csv"
DEFAULT_DATA_DIR = ROOT / "artifacts" / "s1_s2_modeling" / "02_preprocessed_data"
DATA_VERSION = "air_quality_s1_s2_v5_unimputed_pretransform_contract"
ABS_TOLERANCES = (1e-12, 1e-4)
HISTORY_FEATURES = (
    "PM10_lag_1", "PM10_lag_3", "SO2_lag_1", "NO2_lag_1", "NO2_lag_3",
    "CO_lag_1", "CO_lag_3", "O3_lag_1", "TEMP_lag_1", "PRES_lag_1",
    "DEWP_lag_1", "RAIN_lag_1", "WSPM_lag_1", "WSPM_lag_3",
    "wind_u_lag_1", "wind_v_lag_1", "RH_lag_1",
    "PM2.5_lag_1", "PM2.5_lag_1_missing",
    "PM2.5_lag_2", "PM2.5_lag_2_missing",
    "PM2.5_lag_3", "PM2.5_lag_3_missing",
    "PM2.5_lag_6", "PM2.5_lag_6_missing",
    "PM2.5_lag_12", "PM2.5_lag_12_missing",
    "PM2.5_lag_24", "PM2.5_lag_24_missing",
    "PM2.5_roll_mean_3", "PM2.5_roll_std_3",
    "PM2.5_roll_mean_6", "PM2.5_roll_std_6",
    "PM2.5_roll_mean_12", "PM2.5_roll_std_12",
    "PM2.5_roll_mean_24", "PM2.5_roll_std_24", "PM2.5_diff_1_2",
)
DIRECT_LAGS = {
    "PM10_lag_1": ("PM10", 1),
    "PM10_lag_3": ("PM10", 3),
    "SO2_lag_1": ("SO2", 1),
    "NO2_lag_1": ("NO2", 1),
    "NO2_lag_3": ("NO2", 3),
    "CO_lag_1": ("CO", 1),
    "CO_lag_3": ("CO", 3),
    "O3_lag_1": ("O3", 1),
    "TEMP_lag_1": ("TEMP", 1),
    "PRES_lag_1": ("PRES", 1),
    "DEWP_lag_1": ("DEWP", 1),
    "RAIN_lag_1": ("RAIN", 1),
    "WSPM_lag_1": ("WSPM", 1),
    "WSPM_lag_3": ("WSPM", 3),
}
WIND_DIRECTIONS = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}
HASH_FILES = (
    "observations.csv",
    "tuning_contract_manifest.json",
    "split_manifest.csv",
    "S2_X_train_raw_pretransform.parquet",
    "S2_X_val_raw_pretransform.parquet",
    "keys_train.parquet",
    "keys_val.parquet",
)
RAW_COLUMNS = (
    "station", "datetime", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM",
)


class AuditError(ValueError):
    """Raised when an input violates the audit contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_raw_interval(
    path: Path,
    allowed_hours: pd.DatetimeIndex,
) -> pd.DataFrame:
    date_column = pd.read_csv(
        path,
        usecols=["datetime"],
        dtype={"datetime": "string"},
    )["datetime"]
    dates = pd.DatetimeIndex(pd.to_datetime(date_column, errors="raise"))
    keep_rows = dates.isin(allowed_hours)
    if not keep_rows.any():
        raise AuditError("No raw observations fall inside the train/validation range.")

    def skip_row(line_number: int) -> bool:
        return line_number > 0 and not bool(keep_rows[line_number - 1])

    raw = pd.read_csv(
        path,
        usecols=list(RAW_COLUMNS),
        skiprows=skip_row,
        low_memory=False,
    )
    raw["datetime"] = pd.to_datetime(raw["datetime"], errors="raise")
    if len(raw) != int(keep_rows.sum()):
        raise AuditError("Raw observation selection did not preserve the selected rows.")
    if not raw["datetime"].isin(allowed_hours).all():
        raise AuditError("Raw observations outside train/validation were selected.")
    return raw


def _validate_time_axis(values: pd.Series, name: str) -> pd.DatetimeIndex:
    times = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if times.empty or times.hasnans or times.tz is not None:
        raise AuditError(f"{name} must contain timezone-naive timestamps.")
    if not times.is_unique or not times.is_monotonic_increasing:
        raise AuditError(f"{name} timestamps must be unique and chronological.")
    if not times.equals(times.floor("h")):
        raise AuditError(f"{name} timestamps must be aligned to exact hours.")
    if len(times) > 1 and not (
        np.diff(times.to_numpy(dtype="datetime64[ns]")) == np.timedelta64(1, "h")
    ).all():
        raise AuditError(f"{name} timestamps must be continuous hourly values.")
    return times


def _history_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    source = raw.copy()
    for column in (
        "PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES",
        "DEWP", "RAIN", "WSPM",
    ):
        source[column] = pd.to_numeric(source[column], errors="raise").astype(
            np.float64
        )

    if source["station"].isna().any():
        raise AuditError("Raw observations contain a missing station.")
    if source.duplicated(["station", "datetime"]).any():
        raise AuditError("Raw observations contain duplicate station/datetime keys.")
    station_ordered = source.groupby("station", sort=False)["datetime"].apply(
        lambda values: values.is_monotonic_increasing
    )
    if not station_ordered.all():
        raise AuditError("Raw observations are not chronological within each station.")

    source = source.sort_values(["station", "datetime"]).reset_index(drop=True)
    elapsed = (
        source.groupby("station", sort=False)["datetime"]
        .diff()
        .dropna()
        .to_numpy(dtype="timedelta64[ns]")
    )
    if not (elapsed == np.timedelta64(1, "h")).all():
        raise AuditError("Raw station histories contain missing or non-hourly records.")

    temperature = source["TEMP"]
    dewpoint = source["DEWP"]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        saturation_temp = 6.112 * np.exp((17.67 * temperature) / (temperature + 243.5))
        saturation_dew = 6.112 * np.exp((17.67 * dewpoint) / (dewpoint + 243.5))
        source["__RH"] = np.clip((saturation_dew / saturation_temp) * 100.0, 0.0, 100.0)

    wind_direction = source["wd"].astype("string")
    radians = np.deg2rad(wind_direction.map(WIND_DIRECTIONS))
    source["__wind_u"] = -source["WSPM"] * np.sin(radians)
    source["__wind_v"] = -source["WSPM"] * np.cos(radians)

    groups = source.groupby("station", sort=False)
    expected = pd.DataFrame(index=source.index)
    missing_sources: dict[str, pd.Series] = {}
    for feature, (column, lag) in DIRECT_LAGS.items():
        expected[feature] = groups[column].shift(lag)
        source_exists = groups["datetime"].shift(lag).notna()
        missing_sources[feature] = expected[feature].isna() & source_exists

    for feature, column in (
        ("wind_u_lag_1", "__wind_u"),
        ("wind_v_lag_1", "__wind_v"),
        ("RH_lag_1", "__RH"),
    ):
        expected[feature] = groups[column].shift(1)
        source_exists = groups["datetime"].shift(1).notna()
        if feature == "RH_lag_1":
            raw_missing = groups["TEMP"].shift(1).isna() | groups["DEWP"].shift(1).isna()
        else:
            raw_missing = groups["wd"].shift(1).isna() | groups["WSPM"].shift(1).isna()
        missing_sources[feature] = raw_missing & source_exists

    pm25 = groups["PM2.5"]
    for lag in (1, 2, 3, 6, 12, 24):
        feature = f"PM2.5_lag_{lag}"
        lagged = pm25.shift(lag)
        expected[feature] = lagged
        source_exists = groups["datetime"].shift(lag).notna()
        missing_sources[feature] = lagged.isna() & source_exists
        missing_flag = f"{feature}_missing"
        expected[missing_flag] = lagged.isna().astype(np.int8)
        missing_sources[missing_flag] = missing_sources[feature]

    for window in (3, 6, 12, 24):
        shifted = pm25.transform(lambda values: values.shift(1))
        expected[f"PM2.5_roll_mean_{window}"] = (
            shifted.groupby(source["station"], sort=False)
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .sort_index()
        )
        expected[f"PM2.5_roll_std_{window}"] = (
            shifted.groupby(source["station"], sort=False)
            .rolling(window=window, min_periods=1)
            .std()
            .reset_index(level=0, drop=True)
            .sort_index()
        )
        source_missing = groups["PM2.5"].transform(
            lambda values: (
                values.isna()
                .shift(1, fill_value=False)
                .rolling(window=window, min_periods=1)
                .sum()
                .gt(0)
            )
        )
        missing_sources[f"PM2.5_roll_mean_{window}"] = source_missing
        missing_sources[f"PM2.5_roll_std_{window}"] = source_missing

    expected["PM2.5_diff_1_2"] = expected["PM2.5_lag_1"] - expected["PM2.5_lag_2"]
    missing_sources["PM2.5_diff_1_2"] = (
        missing_sources["PM2.5_lag_1"] | missing_sources["PM2.5_lag_2"]
    )
    if expected.columns.tolist() != list(HISTORY_FEATURES):
        raise AuditError("The audit feature definitions differ from the expected contract.")
    if np.isinf(expected.to_numpy(dtype=np.float64)).any():
        raise AuditError("Expected historical features contain infinite values.")
    features = pd.concat(
        [source[["station", "datetime"]], expected],
        axis=1,
    )
    return features, missing_sources


def _key_index(keys: pd.DataFrame, split: str) -> pd.MultiIndex:
    required = {"station", "datetime"}
    if not required.issubset(keys.columns):
        raise AuditError(f"keys_{split} must contain station and datetime columns.")
    if keys["station"].isna().any():
        raise AuditError(f"keys_{split} contains a missing station.")
    times = pd.to_datetime(keys["datetime"], errors="raise")
    if times.isna().any() or getattr(times.dt, "tz", None) is not None:
        raise AuditError(f"keys_{split} contains invalid timestamps.")
    if not times.equals(times.dt.floor("h")):
        raise AuditError(f"keys_{split} timestamps must be aligned to exact hours.")
    if "split" in keys and not keys["split"].eq(split).all():
        raise AuditError(f"keys_{split} has incorrect split labels.")
    index = pd.MultiIndex.from_arrays(
        [keys["station"].to_numpy(), times.to_numpy()],
        names=["station", "datetime"],
    )
    if index.has_duplicates:
        raise AuditError(f"keys_{split} contains duplicate station/datetime keys.")
    return index


def _compare_feature(
    expected: pd.Series,
    actual: pd.Series,
    source_missing: pd.Series,
) -> dict[str, int | float]:
    expected_values = pd.to_numeric(expected, errors="raise").to_numpy(dtype=np.float64)
    actual_values = pd.to_numeric(actual, errors="raise").to_numpy(dtype=np.float64)
    if np.isinf(expected_values).any() or np.isinf(actual_values).any():
        raise AuditError("Compared features contain infinite values.")

    expected_nan = np.isnan(expected_values)
    actual_nan = np.isnan(actual_values)
    nan_mismatch = expected_nan != actual_nan
    finite_pair = ~expected_nan & ~actual_nan
    differences = np.zeros(expected_values.size, dtype=np.float64)
    differences[finite_pair] = np.abs(
        expected_values[finite_pair] - actual_values[finite_pair]
    )
    exact_match = (expected_nan & actual_nan) | (finite_pair & (differences == 0))
    return {
        "compared_rows": int(expected_values.size),
        "exact_matches": int(exact_match.sum()),
        "different_gt_1e-12": int((finite_pair & (differences > ABS_TOLERANCES[0])).sum()),
        "different_gt_1e-4": int((finite_pair & (differences > ABS_TOLERANCES[1])).sum()),
        "nan_mismatches": int(nan_mismatch.sum()),
        "max_absolute_difference": (
            float(differences[finite_pair].max()) if finite_pair.any() else 0.0
        ),
        "raw_source_missing_rows": int(source_missing.sum()),
        "filled_when_expected_missing": int((expected_nan & ~actual_nan).sum()),
    }


def _gb_hash_checks(repository_root: Path, actual_hashes: dict[str, str]) -> list[dict[str, Any]]:
    metrics_dir = repository_root / "results" / "metrics"
    metadata_files = sorted(metrics_dir.glob("*.json"))
    checks = []
    for path in metadata_files:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        run_id = str(metadata.get("run_id", ""))
        if not (run_id.startswith("gb_") or run_id.startswith("gradient_boosting_")):
            continue
        recorded = metadata.get("input_sha256", {})
        checks.append({
            "metadata_file": str(path.relative_to(repository_root)),
            "files": {
                name: (
                    "match" if recorded.get(name) == digest
                    else "mismatch" if name in recorded
                    else "not_recorded"
                )
                for name, digest in actual_hashes.items()
            },
        })
    return checks


def run_audit(observations_path: Path, data_dir: Path) -> dict[str, Any]:
    manifest_path = data_dir / "tuning_contract_manifest.json"
    split_manifest_path = data_dir / "split_manifest.csv"
    input_paths = {
        "observations.csv": observations_path,
        "tuning_contract_manifest.json": manifest_path,
        "split_manifest.csv": split_manifest_path,
        "S2_X_train_raw_pretransform.parquet": data_dir / "S2_X_train_raw_pretransform.parquet",
        "S2_X_val_raw_pretransform.parquet": data_dir / "S2_X_val_raw_pretransform.parquet",
        "keys_train.parquet": data_dir / "keys_train.parquet",
        "keys_val.parquet": data_dir / "keys_val.parquet",
    }
    missing_paths = [str(path) for path in input_paths.values() if not path.is_file()]
    if missing_paths:
        raise AuditError("Required audit inputs are missing: " + ", ".join(missing_paths))
    hashes = {name: _sha256(input_paths[name]) for name in HASH_FILES}

    contract = json.loads(manifest_path.read_text(encoding="utf-8"))
    if contract.get("data_version") != DATA_VERSION:
        raise AuditError("Unexpected data package version.")
    feature_order = contract.get("s2_pretransform_feature_order")
    if not isinstance(feature_order, list) or not all(
        isinstance(name, str) for name in feature_order
    ):
        raise AuditError("The contract has no valid S2 feature order.")
    feature_digest = hashlib.sha256(
        json.dumps(feature_order, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if feature_digest != contract.get("s2_feature_order_sha256"):
        raise AuditError("S2 feature order hash does not match the contract.")

    historical_in_manifest = [
        name for name in feature_order
        if "_lag_" in name or "_roll_" in name or "_diff_" in name
    ]
    missing_history = sorted(set(HISTORY_FEATURES) - set(historical_in_manifest))
    extra_history = sorted(set(historical_in_manifest) - set(HISTORY_FEATURES))
    if missing_history or extra_history or len(historical_in_manifest) != 38:
        raise AuditError(
            f"Historical feature contract mismatch; missing={missing_history}, "
            f"unreviewed={extra_history}."
        )

    split_manifest = pd.read_csv(
        split_manifest_path,
        usecols=["datetime", "split"],
    )
    split_manifest["datetime"] = pd.to_datetime(
        split_manifest["datetime"], errors="raise"
    )
    if split_manifest["datetime"].duplicated().any():
        raise AuditError("split_manifest.csv contains duplicate hours.")
    train_axis = _validate_time_axis(
        split_manifest.loc[split_manifest["split"].eq("train"), "datetime"],
        "train manifest",
    )
    validation_axis = _validate_time_axis(
        split_manifest.loc[
            split_manifest["split"].isin(["validation", "val"]), "datetime"
        ],
        "validation manifest",
    )
    if train_axis.max() >= validation_axis.min():
        raise AuditError("Train and validation manifest periods overlap.")
    allowed_hours = train_axis.append(validation_axis)

    raw = _read_raw_interval(observations_path, allowed_hours)
    raw = raw.sort_values(["station", "datetime"]).reset_index(drop=True)
    feature_frame, source_missing = _history_frame(raw)
    split_by_time = split_manifest.set_index("datetime")["split"]
    raw_split = raw["datetime"].map(split_by_time)
    if raw_split.isna().any():
        raise AuditError("Raw observations do not map to the train/validation manifest.")
    eligible_keys = raw.loc[raw["PM2.5"].notna(), ["station", "datetime"]].copy()
    eligible_keys["split"] = raw_split.loc[eligible_keys.index].to_numpy()
    eligible_keys = eligible_keys.loc[
        eligible_keys["split"].isin(["train", "validation", "val"])
    ]
    feature_index = pd.MultiIndex.from_frame(
        feature_frame[["station", "datetime"]]
    )
    if feature_index.has_duplicates:
        raise AuditError("Raw historical feature keys are not unique.")
    feature_values = feature_frame.set_index(["station", "datetime"])
    missing_source_by_feature = {
        name: pd.Series(values.to_numpy(), index=feature_index)
        for name, values in source_missing.items()
    }

    split_results = {}
    for split, x_name, key_name in (
        ("train", "S2_X_train_raw_pretransform.parquet", "keys_train.parquet"),
        ("validation", "S2_X_val_raw_pretransform.parquet", "keys_val.parquet"),
    ):
        X = pd.read_parquet(input_paths[x_name])
        keys = pd.read_parquet(input_paths[key_name])
        if X.columns.tolist() != feature_order:
            raise AuditError(f"{x_name} columns differ from the S2 contract.")
        if len(X) != len(keys):
            raise AuditError(f"{split} feature and key row counts differ.")
        package_index = _key_index(keys, split)
        expected_key_rows = eligible_keys.loc[eligible_keys["split"].eq(split)]
        expected_index = pd.MultiIndex.from_frame(
            expected_key_rows[["station", "datetime"]]
        )
        absent = expected_index.difference(package_index)
        unexpected = package_index.difference(expected_index)
        if len(absent) or len(unexpected) or len(package_index) != len(expected_index):
            raise AuditError(
                f"{split} package keys differ from eligible raw station/time rows "
                f"(missing={len(absent)}, unexpected={len(unexpected)})."
            )

        aligned_expected = feature_values.reindex(package_index)
        if aligned_expected[list(HISTORY_FEATURES)].isna().all(axis=None):
            raise AuditError(f"{split} expected history alignment is empty.")
        rows = {}
        for name in HISTORY_FEATURES:
            actual = pd.to_numeric(X[name], errors="raise")
            rows[name] = _compare_feature(
                aligned_expected[name],
                actual,
                missing_source_by_feature[name].reindex(package_index).fillna(False),
            )
        split_results[split] = {
            "rows": int(len(X)),
            "features": rows,
        }

    actual_hashes = hashes
    gb_hash_checks = _gb_hash_checks(ROOT, actual_hashes)
    value_failures = [
        f"{split}:{feature}"
        for split, result in split_results.items()
        for feature, metrics in result["features"].items()
        if metrics["nan_mismatches"] or metrics["different_gt_1e-4"]
    ]
    return {
        "audit_passed": not value_failures,
        "value_failures": value_failures,
        "data_version": contract["data_version"],
        "source_notebook_declared": contract.get("source_notebook"),
        "allow_boundary_history": contract.get("allow_boundary_history"),
        "raw_observations_in_train_validation_range": int(len(raw)),
        "target_eligible_rows": int(len(eligible_keys)),
        "train_manifest_hours": int(len(train_axis)),
        "validation_manifest_hours": int(len(validation_axis)),
        "history_feature_count": len(HISTORY_FEATURES),
        "absolute_tolerances": list(ABS_TOLERANCES),
        "tolerance_note": "Both thresholds are absolute, not relative.",
        "input_sha256": hashes,
        "gradient_boosting_metadata_hash_checks": gb_hash_checks,
        "splits": split_results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_audit(args.observations, args.data_dir)
    except (AuditError, OSError, ValueError, KeyError, pd.errors.ParserError) as error:
        print(f"AUDIT FAILED: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if not result["audit_passed"]:
        print(
            "AUDIT FAILED: tolerances exceeded for "
            + ", ".join(result["value_failures"]),
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
