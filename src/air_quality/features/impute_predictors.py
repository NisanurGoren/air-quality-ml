"""Training-only median imputation for the canonical observation layer."""

import numpy as np
import pandas as pd

from air_quality.data.audit_data import MEASUREMENTS, TARGET


NUMERIC_PREDICTORS = tuple(column for column in MEASUREMENTS if column != TARGET)
MISSING_INDICATORS = tuple(f"{column}_missing" for column in NUMERIC_PREDICTORS)
MODEL_INPUT_COLUMNS = (*NUMERIC_PREDICTORS, *MISSING_INDICATORS, "wd")
WIND_MISSING = "__MISSING__"
PARTITION_ORDER = {"train": 0, "validation": 1, "test": 2}
MISSING_TOKENS = {"NA", ""}


def _require_columns(frame, columns, context):
    if not frame.columns.is_unique:
        raise ValueError(f"{context} has duplicate column names")
    absent = [column for column in columns if column not in frame.columns]
    if absent:
        raise ValueError(f"{context} is missing required columns: {', '.join(absent)}")


def _is_missing(series):
    missing = series.isna()
    if pd.api.types.is_numeric_dtype(series.dtype):
        return missing
    return missing | series.astype("string").str.strip().isin(MISSING_TOKENS)


def _hour_keys(series, context):
    try:
        keys = pd.DatetimeIndex(pd.to_datetime(series, format="ISO8601", errors="raise"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} datetime must contain valid recorded hours") from error
    if keys.tz is not None or keys.hasnans or not (keys == keys.floor("h")).all():
        raise ValueError(f"{context} datetime must contain complete, timezone-naive recorded hours")
    return keys.as_unit("ns")


def _observation_keys(observations):
    _require_columns(observations, ("station", "datetime", "No"), "Observations")
    if _is_missing(observations["station"]).any() or _is_missing(observations["No"]).any():
        raise ValueError("Observations must have station and source No on every row")
    hours = _hour_keys(observations["datetime"], "Observation")
    keys = pd.MultiIndex.from_arrays([observations["station"], hours])
    if keys.has_duplicates:
        raise ValueError("Observations contain duplicate (station, datetime) keys")
    return hours


def _training_rows(hours, manifest):
    if manifest is None:
        raise ValueError("A chronological split manifest is required to fit")
    _require_columns(manifest, ("datetime", "split"), "Manifest")
    manifest_hours = _hour_keys(manifest["datetime"], "Manifest")
    if not manifest_hours.is_unique:
        raise ValueError("Manifest must assign each datetime exactly once")
    split = pd.Series(manifest["split"].to_numpy(), index=manifest_hours)
    if set(split) != set(PARTITION_ORDER):
        raise ValueError("Manifest must contain nonempty train, validation, and test partitions")
    if not split.sort_index().map(PARTITION_ORDER).is_monotonic_increasing:
        raise ValueError("Manifest partitions must be chronological: train, validation, test")
    if not manifest_hours.sort_values().equals(hours.unique().sort_values()):
        raise ValueError("Manifest datetime coverage must match the observation datetime grid")
    return split.reindex(hours).eq("train").to_numpy(dtype=bool)


def _indicator(series):
    if not series.isin([0, 1, "0", "1"]).all():
        raise ValueError(f"{series.name} must contain a binary indicator on every row")
    return series.isin([1, "1"])


def _checked_missing(observations, column):
    missing = _is_missing(observations[column])
    indicator = f"{column}_missing"
    if not np.array_equal(missing, _indicator(observations[indicator])):
        raise ValueError(f"{indicator} disagrees with the original {column} missing values")
    return missing


def _numeric(series, missing):
    try:
        values = pd.to_numeric(series.mask(missing), errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{series.name} requires numeric observed values") from error
    if not np.isfinite(values[~missing].to_numpy(dtype="float64")).all():
        raise ValueError(f"{series.name} requires finite observed values")
    return values


def target_eligibility(observations):
    """Use the original target_observed indicator as a positional training/scoring mask."""
    _require_columns(observations, (TARGET, "target_observed"), "Observations")
    eligible = _indicator(observations["target_observed"])
    missing = _is_missing(observations[TARGET])
    if not np.array_equal(eligible, ~missing):
        raise ValueError("target_observed disagrees with the original PM2.5 availability")
    _numeric(observations[TARGET], missing)
    return eligible


def model_inputs(observations, *, columns):
    """Project an explicitly chosen set of original predictors, masks, or wind direction."""
    columns = tuple(columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Request a nonempty list of distinct model input columns")
    forbidden = [column for column in columns if column not in MODEL_INPUT_COLUMNS]
    if forbidden:
        raise ValueError(f"Columns outside the model input allowlist: {', '.join(map(str, forbidden))}")
    _require_columns(observations, columns, "Observations")
    return observations.loc[:, list(columns)].copy()


class StationMedianImputer:
    """Fit from an external hourly split manifest and transform original observations."""

    def __init__(self):
        self.pooled_medians_ = None
        self.station_medians_ = None

    def fit(self, observations, *, manifest):
        """Fit from observed numeric predictors in the manifest's train partition."""
        hours = _observation_keys(observations)
        _require_columns(observations, (*NUMERIC_PREDICTORS, *MISSING_INDICATORS), "Observations")
        training = observations.iloc[_training_rows(hours, manifest)]

        values = pd.DataFrame({
            column: _numeric(training[column], _checked_missing(training, column))
            for column in NUMERIC_PREDICTORS
        })
        pooled = values.median()
        unavailable = pooled.index[pooled.isna()].tolist()
        if unavailable:
            raise ValueError(f"No observed training values for predictors: {', '.join(unavailable)}")
        station = values.groupby(training["station"].to_numpy(), sort=True).median()
        self.pooled_medians_, self.station_medians_ = pooled, station
        return self

    def transform(self, observations):
        """Fill original numeric and wind gaps while preserving target and row metadata."""
        if self.pooled_medians_ is None:
            raise RuntimeError("Fit the imputer using a chronological manifest before transforming")
        _observation_keys(observations)
        _require_columns(observations, (*NUMERIC_PREDICTORS, *MISSING_INDICATORS, "wd"), "Observations")
        target_eligibility(observations)
        result = observations.copy()

        for column in NUMERIC_PREDICTORS:
            original = observations[column]
            missing = _checked_missing(observations, column)
            _numeric(original, missing)
            if missing.any():
                replacements = observations.loc[missing, "station"].map(self.station_medians_[column])
                replacements = replacements.fillna(self.pooled_medians_[column])
                # CSV numeric columns with gaps normally use float64. Preserve mixed or
                # exact source representations when their dtype cannot hold a fractional median.
                updated = original.copy() if original.dtype in (np.dtype("float64"), pd.Float64Dtype()) else original.astype(object)
                updated.iloc[missing.to_numpy()] = replacements.to_numpy()
                result[column] = updated

        wind = observations["wd"]
        if wind.eq(WIND_MISSING).any():
            raise ValueError(f"Original wind direction already contains the reserved category {WIND_MISSING}")
        wind_missing = _is_missing(wind)
        if wind_missing.any():
            filled = wind.astype(object)
            filled.iloc[wind_missing.to_numpy()] = WIND_MISSING
            result["wd"] = filled
        return result
