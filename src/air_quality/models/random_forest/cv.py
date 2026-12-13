"""Chronological cross-validation splits grouped by hour."""

from collections.abc import Mapping
from numbers import Number
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def _as_datetime_index(timestamps: Any) -> pd.DatetimeIndex:
    if isinstance(timestamps, (str, bytes, Mapping)):
        raise ValueError("timestamps must be a sequence of datetime values.")
    try:
        values = list(timestamps)
    except TypeError as error:
        raise ValueError("timestamps must be a sequence of datetime values.") from error
    if not values:
        raise ValueError("timestamps must not be empty.")
    if any(isinstance(value, (Number, bool, np.bool_)) for value in values):
        raise ValueError("timestamps must contain datetime values, not numeric values.")

    try:
        times = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("timestamps must contain valid datetime values.") from error
    if times.hasnans:
        raise ValueError("timestamps must not contain NaT values.")
    if times.tz is not None:
        raise ValueError("timestamps must be timezone-naive.")
    if not times.is_monotonic_increasing:
        raise ValueError("timestamps must be in chronological order.")
    if not times.equals(times.floor("h")):
        raise ValueError("timestamps must be aligned to exact hours.")
    return times


def hourly_time_splits(
    timestamps: Any,
    manifest_hours: Any = None,
    *,
    n_splits: int = 3,
    gap_hours: int = 0,
    train_manifest: Any = None,
    return_metadata: bool = False,
) -> list[tuple[np.ndarray, np.ndarray]] | tuple[
    list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]
]:
    """Split a full hourly manifest and return positional observed-row indices."""
    if (
        isinstance(n_splits, (bool, np.bool_))
        or not isinstance(n_splits, (int, np.integer))
        or n_splits < 2
    ):
        raise ValueError("n_splits must be an integer of at least 2.")
    if (
        isinstance(gap_hours, (bool, np.bool_))
        or not isinstance(gap_hours, (int, np.integer))
        or gap_hours < 0
    ):
        raise ValueError("gap_hours must be a non-negative integer.")

    if manifest_hours is not None and train_manifest is not None:
        raise ValueError("manifest_hours and train_manifest cannot both be provided.")
    manifest_input = manifest_hours if manifest_hours is not None else train_manifest
    has_manifest = manifest_input is not None
    times = _as_datetime_index(timestamps)

    if manifest_input is None:
        unique_hours = pd.DatetimeIndex(times.unique()).sort_values()
    elif isinstance(manifest_input, pd.DataFrame):
        if "datetime" not in manifest_input.columns:
            raise ValueError("Train manifest must contain a datetime column.")
        if "split" in manifest_input.columns:
            train_manifest_rows = manifest_input["split"].eq("train")
            if not train_manifest_rows.any():
                raise ValueError("Train manifest must contain train rows.")
            manifest_input = manifest_input.loc[train_manifest_rows, "datetime"]
        else:
            manifest_input = manifest_input["datetime"]
        unique_hours = _as_datetime_index(manifest_input)
    else:
        unique_hours = _as_datetime_index(manifest_input)

    if not unique_hours.is_unique:
        raise ValueError("Training manifest hours must be unique.")
    if len(unique_hours) <= n_splits:
        raise ValueError("n_splits must be smaller than the number of manifest hours.")
    if has_manifest and not (
        np.diff(unique_hours.to_numpy()) == np.timedelta64(1, "h")
    ).all():
        raise ValueError("Training manifest hours must be continuous.")

    row_hour_positions = unique_hours.get_indexer(times)
    if (row_hour_positions < 0).any():
        raise ValueError("Observed timestamps must exist inside the training manifest.")
    splitter = TimeSeriesSplit(n_splits=int(n_splits))
    splits = []
    fold_metadata = []
    for train_hour_positions, val_hour_positions in splitter.split(unique_hours):
        val_hours = unique_hours[val_hour_positions]
        cutoff = val_hours[0] - pd.Timedelta(int(gap_hours), unit="h")
        candidate_train_hours = unique_hours[train_hour_positions]
        eligible_train_positions = train_hour_positions[
            candidate_train_hours < cutoff
        ]

        train_indices = np.flatnonzero(
            np.isin(row_hour_positions, eligible_train_positions)
        )
        val_indices = np.flatnonzero(
            np.isin(row_hour_positions, val_hour_positions)
        )
        if train_indices.size == 0 or val_indices.size == 0:
            raise ValueError("gap_hours leaves a CV fold with an empty partition.")
        if np.intersect1d(train_indices, val_indices).size:
            raise ValueError("CV training and validation rows must be disjoint.")
        if np.intersect1d(
            row_hour_positions[train_indices],
            row_hour_positions[val_indices],
        ).size:
            raise ValueError("An hourly group cannot span both sides of a CV fold.")
        if times[train_indices].max() >= times[val_indices].min():
            raise ValueError("CV training hours must precede validation hours.")

        splits.append((train_indices, val_indices))
        train_times = times.take(train_indices)
        validation_times = times.take(val_indices)
        fold = {
            "fold": len(splits),
            "train_start": train_times.min().isoformat(),
            "train_end": train_times.max().isoformat(),
            "train_rows": int(len(train_indices)),
            "train_unique_hours": int(train_times.nunique()),
            "validation_start": validation_times.min().isoformat(),
            "validation_end": validation_times.max().isoformat(),
            "validation_rows": int(len(val_indices)),
            "validation_unique_hours": int(validation_times.nunique()),
            "time_axis": (
                "training_manifest_hours" if has_manifest else "observed_unique_hours"
            ),
        }
        if has_manifest:
            manifest_train_hours = unique_hours.take(eligible_train_positions)
            fold.update({
                "manifest_train_start": manifest_train_hours.min().isoformat(),
                "manifest_train_end": manifest_train_hours.max().isoformat(),
                "manifest_train_hour_count": int(len(manifest_train_hours)),
                "manifest_validation_start": val_hours.min().isoformat(),
                "manifest_validation_end": val_hours.max().isoformat(),
                "manifest_validation_hour_count": int(len(val_hours)),
            })
        fold_metadata.append(fold)
    if return_metadata:
        return splits, fold_metadata
    return splits
