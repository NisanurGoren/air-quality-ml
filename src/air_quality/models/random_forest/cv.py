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
    *,
    n_splits: int = 3,
    gap_hours: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split chronological hourly groups and return positional row indices."""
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

    times = _as_datetime_index(timestamps)
    unique_hours = pd.DatetimeIndex(times.unique())
    if len(unique_hours) <= n_splits:
        raise ValueError("n_splits must be smaller than the number of unique hours.")

    row_hour_positions = unique_hours.get_indexer(times)
    splitter = TimeSeriesSplit(n_splits=int(n_splits))
    splits = []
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
    return splits
