"""Audit the original Beijing station CSVs using only the Python standard library."""

import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from itertools import pairwise
from math import fsum, isfinite, sqrt
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIR = ROOT / "data" / "raw"
# The published audit records the original UCI archive directory name.
ARCHIVE_DIRECTORY = "PRSA_Data_20130301-20170228"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality"
STATIONS = (
    "Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
    "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong",
)
DATE_FIELDS = ("year", "month", "day", "hour")
INTEGER_FIELDS = ("No", *DATE_FIELDS)
POLLUTANTS = ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3")
MEASUREMENTS = (*POLLUTANTS, "TEMP", "PRES", "DEWP", "RAIN", "WSPM")
NUMERIC = (*INTEGER_FIELDS, *MEASUREMENTS)
COLUMNS = (*NUMERIC[:-1], "wd", "WSPM", "station")
UNITS = dict.fromkeys(POLLUTANTS, "µg/m³") | {
    "TEMP": "°C", "PRES": "hPa", "DEWP": "°C", "RAIN": "mm", "WSPM": "m/s",
}
NONNEGATIVE = frozenset((*POLLUTANTS, "PRES", "RAIN", "WSPM"))
TARGET = "PM2.5"
START = datetime(2013, 3, 1)
END = datetime(2017, 2, 28, 23)
HOUR = timedelta(hours=1)
EXPECTED_HOURS = frozenset(START + offset * HOUR for offset in range((END - START) // HOUR + 1))
INTEGER_TOKEN = re.compile(r"[+-]?[0-9]+")


def percent(count, total):
    return 100 * count / total if total else None


def iso(timestamp):
    return timestamp.isoformat(sep=" ", timespec="minutes") if timestamp else None


def hour_runs(hours):
    """Return inclusive ranges of consecutive hours in chronological order."""
    runs = []
    start = end = None
    for timestamp in sorted(hours):
        if end is None or timestamp - end != HOUR:
            if end is not None:
                runs.append((start, end))
            start = timestamp
        end = timestamp
    if end is not None:
        runs.append((start, end))
    return [
        {"start": iso(start), "end": iso(end), "hours": (end - start) // HOUR + 1}
        for start, end in runs
    ]


def parse_number(column, token):
    if column in INTEGER_FIELDS:
        if not INTEGER_TOKEN.fullmatch(token):
            raise ValueError("expected integer")
        return int(token)
    value = float(token)
    if not isfinite(value):
        raise ValueError("expected finite measurement")
    return value


def scan_file(path, station, raw_records, repeated_raw_records, hour_keys, target_missing_keys):
    """Read one source as raw CSV fields and collect audit counts and numeric samples."""
    numbers = {column: [] for column in NUMERIC}
    counts = Counter()
    missing_na, missing_blank, invalid_numeric = Counter(), Counter(), Counter()
    station_labels, wind_directions = Counter(), Counter()
    timestamps = []
    max_target = None

    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        if tuple(next(reader, [])) != COLUMNS:
            raise ValueError(f"{path.name} has an unexpected header or column order")

        for fields in reader:
            if len(fields) != len(COLUMNS):
                raise ValueError(f"{path.name}:{reader.line_num} has {len(fields)} fields, expected {len(COLUMNS)}")
            counts["rows"] += 1
            raw_key = repr(fields)
            if raw_key in raw_records:
                counts["duplicate_full_rows"] += 1
                repeated_raw_records.add(raw_key)
            raw_records.add(raw_key)

            row = dict(zip(COLUMNS, fields))
            na_columns = {name for name, token in row.items() if token.strip() == "NA"}
            blank_columns = {name for name, token in row.items() if not token.strip()}
            missing_na.update(na_columns)
            missing_blank.update(blank_columns)
            missing = na_columns | blank_columns
            counts["rows_with_missing"] += bool(missing)

            values = {}
            for column in NUMERIC:
                if column in missing:
                    continue
                try:
                    value = parse_number(column, row[column].strip())
                except ValueError:
                    invalid_numeric[column] += 1
                    continue
                numbers[column].append(value)
                values[column] = value

            label = row["station"]
            if "station" not in missing:
                station_labels[label] += 1
            counts["station_label_mismatches"] += label != station
            if "wd" not in missing:
                wind_directions[row["wd"]] += 1

            try:
                timestamp = datetime(*(values[column] for column in DATE_FIELDS))
            except (KeyError, ValueError, OverflowError):
                timestamp = None
                counts["invalid_timestamp_rows"] += 1
            if timestamp is not None:
                timestamps.append(timestamp)
                counts["out_of_period_rows"] += timestamp not in EXPECTED_HOURS
                if "station" not in missing:
                    hour_keys[label][timestamp] += 1
                    if TARGET in missing:
                        target_missing_keys[label][timestamp] += 1
            counts["unkeyable_rows"] += timestamp is None or "station" in missing

            if TARGET in values:
                pm25 = values[TARGET]
                if max_target is None or pm25 > max_target["value"]:
                    max_target = {"value": pm25, "timestamp": iso(timestamp), "source_row_no": values.get("No")}
                if "PM10" in values:
                    counts["paired_pm_rows"] += 1
                    counts["pm25_above_pm10"] += pm25 > values["PM10"]

    counts["out_of_order_rows"] = sum(current < previous for previous, current in pairwise(timestamps))
    return {
        "station": station,
        "file": path.name,
        "columns": len(COLUMNS),
        "rows": counts["rows"],
        "station_labels": dict(sorted(station_labels.items())),
        "wind_directions": dict(sorted(wind_directions.items())),
        "missing_na": {column: missing_na[column] for column in COLUMNS},
        "missing_blank": {column: missing_blank[column] for column in COLUMNS},
        "invalid_numeric": {column: invalid_numeric[column] for column in NUMERIC},
        "negative_values": {column: sum(value < 0 for value in numbers[column]) for column in NUMERIC},
        "nonpositive_pressure": sum(value <= 0 for value in numbers["PRES"]),
        "rows_with_missing": counts["rows_with_missing"],
        "duplicate_full_rows": counts["duplicate_full_rows"],
        "station_label_mismatches": counts["station_label_mismatches"],
        "invalid_timestamp_rows": counts["invalid_timestamp_rows"],
        "out_of_period_rows": counts["out_of_period_rows"],
        "out_of_order_rows": counts["out_of_order_rows"],
        "unkeyable_rows": counts["unkeyable_rows"],
        "first_valid_timestamp_in_file": iso(min(timestamps, default=None)),
        "last_valid_timestamp_in_file": iso(max(timestamps, default=None)),
        "pm25_maximum": max_target,
        "pm25_zero": numbers[TARGET].count(0),
        "paired_pm_rows": counts["paired_pm_rows"],
        "pm25_above_pm10": counts["pm25_above_pm10"],
    }, numbers


def percentile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def describe(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return dict.fromkeys(("mean", "std", "min", "q1", "median", "q3", "p95", "p99", "max")) | {"count": 0}
    mean = fsum(ordered) / n
    return {
        "count": n,
        "mean": mean,
        "std": sqrt(fsum((value - mean) ** 2 for value in ordered) / (n - 1)) if n > 1 else None,
        "min": ordered[0],
        "q1": percentile(ordered, 0.25),
        "median": percentile(ordered, 0.5),
        "q3": percentile(ordered, 0.75),
        "p95": percentile(ordered, 0.95),
        "p99": percentile(ordered, 0.99),
        "max": ordered[-1],
    }


def count_outliers(values, lower, upper):
    if lower is None or upper is None:
        return None, None
    return sum(value < lower for value in values), sum(value > upper for value in values)


def screen_outliers(column, values, statistics):
    # Dry hours dominate RAIN. Compare positive intensities on their own distribution.
    if column == "RAIN":
        values = [value for value in values if value > 0]
        statistics = describe(values)
    q1, q3 = statistics["q1"], statistics["q3"]
    lower = upper = None
    if q1 is not None and q3 > q1:
        spread = q3 - q1
        lower, upper = q1 - 1.5 * spread, q3 + 1.5 * spread
    below, above = count_outliers(values, lower, upper)
    return {
        "basis": "positive rainfall only" if column == "RAIN" else "all finite measurements",
        "count_screened": len(values) if lower is not None else 0,
        "count_eligible": len(values),
        "q1": q1,
        "q3": q3,
        "lower_fence": lower,
        "upper_fence": upper,
        "below_fence": below,
        "above_fence": above,
        "outlier_pct": percent(below + above, len(values)) if below is not None else None,
    }


def missing_summary(data):
    rows = data["rows"]
    return {
        column: {
            "missing_count": data["missing_na"][column] + data["missing_blank"][column],
            "missing_pct": percent(data["missing_na"][column] + data["missing_blank"][column], rows),
            "na_count": data["missing_na"][column],
            "blank_count": data["missing_blank"][column],
        }
        for column in COLUMNS
    }


def audit(source_dir):
    expected_files = {f"PRSA_Data_{station}_20130301-20170228.csv": station for station in STATIONS}
    actual_files = {path.name: path for path in source_dir.iterdir() if path.is_file() and path.suffix.lower() == ".csv"}
    if actual_files.keys() != expected_files.keys():
        absent = sorted(expected_files.keys() - actual_files.keys())
        unexpected = sorted(actual_files.keys() - expected_files.keys())
        raise ValueError(f"Station CSV inventory mismatch. Missing files {absent}. Unexpected files {unexpected}.")

    raw_records, repeated_raw_records = set(), set()
    hour_keys, target_missing_keys = defaultdict(Counter), defaultdict(Counter)
    scans = [
        scan_file(actual_files[name], station, raw_records, repeated_raw_records, hour_keys, target_missing_keys)
        for name, station in expected_files.items()
    ]
    del raw_records
    station_profiles = [profile for profile, _ in scans]
    combined = {column: [value for _, numbers in scans for value in numbers[column]] for column in NUMERIC}
    statistics = {column: describe(values) for column, values in combined.items()}
    outliers = {column: screen_outliers(column, combined[column], statistics[column]) for column in MEASUREMENTS}
    target_screen = outliers[TARGET]

    for profile, numbers in scans:
        station = profile["station"]
        keys = hour_keys[station]
        observed = EXPECTED_HOURS.intersection(keys)
        missing_target_hours = {hour for hour in observed if target_missing_keys[station][hour] == keys[hour]}
        target_runs = hour_runs(missing_target_hours)
        missing = missing_summary(profile)
        below, above = count_outliers(numbers[TARGET], target_screen["lower_fence"], target_screen["upper_fence"])
        profile.update({
            "missing_by_column": missing,
            "missing_cells": sum(item["missing_count"] for item in missing.values()),
            "invalid_negative_measurements": sum(profile["negative_values"][column] for column in NONNEGATIVE),
            "duplicate_station_hour_rows": sum(count - 1 for count in keys.values()),
            "duplicate_station_hour_groups": sum(count > 1 for count in keys.values()),
            "expected_hour_count": len(EXPECTED_HOURS),
            "observed_expected_hours": len(observed),
            "missing_hour_count": len(EXPECTED_HOURS) - len(observed),
            "missing_hour_ranges": hour_runs(EXPECTED_HOURS - observed),
            "pm25_numeric_count": len(numbers[TARGET]),
            "pm25_below_global_fence": below,
            "pm25_above_global_fence": above,
            "pm25_missing_hour_runs": len(target_runs),
            "pm25_missing_hour_runs_at_least_24h": sum(run["hours"] >= 24 for run in target_runs),
            "pm25_longest_missing_hour_run": max(target_runs, key=lambda run: run["hours"], default=None),
        })

    sum_fields = (
        "rows", "rows_with_missing", "missing_cells", "duplicate_full_rows", "station_label_mismatches",
        "invalid_timestamp_rows", "out_of_period_rows", "out_of_order_rows", "unkeyable_rows", "expected_hour_count",
        "observed_expected_hours", "missing_hour_count", "invalid_negative_measurements", "nonpositive_pressure",
        "pm25_zero", "paired_pm_rows", "pm25_above_pm10", "pm25_missing_hour_runs", "pm25_missing_hour_runs_at_least_24h",
    )
    overall = {field: sum(profile[field] for profile in station_profiles) for field in sum_fields}
    overall.update({
        field: {column: sum(profile[field][column] for profile in station_profiles) for column in station_profiles[0][field]}
        for field in ("missing_na", "missing_blank", "invalid_numeric", "negative_values")
    })
    overall.update({
        "columns": len(COLUMNS),
        "file_count": len(station_profiles),
        "duplicate_full_row_groups": len(repeated_raw_records),
        "duplicate_station_hour_rows": sum(count - 1 for keys in hour_keys.values() for count in keys.values()),
        "duplicate_station_hour_groups": sum(count > 1 for keys in hour_keys.values() for count in keys.values()),
        "station_labels": sorted({label for station in station_profiles for label in station["station_labels"]}),
        "missing_by_column": missing_summary(overall),
    })
    overall["missing_cell_pct"] = percent(overall["missing_cells"], overall["rows"] * len(COLUMNS))
    overall["rows_with_missing_pct"] = percent(overall["rows_with_missing"], overall["rows"])

    target_maximums = [
        {"station": station["station"], **station["pm25_maximum"]}
        for station in station_profiles if station["pm25_maximum"]
    ]
    target_runs = [
        {"station": station["station"], **station["pm25_longest_missing_hour_run"]}
        for station in station_profiles if station["pm25_longest_missing_hour_run"]
    ]
    target_summary = {
        **overall["missing_by_column"][TARGET],
        "numeric_count": statistics[TARGET]["count"],
        "invalid_numeric_count": overall["invalid_numeric"][TARGET],
        "negative_count": overall["negative_values"][TARGET],
        "zero_count": overall["pm25_zero"],
        "maximum": max(target_maximums, key=lambda item: item["value"], default=None),
        "longest_missing_run": max(target_runs, key=lambda item: item["hours"], default=None),
        "missing_runs": overall["pm25_missing_hour_runs"],
        "missing_runs_at_least_24h": overall["pm25_missing_hour_runs_at_least_24h"],
        "paired_pm_rows": overall["paired_pm_rows"],
        "above_pm10_count": overall["pm25_above_pm10"],
        "above_pm10_pct": percent(overall["pm25_above_pm10"], overall["paired_pm_rows"]),
        "iqr_screen": target_screen,
    }

    return {
        "course": "BLM4143 Artificial Intelligence",
        "source_directory": ARCHIVE_DIRECTORY,
        "source_reference": SOURCE_URL,
        "expected_period": {"start": iso(START), "end": iso(END), "cadence_hours": 1},
        "methods": {
            "missing": "NA and blank/whitespace-only fields. Numeric parse failures are counted separately.",
            "duplicates": "Full rows compare all 18 parsed CSV field strings. A duplicate count excludes the first row in each group.",
            "station_hour_key": "Exact station label and valid Gregorian date with hour 0–23. No timezone conversion.",
            "coverage": "Enumerate the documented inclusive hourly grid for each expected station.",
            "statistics": "Finite parsed values, sample standard deviation, and linearly interpolated quantiles.",
            "outliers": "Strictly outside pooled Tukey 1.5 × IQR fences. Rainfall uses positive values only. Zero IQR skips screening.",
            "invalid_negative_columns": [column for column in MEASUREMENTS if column in NONNEGATIVE],
            "pm25_missing_runs": "Consecutive in-window station-hours whose rows all have a missing PM2.5 marker.",
            "pm25_consistency": "PM2.5 greater than PM10 on rows with both finite readings. Treat as a review flag.",
        },
        "schema": [
            {
                "column": column,
                "type": "integer" if column in INTEGER_FIELDS else "float" if column in MEASUREMENTS else "string",
                "unit": UNITS.get(column),
                "role": "target" if column == TARGET else "row identifier" if column == "No" else
                "timestamp component" if column in DATE_FIELDS else "station identifier" if column == "station" else "measurement",
            }
            for column in COLUMNS
        ],
        "overall": overall,
        "stations": station_profiles,
        "pm25_target": target_summary,
        "numerical_statistics": statistics,
        "measurement_outliers": outliers,
    }


def station_summary_row(station):
    rows = station["rows"]
    missing = station["missing_by_column"][TARGET]
    longest = station["pm25_longest_missing_hour_run"] or {}
    maximum = station["pm25_maximum"] or {}
    return {
        "station": station["station"],
        "file": station["file"],
        "rows": rows,
        "columns": station["columns"],
        "first_valid_timestamp": station["first_valid_timestamp_in_file"],
        "last_valid_timestamp": station["last_valid_timestamp_in_file"],
        "expected_hours": station["expected_hour_count"],
        "observed_expected_hours": station["observed_expected_hours"],
        "missing_hours": station["missing_hour_count"],
        "missing_hour_pct": percent(station["missing_hour_count"], station["expected_hour_count"]),
        "duplicate_full_rows": station["duplicate_full_rows"],
        "duplicate_station_hour_rows": station["duplicate_station_hour_rows"],
        "invalid_timestamp_rows": station["invalid_timestamp_rows"],
        "out_of_period_rows": station["out_of_period_rows"],
        "station_label_mismatches": station["station_label_mismatches"],
        "invalid_numeric_cells": sum(station["invalid_numeric"].values()),
        "invalid_negative_measurements": station["invalid_negative_measurements"],
        "missing_cells": station["missing_cells"],
        "missing_cell_pct": percent(station["missing_cells"], rows * station["columns"]),
        "rows_with_missing": station["rows_with_missing"],
        "rows_with_missing_pct": percent(station["rows_with_missing"], rows),
        "pm25_missing": missing["missing_count"],
        "pm25_missing_pct": missing["missing_pct"],
        "pm25_numeric_count": station["pm25_numeric_count"],
        "pm25_zero": station["pm25_zero"],
        "pm25_negative": station["negative_values"][TARGET],
        "pm25_max": maximum.get("value"),
        "pm25_above_global_fence": station["pm25_above_global_fence"],
        "pm25_above_global_fence_pct": percent(station["pm25_above_global_fence"], station["pm25_numeric_count"])
        if station["pm25_above_global_fence"] is not None else None,
        "paired_pm_rows": station["paired_pm_rows"],
        "pm25_above_pm10": station["pm25_above_pm10"],
        "pm25_above_pm10_pct": percent(station["pm25_above_pm10"], station["paired_pm_rows"]),
        "pm25_longest_missing_run_hours": longest.get("hours", 0),
        "pm25_longest_missing_run_start": longest.get("start"),
        "pm25_longest_missing_run_end": longest.get("end"),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def count_and_rate(count, rate):
    return f"{count:,} ({rate:.2f}%)" if rate is not None else f"{count:,} (n/a)"


def md_table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value) for value in values) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def display_number(value):
    return "—" if value is None else f"{value:,.2f}".rstrip("0").rstrip(".")


def markdown_report(profile, stations):
    overall = profile["overall"]
    target = profile["pm25_target"]
    stats = profile["numerical_statistics"][TARGET]
    target_screen = target["iqr_screen"]
    rows = overall["rows"]
    bad_numeric = sum(overall["invalid_numeric"].values())
    start, end = profile["expected_period"]["start"], profile["expected_period"]["end"]
    most_missing = max(stations, key=lambda station: station["rows_with_missing_pct"] or 0)
    least_missing = min(stations, key=lambda station: station["rows_with_missing_pct"] or 0)
    most_target_missing = max(stations, key=lambda station: station["pm25_missing_pct"] or 0)
    least_target_missing = min(stations, key=lambda station: station["pm25_missing_pct"] or 0)
    longest = target["longest_missing_run"]
    maximum = target["maximum"]

    def row_rate(count):
        return count_and_rate(count, percent(count, rows))

    def target_rate(count):
        return count_and_rate(count, percent(count, target["numeric_count"]))

    sections = [
        "# Phase 1. Raw data inspection and quality audit",
        "**BLM4143 Artificial Intelligence** · Air Quality Level Prediction Using PM2.5 Estimation",
        f"The audit read **{len(stations)} original station CSVs** in `{ARCHIVE_DIRECTORY}/`, with **{rows:,} rows and "
        f"{overall['columns']} columns** in the combined dataset. "
        f"**{row_rate(overall['rows_with_missing'])}** of rows contain a missing field. "
        f"**{count_and_rate(target['missing_count'], target['missing_pct'])}** of rows are missing the PM2.5 target.",
        f"The published dataset describes hourly observations from {start[:10]} through {end[:10]} "
        f"and uses `NA` for missing values. [UCI Beijing Multi-Site Air Quality documentation]({SOURCE_URL})",
        "## Source inventory and schema",
        "Each station file passed the expected header and 18-field record-width checks. The station table identifies every "
        "file by its station name. Filenames follow `PRSA_Data_<station>_20130301-20170228.csv`.",
        md_table(["Type", "Columns"], [
            ("Integer", "`" + "`, `".join(INTEGER_FIELDS) + "`"),
            ("Floating-point measurement", "`" + "`, `".join(MEASUREMENTS) + "`"),
            ("Categorical text", "`wd`, `station`"),
        ]),
        f"The numeric fields contained {count_and_rate(bad_numeric, percent(bad_numeric, rows * len(NUMERIC)))} "
        f"nonmissing tokens that failed integer or finite-number parsing. The files contain "
        f"{row_rate(overall['station_label_mismatches'])} "
        "station labels that differ from their filename station.",
        "## Timestamp and record integrity",
        f"The expected grid runs from **{start}** through **{end}**, inclusive, using the calendar components as stored. "
        f"It contains **{len(EXPECTED_HOURS):,} hours per station** and **{overall['expected_hour_count']:,} station-hours**. "
        "Coverage is based on distinct valid station-hour keys within the expected grid.",
        md_table(["Check", "Count and rate"], [
            ("Missing expected station-hours", count_and_rate(overall["missing_hour_count"], percent(overall["missing_hour_count"], overall["expected_hour_count"]))),
            ("Invalid or incomplete timestamps", row_rate(overall["invalid_timestamp_rows"])),
            ("Valid timestamps outside the expected period", row_rate(overall["out_of_period_rows"])),
            ("Timestamps earlier than the preceding valid timestamp in the same file", row_rate(overall["out_of_order_rows"])),
            ("Rows without a usable station-hour key", row_rate(overall["unkeyable_rows"])),
            ("Duplicate full records beyond the first in each group", row_rate(overall["duplicate_full_rows"])),
            ("Duplicate station-hour records beyond the first in each group", row_rate(overall["duplicate_station_hour_rows"])),
        ]),
        f"There were **{overall['duplicate_full_row_groups']:,} full-record duplicate groups** and "
        f"**{overall['duplicate_station_hour_groups']:,} repeated station-hour groups**. Full records are compared across all "
        "18 original field strings. Station-hour keys use the exact station label and a validated Gregorian date and hour.",
        "## Missing values",
        f"There are **{count_and_rate(overall['missing_cells'], overall['missing_cell_pct'])}** missing cells across all "
        f"{rows * len(COLUMNS):,} cells. That includes {sum(overall['missing_na'].values()):,} `NA` fields and "
        f"{sum(overall['missing_blank'].values()):,} blank or whitespace-only fields. Column rates use all {rows:,} rows.",
        md_table(["Column", "Missing count", "Missing rate"], [
            (column, f"{data['missing_count']:,}", f"{data['missing_pct']:.2f}%" if data["missing_pct"] is not None else "—")
            for column, data in sorted(overall["missing_by_column"].items(), key=lambda item: -item[1]["missing_count"])
        ]),
        "### Station comparison",
        f"**{most_missing['station']}** has the most rows with a missing field and **{least_missing['station']}** has the fewest. "
        f"For the target specifically, **{most_target_missing['station']}** has the most missing rows and "
        f"**{least_target_missing['station']}** has the fewest. The first two rates below use station rows. "
        "The final rate uses station cells. `missing_values.csv` contains every station-by-column count and rate.",
        md_table(["Station", "Rows", "Missing hours", "Rows with missing fields", "Missing PM2.5", "Missing cells"], [
            (station["station"], f"{station['rows']:,}", f"{station['missing_hours']:,}",
             count_and_rate(station["rows_with_missing"], station["rows_with_missing_pct"]),
             count_and_rate(station["pm25_missing"], station["pm25_missing_pct"]),
             count_and_rate(station["missing_cells"], station["missing_cell_pct"]))
            for station in stations
        ]),
        "## PM2.5 target quality",
        f"**{row_rate(target['numeric_count'])}** of station rows have a finite numeric PM2.5 reading. "
        f"Among these, {target_rate(target['negative_count'])} are negative and {target_rate(target['zero_count'])} are zero. "
        f"The target has {row_rate(target['invalid_numeric_count'])} nonmissing parse failures.",
        f"PM2.5 has **{target['missing_runs']:,} runs of consecutive hours with missing readings**, including "
        f"{target['missing_runs_at_least_24h']:,} lasting at least 24 hours. "
        + (f"The longest run lasted **{longest['hours']:,} hours** at {longest['station']}, from {longest['start']} through "
           f"{longest['end']}, inclusive." if longest else ""),
        f"The median is **{display_number(stats['median'])} µg/m³** and the 99th percentile is "
        f"**{display_number(stats['p99'])} µg/m³**. "
        + (f"The highest reading is **{display_number(maximum['value'])} µg/m³** at {maximum['station']} on "
           f"{maximum['timestamp'] or 'an unknown timestamp'} (source `No` {display_number(maximum['source_row_no'])})."
           if maximum else ""),
        f"PM2.5 exceeded PM10 in **{count_and_rate(target['above_pm10_count'], target['above_pm10_pct'])}** of the "
        f"{target['paired_pm_rows']:,} rows with both readings available. These are cross-field consistency flags. "
        "Confirm the paired measurements against station records before deciding whether either value is erroneous.",
        "The pooled PM2.5 IQR screen flagged "
        + (f"**{target_rate(target_screen['above_fence'])}** above {display_number(target_screen['upper_fence'])} µg/m³ and "
           f"{target_rate(target_screen['below_fence'])} below {display_number(target_screen['lower_fence'])} µg/m³."
           if target_screen["above_fence"] is not None else "no values because the IQR was unavailable or zero."),
        md_table(["Station", "Longest missing PM2.5 run (h)", "Maximum (µg/m³)", "Above pooled upper fence", "PM2.5 > PM10"], [
            (station["station"], station["pm25_longest_missing_run_hours"], display_number(station["pm25_max"]),
             count_and_rate(station["pm25_above_global_fence"], station["pm25_above_global_fence_pct"])
             if station["pm25_above_global_fence"] is not None else "—",
             count_and_rate(station["pm25_above_pm10"], station["pm25_above_pm10_pct"]))
            for station in stations
        ]),
        "Station upper-fence rates use finite PM2.5 readings. Cross-field flag rates use paired readings. The checks can overlap.",
        "## Descriptive statistics",
        "The table includes every numerical field. It uses finite parsed values, sample standard deviation, and linearly "
        "interpolated quartiles. Values are displayed to at most two decimal places. The JSON also includes p95 and p99.",
        md_table(["Column", "Unit", "Count", "Mean", "SD", "Min", "Q1", "Median", "Q3", "Max"], [
            (column, UNITS.get(column, "—"), f"{values['count']:,}",
             *(display_number(values[key]) for key in ("mean", "std", "min", "q1", "median", "q3", "max")))
            for column, values in profile["numerical_statistics"].items()
        ]),
        "## Domain checks and potential outliers",
        f"The six pollutant concentrations, rainfall, wind speed, and pressure contained **{overall['invalid_negative_measurements']:,}** "
        f"invalid negative values. Pressure also contained {overall['nonpositive_pressure'] - overall['negative_values']['PRES']:,} "
        f"zeros. Negative air temperatures ({overall['negative_values']['TEMP']:,}) and dew points "
        f"({overall['negative_values']['DEWP']:,}) are permissible in Celsius.",
        "The 1.5 × IQR screen compares pooled measurements strictly below or above the fences. It identifies potential "
        "outliers for review. For rainfall, the screen uses positive readings to compare wet-hour intensities, while the "
        "descriptive statistics include dry hours. IDs and time components are covered by the structural checks.",
        md_table(["Measurement", "Screened", "Lower fence", "Upper fence", "Below", "Above", "Flagged rate"], [
            (column, f"{result['count_screened']:,}", display_number(result["lower_fence"]),
             display_number(result["upper_fence"]), display_number(result["below_fence"]),
             display_number(result["above_fence"]),
             f"{result['outlier_pct']:.2f}%" if result["outlier_pct"] is not None else "—")
            for column, result in profile["measurement_outliers"].items()
        ]),
        "## Recommended cleaning decisions for Phase 2",
        "1. Use station and validated timestamp as the observation key. Keep `No` as a source row reference for traceability.",
        "2. Preserve missing-target rows for coverage analysis. Use observed PM2.5 as the supervised target and keep a record "
        "of omitted target hours, particularly the long runs.",
        "3. Profile missing predictor runs by station and variable. Consider gap-length-aware treatment and retain "
        "missingness indicators where missingness is informative. Base any forecasting imputation on information available at prediction time.",
        "4. Review large PM2.5 values and PM2.5/PM10 reversals with nearby stations, adjacent hours, and source quality notes. "
        "Keep plausible pollution peaks and apply documented corrections only where source evidence supports them.",
    ]
    return "\n\n".join(sections) + "\n"


def main():
    profile = audit(SOURCE_DIR)
    reports = ROOT / "docs" / "preprocessing"
    reports.mkdir(exist_ok=True)
    station_rows = [station_summary_row(station) for station in profile["stations"]]
    missing_rows = [
        {"station": data.get("station", "ALL"), "column": column, "rows": data["rows"], **result}
        for data in [profile["overall"], *profile["stations"]]
        for column, result in data["missing_by_column"].items()
    ]
    (reports / "01_data_audit.md").write_text(markdown_report(profile, station_rows), encoding="utf-8", newline="\r\n")
    (reports / "data_profile.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\r\n")
    write_csv(reports / "missing_values.csv", missing_rows)
    write_csv(reports / "station_summary.csv", station_rows)
    print(f"Audited {len(station_rows)} station CSVs and {profile['overall']['rows']:,} rows. Wrote four reports to {reports}.")


if __name__ == "__main__":
    main()
