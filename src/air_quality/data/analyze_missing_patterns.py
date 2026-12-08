"""Measure missing runs from the original station CSVs and write a histogram report."""

import csv
import json
from collections import Counter
from datetime import datetime

from air_quality.data.audit_data import (
    COLUMNS, DATE_FIELDS, END, HOUR, MEASUREMENTS, ROOT, SOURCE_DIR, START, STATIONS,
    TARGET, hour_runs, iso, parse_number, percent, write_csv,
)


PREDICTORS = tuple(column for column in COLUMNS if column not in {"No", TARGET})
NUMERIC_PREDICTORS = tuple(column for column in MEASUREMENTS if column != TARGET)
CASE_LABELS = {
    (False, False): "complete_cases",
    (False, True): "observed_target_missing_predictor",
    (True, False): "missing_target_complete_predictors",
    (True, True): "missing_target_missing_predictor",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scan_station(path, station, upper_fence):
    """Collect missing field timestamps and count joint missingness and target flags."""
    missing_hours = {column: [] for column in COLUMNS}
    counts = Counter()
    expected = START
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        require(tuple(next(reader, [])) == COLUMNS, f"Unexpected header in {path.name}")
        for fields in reader:
            location = f"{path.name}:{reader.line_num}"
            require(len(fields) == len(COLUMNS), f"Unexpected field count at {location}")
            row = dict(zip(COLUMNS, fields))
            timestamp = datetime(*(parse_number(key, row[key].strip()) for key in DATE_FIELDS))
            require(row["station"] == station, f"Station label mismatch at {location}")
            require(timestamp == expected and timestamp <= END, f"Unexpected hourly timestamp at {location}")
            expected += HOUR

            missing = {column for column, token in row.items() if token.strip() in {"", "NA"}}
            for column in missing:
                missing_hours[column].append(timestamp)
            target_missing = TARGET in missing
            predictors_missing = bool(missing.intersection(PREDICTORS))
            counts[CASE_LABELS[target_missing, predictors_missing]] += 1

            if not target_missing:
                target = parse_number(TARGET, row[TARGET].strip())
                high_target = target > upper_fence
                counts["pm25_above_upper_fence"] += high_target
                counts["pm25_above_upper_fence_complete_case"] += high_target and not predictors_missing
                if "PM10" not in missing:
                    counts["paired_pm"] += 1
                    above_pm10 = target > parse_number("PM10", row["PM10"].strip())
                    counts["pm25_above_pm10"] += above_pm10
                    counts["pm25_both_flags"] += high_target and above_pm10

    require(expected == END + HOUR, f"Incomplete hourly grid in {path.name}")
    runs = {column: hour_runs(hours) for column, hours in missing_hours.items()}
    return runs, counts


def summarize_runs(runs):
    lengths = Counter(run["hours"] for run in runs)
    longest = max(runs, key=lambda run: run["hours"], default=None)
    return lengths, longest


def histogram_rows(station, column, runs):
    lengths, longest = summarize_runs(runs)
    longest = longest or {"hours": 0, "start": "", "end": ""}
    missing_count = sum(length * count for length, count in lengths.items())
    role = "target" if column == TARGET else "trace_identifier" if column == "No" else "predictor"
    for length, count in sorted(lengths.items()) if lengths else [(0, 0)]:
        yield {
            "station": station,
            "column": column,
            "role": role,
            "run_length_hours": length,
            "runs_of_length": count,
            "missing_hours_at_length": length * count,
            "share_of_runs_pct": percent(count, len(runs)),
            "share_of_missing_hours_pct": percent(length * count, missing_count),
            "group_total_runs": len(runs),
            "group_missing_hours": missing_count,
            "longest_gap_hours": longest["hours"],
            "longest_gap_start": longest["start"],
            "longest_gap_end": longest["end"],
            "longest_gap_count": lengths[longest["hours"]],
        }


def reconcile_station(station, runs, counts, phase1):
    for column in COLUMNS:
        observed = sum(run["hours"] for run in runs[column])
        expected = phase1["missing_by_column"][column]["missing_count"]
        require(observed == expected, f"Phase 1 missing count differs for {station}/{column}")
    target_runs = runs[TARGET]
    require(len(target_runs) == phase1["pm25_missing_hour_runs"], f"Phase 1 target run count differs for {station}")
    require(sum(run["hours"] >= 24 for run in target_runs) == phase1["pm25_missing_hour_runs_at_least_24h"],
            f"Phase 1 long target run count differs for {station}")
    longest = max(target_runs, key=lambda run: run["hours"], default=None)
    require(longest == phase1["pm25_longest_missing_hour_run"], f"Phase 1 longest target run differs for {station}")
    for actual_key, profile_key in (
        ("pm25_above_upper_fence", "pm25_above_global_fence"),
        ("paired_pm", "paired_pm_rows"),
        ("pm25_above_pm10", "pm25_above_pm10"),
    ):
        require(counts[actual_key] == phase1[profile_key], f"Phase 1 {profile_key} differs for {station}")
    non_complete = sum(counts[label] for label in CASE_LABELS.values() if label != "complete_cases")
    require(non_complete == phase1["rows_with_missing"], f"Phase 1 incomplete row count differs for {station}")


def distribution_summary(runs):
    lengths = Counter(run["hours"] for run in runs)
    total_hours = sum(length * count for length, count in lengths.items())
    start = iso(START)
    return {
        "missing_hours": total_hours,
        "runs": len(runs),
        "runs_1h": lengths[1],
        "runs_2_to_3h": lengths[2] + lengths[3],
        "runs_4_to_23h": sum(count for length, count in lengths.items() if 4 <= length < 24),
        "runs_at_least_24h": sum(count for length, count in lengths.items() if length >= 24),
        "hours_in_runs_at_least_24h": sum(length * count for length, count in lengths.items() if length >= 24),
        "positions_with_prior_1h": sum(run["start"] != start for run in runs),
        "positions_with_prior_2h": sum(min(run["hours"], 2) for run in runs if run["start"] != start),
    }


def print_summary(station_runs, counts):
    predictor_runs = []
    numeric_runs = []
    print("Missingness and PM2.5 flag counts")
    for name, count in counts.items():
        print(f"{name}: {count:,}")
    print("\nColumn distributions (runs pooled without joining stations)")
    for column in (*PREDICTORS, TARGET):
        combined = [
            {"station": station, **run}
            for station, runs in station_runs.items() for run in runs[column]
        ]
        if column in PREDICTORS:
            predictor_runs.extend(combined)
        if column in NUMERIC_PREDICTORS:
            numeric_runs.extend(combined)
        if combined:
            longest = max(combined, key=lambda run: run["hours"])
            print(f"{column}: {json.dumps(distribution_summary(combined) | {'longest': longest})}")
    print("Predictors: " + json.dumps(distribution_summary(predictor_runs)))
    print("Numerical predictors: " + json.dumps(distribution_summary(numeric_runs)))
    print("\nStation endpoints for the longest predictor and target runs")
    for station, runs in station_runs.items():
        predictors = [{"column": column, **run} for column in PREDICTORS for run in runs[column]]
        summary = {
            "predictor_hours": sum(run["hours"] for run in predictors),
            "predictor_runs": len(predictors),
            "longest_predictor": max(predictors, key=lambda run: run["hours"], default=None),
            "longest_target": max(runs[TARGET], key=lambda run: run["hours"], default=None),
        }
        print(f"{station}: {json.dumps(summary)}")


def main():
    reports = ROOT / "docs" / "preprocessing"
    profile = json.loads((reports / "data_profile.json").read_text(encoding="utf-8"))
    previous_stations = {item["station"]: item for item in profile["stations"]}
    upper_fence = profile["pm25_target"]["iqr_screen"]["upper_fence"]
    files = {f"PRSA_Data_{station}_20130301-20170228.csv": station for station in STATIONS}
    require(set(files) == {path.name for path in SOURCE_DIR.glob("*.csv")}, "Unexpected station CSV inventory")
    require(set(previous_stations) == set(STATIONS), "Unexpected Phase 1 station inventory")

    station_runs = {}
    total_counts = Counter(dict.fromkeys(CASE_LABELS.values(), 0))
    for name, station in files.items():
        runs, counts = scan_station(SOURCE_DIR / name, station, upper_fence)
        reconcile_station(station, runs, counts, previous_stations[station])
        station_runs[station] = runs
        total_counts.update(counts)

    histogram = [
        row for station, runs in station_runs.items() for column in COLUMNS
        for row in histogram_rows(station, column, runs[column])
    ]
    output = reports / "missing_run_analysis.csv"
    write_csv(output, histogram)
    print_summary(station_runs, total_counts)
    print(f"\nWrote {len(histogram):,} histogram rows for {len(STATIONS) * len(COLUMNS)} station-column groups to {output.name}.")


if __name__ == "__main__":
    main()
