"""Build and validate the Phase 2B-1 observation layer without altering source fields."""

import csv
import json
from collections import Counter
from datetime import datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from air_quality.data.audit_data import (
    COLUMNS, DATE_FIELDS, END, EXPECTED_HOURS, MEASUREMENTS, NONNEGATIVE, ROOT,
    SOURCE_DIR, START, STATIONS, TARGET, iso, md_table, parse_number,
)


NUMERIC_PREDICTORS = tuple(column for column in MEASUREMENTS if column != TARGET)
MISSING_COLUMNS = tuple(f"{column}_missing" for column in NUMERIC_PREDICTORS)
OBSERVATION_COLUMNS = (*COLUMNS, "datetime", "target_observed", *MISSING_COLUMNS)
QUALITY_COLUMNS = (
    "station", "datetime", "pm25_high_iqr_candidate", "pm25_gt_pm10",
    "raw_missing_cell_count", "raw_numeric_predictor_missing_count", "raw_wd_missing",
)
MISSING_TOKENS = frozenset({"", "NA"})


def read_station(path, station):
    """Check source keys and return records ordered by datetime for a single station."""
    rows_by_hour = {}
    source_ids = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        if tuple(next(reader, [])) != COLUMNS:
            raise ValueError(f"Unexpected header in {path.name}")

        for fields in reader:
            location = f"{path.name}:{reader.line_num}"
            if len(fields) != len(COLUMNS):
                raise ValueError(f"Unexpected field count at {location}")
            row = dict(zip(COLUMNS, fields))
            if row["station"] != station:
                raise ValueError(f"Unexpected station label at {location}")

            try:
                source_id = parse_number("No", row["No"].strip())
                timestamp = datetime(*(parse_number(field, row[field].strip()) for field in DATE_FIELDS))
            except (ValueError, OverflowError) as error:
                raise ValueError(f"Invalid source row identifier or calendar components at {location}") from error

            if timestamp in rows_by_hour:
                raise ValueError(f"Duplicate station/datetime key at {location} ({station}, {iso(timestamp)})")
            if source_id in source_ids:
                raise ValueError(f"Duplicate source No at {location} ({station}, {source_id})")
            rows_by_hour[timestamp] = row
            source_ids.add(source_id)

    observed_hours = rows_by_hour.keys()
    if observed_hours != EXPECTED_HOURS:
        missing = EXPECTED_HOURS - observed_hours
        outside = observed_hours - EXPECTED_HOURS
        raise ValueError(f"Hourly grid mismatch for {station}: {len(missing)} missing and {len(outside)} unexpected hours")
    return sorted(rows_by_hour.items())


def write_station(path, station, upper_fence, observations, quality):
    counts = Counter()
    missing_by_column = Counter()
    for timestamp, row in read_station(path, station):
        missing = {column for column, token in row.items() if token.strip() in MISSING_TOKENS}
        missing_by_column.update(missing)
        values = {}
        for column in MEASUREMENTS:
            if column not in missing:
                try:
                    values[column] = parse_number(column, row[column].strip())
                except ValueError as error:
                    raise ValueError(f"Invalid {column} measurement in {path.name}, source No {row['No']}") from error

        pm25, pm10 = values.get(TARGET), values.get("PM10")
        observed = pm25 is not None
        paired = observed and pm10 is not None
        high = int(pm25 > upper_fence) if observed else ""
        above_pm10 = int(pm25 > pm10) if paired else ""
        predictor_masks = [int(column in missing) for column in NUMERIC_PREDICTORS]
        stamp = iso(timestamp)

        observations.writerow([*row.values(), stamp, int(observed), *predictor_masks])
        quality.writerow([station, stamp, high, above_pm10, len(missing), sum(predictor_masks), int("wd" in missing)])

        counts["rows"] += 1
        counts["rows_with_missing"] += bool(missing)
        counts["pm25_numeric_count"] += observed
        counts["paired_pm_rows"] += paired
        counts["pm25_above_global_fence"] += high == 1
        counts["pm25_above_pm10"] += above_pm10 == 1
        counts["both_flags"] += high == 1 and above_pm10 == 1
        counts["invalid_negative_measurements"] += sum(
            value < 0 for column, value in values.items() if column in NONNEGATIVE
        )
        counts["nonpositive_pressure"] += "PRES" in values and values["PRES"] <= 0
    return counts, missing_by_column


def verify_station(station, counts, missing, audited):
    for field in (
        "rows", "rows_with_missing", "pm25_numeric_count", "paired_pm_rows", "pm25_above_global_fence",
        "pm25_above_pm10", "invalid_negative_measurements", "nonpositive_pressure",
    ):
        if counts[field] != audited[field]:
            raise ValueError(f"Phase 1 {field} count differs for {station}: {counts[field]} vs {audited[field]}")
    for column in COLUMNS:
        expected = audited["missing_by_column"][column]["missing_count"]
        if missing[column] != expected:
            raise ValueError(f"Phase 1 missing count differs for {station}/{column}: {missing[column]} vs {expected}")


def validation_report(summaries, upper_fence):
    total = Counter()
    missing = Counter()
    for counts, station_missing in summaries.values():
        total.update(counts)
        missing.update(station_missing)
    rows = total["rows"]
    observed = total["pm25_numeric_count"]
    pairs = total["paired_pm_rows"]
    numeric_missing = sum(missing[column] for column in NUMERIC_PREDICTORS)
    missing_cells = sum(missing.values())
    high = total["pm25_above_global_fence"]
    reversals = total["pm25_above_pm10"]

    station_table = md_table(
        ["Station", "Rows", "Missing source cells", "Missing PM2.5", "High PM2.5 candidates", "PM2.5 > PM10"],
        [(station, f"{counts['rows']:,}", f"{sum(cells.values()):,}", f"{cells[TARGET]:,}",
          f"{counts['pm25_above_global_fence']:,}", f"{counts['pm25_above_pm10']:,}")
         for station, (counts, cells) in summaries.items()],
    )
    column_table = md_table(
        ["Source column", "Missing count", "Share of observations"],
        [(column, f"{missing[column]:,}", f"{missing[column] / rows:.2%}")
         for column in sorted(COLUMNS, key=lambda name: -missing[name])],
    )

    sections = [
        "# Phase 2B-1. Observation layer validation",
        "**BLM4143 Artificial Intelligence** · Air Quality Level Prediction Using PM2.5 Estimation",
        f"The canonical observation layer contains **{rows:,} rows** from **{len(summaries)} stations**, "
        f"with **{len(EXPECTED_HOURS):,} hourly observations per station**. Each station covers {iso(START)} through "
        f"{iso(END)}, inclusive. The outputs use `(station, datetime)` as a unique one-to-one join key.",
        "The input contract comes from the [Phase 1 audit](01_data_audit.md), [audit profile](data_profile.json), "
        "[Phase 2A plan](02_cleaning_decision_plan.md), and [missing-run analysis](missing_run_analysis.csv).",
        "## Output contract",
        f"- [observations.csv](../../data/interim/observations.csv) has {len(OBSERVATION_COLUMNS)} columns. It preserves the "
        "18 source fields verbatim, including `No`, numeric text, compass labels, and the literal `NA` missing marker. "
        "Read `NA` as missing when importing the CSV. The `datetime` field uses `YYYY-MM-DD HH:MM` as recorded, with no timezone conversion.\n"
        "- `target_observed` is `1` for finite observed PM2.5 and `0` for missing PM2.5. Use it for label eligibility. "
        "The ten `<column>_missing` indicators are `1` for missing original numeric measurements and `0` for observed values. "
        f"They cover {', '.join(f'`{column}`' for column in NUMERIC_PREDICTORS)}. "
        "The calendar components and `No` are required source fields.\n"
        f"- [quality_flags.csv](../../data/interim/quality_flags.csv) has {len(QUALITY_COLUMNS)} columns and one row for every "
        "observation key. The PM2.5 flags use `1` for a candidate, `0` for an evaluated negative result, and an empty field "
        "when the required readings are missing. `raw_missing_cell_count` counts missing fields among the 18 source columns. "
        "`raw_numeric_predictor_missing_count` sums the ten original numeric predictor masks, and `raw_wd_missing` records missing wind direction.",
        "For Emre's handoff, use `target_observed` for eligibility and `PM2.5` as the label. Treat `No` as a source reference "
        "and `(station, datetime)` as the key. Keep the entire quality sidecar out of the feature matrix, since the PM2.5 flags "
        "and the all-fields missing count can reveal the target. Select approved inputs explicitly.",
        "## Missingness and quality findings",
        f"There are **{missing_cells:,} missing source cells ({missing_cells / (rows * len(COLUMNS)):.2%})** across "
        f"**{total['rows_with_missing']:,} rows ({total['rows_with_missing'] / rows:.2%})**. "
        f"The numeric predictor indicators mark **{numeric_missing:,}** missing values. `wd` is missing on **{missing['wd']:,}** rows. "
        f"There are **{observed:,} observed PM2.5 labels ({observed / rows:.2%})** and **{missing[TARGET]:,} missing labels "
        f"({missing[TARGET] / rows:.2%})**. Every missing-label hour is present in both files.",
        f"The documented audit fence flags PM2.5 strictly above **{upper_fence:g} µg/m³**. It marks **{high:,} of {observed:,} "
        f"observed readings ({high / observed:.2%})** and is unevaluated on **{rows - observed:,}** rows. "
        f"The consistency flag marks **{reversals:,} of {pairs:,} observed PM2.5/PM10 pairs ({reversals / pairs:.2%})** "
        f"and is unevaluated on **{rows - pairs:,}** rows. **{total['both_flags']:,}** rows meet both conditions. "
        "Both flags are for review. The raw measurements, including the 999 µg/m³ PM2.5 maximum, are preserved.",
        "### By station",
        station_table,
        "### By source column",
        column_table,
        "## Validation and reproduction",
        "| Preparation check | Result |\n"
        "| --- | --- |\n"
        "| Exact source inventory and headers | Passed for all 12 CSVs |\n"
        "| Station labels, source row identifiers, and Gregorian timestamps | Passed for all 420,768 rows |\n"
        "| Unique hourly keys and full chronological grid at every station | Passed with zero gaps and duplicate keys |\n"
        "| Per-station row counts, source missingness, target eligibility, flag counts, and measurement domain checks | Matched Phase 1 |\n"
        "| Original CSV SHA-256 checksums | Matched before and after preparation for all 12 sources |",
        "Run `python -B -m air_quality.data.prepare_observation_layer` from the project root with PYTHONPATH set to src to regenerate these outputs. "
        "Run `python -B -m unittest discover -s tests -v` for independent checks of every source field and indicator, "
        "the sorted one-to-one join, flag rules and boundaries, and the pinned source and prior-report SHA-256 checksums.",
    ]
    return "\n\n".join(sections) + "\n"


def prepare():
    source = SOURCE_DIR
    reports = ROOT / "docs" / "preprocessing"
    interim = ROOT / "data" / "interim"
    files = {station: source / f"PRSA_Data_{station}_20130301-20170228.csv" for station in sorted(STATIONS)}
    if set(files.values()) != {path for path in source.iterdir() if path.is_file() and path.suffix.lower() == ".csv"}:
        raise ValueError("Original station CSV inventory does not match the audited dataset")

    profile = json.loads((reports / "data_profile.json").read_text(encoding="utf-8"))
    audited = {item["station"]: item for item in profile["stations"]}
    upper_fence = profile["pm25_target"]["iqr_screen"]["upper_fence"]
    if not isfinite(upper_fence) or set(audited) != set(files):
        raise ValueError("Phase 1 profile has an invalid station inventory or PM2.5 upper fence")

    source_hashes = {path: sha256(path.read_bytes()).digest() for path in files.values()}
    interim.mkdir(parents=True, exist_ok=True)
    summaries = {}
    with TemporaryDirectory(prefix="observation-layer-", dir=interim) as staging:
        directory = Path(staging)
        staged_observations = directory / "observations.csv"
        staged_quality = directory / "quality_flags.csv"
        staged_report = directory / "03_observation_layer_validation.md"
        with (
            staged_observations.open("w", encoding="utf-8", newline="") as obs_file,
            staged_quality.open("w", encoding="utf-8", newline="") as quality_file,
        ):
            observations, quality = csv.writer(obs_file), csv.writer(quality_file)
            observations.writerow(OBSERVATION_COLUMNS)
            quality.writerow(QUALITY_COLUMNS)

            for station, path in files.items():
                counts, missing = write_station(path, station, upper_fence, observations, quality)
                verify_station(station, counts, missing, audited[station])
                summaries[station] = (counts, missing)

        for path, before in source_hashes.items():
            if sha256(path.read_bytes()).digest() != before:
                raise ValueError(f"Source CSV changed during preparation: {path.name}")

        staged_report.write_text(validation_report(summaries, upper_fence), encoding="utf-8")
        staged_observations.replace(interim / staged_observations.name)
        staged_quality.replace(interim / staged_quality.name)
        staged_report.replace(reports / staged_report.name)

    print(f"Prepared {sum(counts['rows'] for counts, _ in summaries.values()):,} observations from {len(summaries)} stations.")
    print("Published observations.csv, quality_flags.csv, and 03_observation_layer_validation.md.")


if __name__ == "__main__":
    prepare()
