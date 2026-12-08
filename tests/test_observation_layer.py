"""Regression checks against the immutable PRSA source files and Phase 2B-1 outputs."""

import csv
import io
import unittest
from collections import Counter
from datetime import datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from itertools import product, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from air_quality.data import prepare_observation_layer


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "raw"
REPORTS = ROOT / "docs" / "preprocessing"
INTERIM = ROOT / "data" / "interim"
RAW_COLUMNS = (
    "No", "year", "month", "day", "hour", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM", "station",
)
PREDICTORS = ("PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM")
OBSERVATION_COLUMNS = (*RAW_COLUMNS, "datetime", "target_observed", *(f"{name}_missing" for name in PREDICTORS))
QUALITY_COLUMNS = (
    "station", "datetime", "pm25_high_iqr_candidate", "pm25_gt_pm10",
    "raw_missing_cell_count", "raw_numeric_predictor_missing_count", "raw_wd_missing",
)
STATIONS = (
    "Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
    "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong",
)
START = datetime(2013, 3, 1)
HOURS_PER_STATION = 35_064
ROWS = 420_768
UPPER_FENCE = Decimal("247.5")
MISSING_COUNTS = Counter({
    "PM2.5": 8739, "PM10": 6449, "SO2": 9021, "NO2": 12116, "CO": 20701, "O3": 13277,
    "TEMP": 398, "PRES": 393, "DEWP": 403, "RAIN": 390, "wd": 1822, "WSPM": 318,
})

# Recorded before preparing the observation layer.
INPUT_SHA256 = {
    "PRSA_Data_Aotizhongxin_20130301-20170228.csv": "a94fbcfc71708b6ffdc033360163d91efb7f675e496f6b5860929aa96b96351b",
    "PRSA_Data_Changping_20130301-20170228.csv": "a2e21402a6d95fb7043f87959e6e3dcbecb957aac356a6f8028a85b047c772e7",
    "PRSA_Data_Dingling_20130301-20170228.csv": "3d8dff81f18a80d9f455876a785642bffe1e9b9924ec1e6b7ce8cca790432eeb",
    "PRSA_Data_Dongsi_20130301-20170228.csv": "9c0020214425e5ee2a64d42f97a1f632e1d8f6b53ad50edd85a686cc7999f27e",
    "PRSA_Data_Guanyuan_20130301-20170228.csv": "59390fee3b032597b387491f5230e7edb90a8558e30217ebd6d9befbe669fbf9",
    "PRSA_Data_Gucheng_20130301-20170228.csv": "10ae48801ea55869fee56a48b885fb1127859c130551888d71673f34216ba951",
    "PRSA_Data_Huairou_20130301-20170228.csv": "812dcbe848b3ba2c2d25731064797bff803c46eb0c602156a1fa044df136dc26",
    "PRSA_Data_Nongzhanguan_20130301-20170228.csv": "572cf87b65ef543cd55d3a711b28474def224a46b0ec3fc8add8aaf13b67a487",
    "PRSA_Data_Shunyi_20130301-20170228.csv": "520b59e4ead3b0cfe7f1ed673e30275de8441e999db6f413d5172d2277b8c15a",
    "PRSA_Data_Tiantan_20130301-20170228.csv": "0743e34799cf1ee36195b73321b91baa5625276532e7263c588f68cdef3b4daa",
    "PRSA_Data_Wanliu_20130301-20170228.csv": "0b1a6d754a07f0def2f55434ddfa3870dcd0063b7f766a6f66b6c11bb05a377a",
    "PRSA_Data_Wanshouxigong_20130301-20170228.csv": "ab1d6a356d6997a45f6d657ad47de1e05a4a08d4a7015b38a329a90665ab74d0",
    "01_data_audit.md": "9ba45cd883c59109ca46a94fa9a3c0529f5b8119a624ff6eec9f90f79eb08693",
    "data_profile.json": "9ef160b0fa7c276ddce3f2b3590e6ae54632e6645548fb64552ca859958de3a4",
    "missing_values.csv": "008f6ec79dcac80d48b59c418b88f6fbe3b6944be0a46b01d6fe8d9a6d199ff9",
    "station_summary.csv": "8f0705611c04ff69011fcc2fd7b830d422be037a41715346cb4b14b0107ecd68",
    "02_cleaning_decision_plan.md": "66bc626c97586b09733cf7f9b59013a6cd50886ea0bcd04319f971ddb541315d",
    "missing_run_analysis.csv": "cd9978369c160da4b6eb8d0730f785e8c7a52f46ad6e86d56b978cf775908839",
}


class ObservationLayerTest(unittest.TestCase):
    def test_source_and_prior_report_integrity(self):
        expected_sources = {name for name in INPUT_SHA256 if name.startswith("PRSA_Data_")}
        self.assertEqual({path.name for path in SOURCE_DIR.glob("*.csv")}, expected_sources)
        for name, checksum in INPUT_SHA256.items():
            with self.subTest(file=name):
                directory = SOURCE_DIR if name in expected_sources else REPORTS
                self.assertEqual(sha256((directory / name).read_bytes()).hexdigest(), checksum)

    def test_output_schemas_isolate_target_derived_metadata(self):
        with (INTERIM / "observations.csv").open(encoding="utf-8", newline="") as obs_file:
            observation_header = tuple(next(csv.reader(obs_file)))
        with (INTERIM / "quality_flags.csv").open(encoding="utf-8", newline="") as qa_file:
            quality_header = tuple(next(csv.reader(qa_file)))
        self.assertEqual(observation_header, OBSERVATION_COLUMNS)
        self.assertEqual(quality_header, QUALITY_COLUMNS)
        self.assertEqual(set(observation_header) & set(quality_header), {"station", "datetime"})

    def test_unique_sorted_hourly_grid_and_one_to_one_quality_join(self):
        hourly_text = [(START + timedelta(hours=offset)).strftime("%Y-%m-%d %H:%M") for offset in range(HOURS_PER_STATION)]
        counts = Counter()
        with (
            (INTERIM / "observations.csv").open(encoding="utf-8", newline="") as obs_file,
            (INTERIM / "quality_flags.csv").open(encoding="utf-8", newline="") as qa_file,
        ):
            rows = zip_longest(csv.DictReader(obs_file), csv.DictReader(qa_file), product(STATIONS, hourly_text))
            for observation, qa, expected_key in rows:
                self.assertIsNotNone(observation, f"Missing observation at {expected_key}")
                self.assertIsNotNone(qa, f"Missing QA row at {expected_key}")
                self.assertEqual((observation["station"], observation["datetime"]), expected_key)
                self.assertEqual((qa["station"], qa["datetime"]), expected_key)
                rebuilt = "{year}-{month:0>2}-{day:0>2} {hour:0>2}:00".format_map(observation)
                self.assertEqual(observation["datetime"], rebuilt)
                counts[observation["station"]] += 1

        self.assertEqual(len(counts), 12)
        self.assertEqual(sum(counts.values()), ROWS)
        self.assertEqual(counts, Counter(dict.fromkeys(STATIONS, HOURS_PER_STATION)))

    def test_original_fields_missingness_and_label_eligibility_per_observation(self):
        missing = Counter()
        eligibility = Counter()
        numeric_masks = Counter()
        with (INTERIM / "observations.csv").open(encoding="utf-8", newline="") as obs_file:
            observations = csv.DictReader(obs_file)
            for station in STATIONS:
                path = SOURCE_DIR / f"PRSA_Data_{station}_20130301-20170228.csv"
                with path.open(encoding="utf-8", newline="") as raw_file:
                    source = sorted(csv.DictReader(raw_file), key=lambda row: tuple(
                        int(row[field]) for field in ("year", "month", "day", "hour")
                    ))
                for raw in source:
                    observation = next(observations)
                    original_fields = {field: observation[field] for field in RAW_COLUMNS}
                    if original_fields != raw:
                        self.fail(f"Source fields differ at {station}, source No {raw['No']}")
                    row_missing = {field for field in RAW_COLUMNS if raw[field] == "NA"}
                    missing.update(row_missing)
                    expected_label = "0" if "PM2.5" in row_missing else "1"
                    self.assertEqual(observation["target_observed"], expected_label)
                    eligibility[observation["target_observed"]] += 1
                    for column in PREDICTORS:
                        indicator = observation[f"{column}_missing"]
                        self.assertEqual(indicator, "1" if column in row_missing else "0")
                        numeric_masks[column] += int(indicator)
            self.assertIsNone(next(observations, None), "More output rows than original source records")
        self.assertEqual(missing, MISSING_COUNTS)
        self.assertEqual(sum(missing.values()), 74_027)
        self.assertEqual(eligibility, {"1": 412_029, "0": 8_739})
        self.assertEqual(numeric_masks, Counter({column: MISSING_COUNTS[column] for column in PREDICTORS}))
        self.assertEqual(sum(numeric_masks.values()), 63_466)

    def test_audit_flags_match_observed_values_and_missingness(self):
        high_counts = Counter()
        pair_counts = Counter()
        rows_with_missing = both_flags = 0
        max_pm25 = Decimal("-Infinity")
        with (
            (INTERIM / "observations.csv").open(encoding="utf-8", newline="") as obs_file,
            (INTERIM / "quality_flags.csv").open(encoding="utf-8", newline="") as qa_file,
        ):
            for observation, qa in zip(csv.DictReader(obs_file), csv.DictReader(qa_file), strict=True):
                pm25_text, pm10_text = observation["PM2.5"], observation["PM10"]
                pm25 = Decimal(pm25_text) if pm25_text != "NA" else None
                observed_pair = pm25 is not None and pm10_text != "NA"
                high = str(int(pm25 > UPPER_FENCE)) if pm25 is not None else ""
                pair = str(int(pm25 > Decimal(pm10_text))) if observed_pair else ""
                self.assertEqual(qa["pm25_high_iqr_candidate"], high)
                self.assertEqual(qa["pm25_gt_pm10"], pair)
                high_counts[high] += 1
                pair_counts[pair] += 1
                both_flags += high == pair == "1"

                missing = sum(observation[column] == "NA" for column in RAW_COLUMNS)
                rows_with_missing += missing > 0
                self.assertEqual(int(qa["raw_missing_cell_count"]), missing)
                self.assertEqual(int(qa["raw_numeric_predictor_missing_count"]), sum(observation[col] == "NA" for col in PREDICTORS))
                self.assertEqual(qa["raw_wd_missing"], "1" if observation["wd"] == "NA" else "0")
                if pm25 is not None and pm25 > max_pm25:
                    max_pm25 = pm25
                    peak_key = observation["station"], observation["datetime"], observation["No"]

        self.assertEqual(high_counts, {"1": 19_142, "0": 392_887, "": 8_739})
        self.assertEqual(pair_counts, {"1": 21_312, "0": 390_501, "": 8_955})
        self.assertEqual(rows_with_missing, 38_600)
        self.assertEqual(both_flags, 1_959)
        self.assertEqual(max_pm25, Decimal("999"))
        self.assertEqual(peak_key, ("Wanshouxigong", "2016-02-08 02:00", "25779"))


class PreparationLogicTest(unittest.TestCase):
    preparation = prepare_observation_layer

    @staticmethod
    def write_source(path, rows):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(RAW_COLUMNS)
            for number, hour, pm25, pm10 in rows:
                writer.writerow([number, 2013, 3, 1, hour, pm25, pm10, *([1] * 8), "N", 1, "Aotizhongxin"])

    def test_sorts_input_and_applies_strict_flags_with_missing_readings(self):
        hours = {START + timedelta(hours=i) for i in range(3)}
        with TemporaryDirectory() as directory, patch.object(self.preparation, "EXPECTED_HOURS", hours):
            path = Path(directory) / "station.csv"
            self.write_source(path, [(3, 2, "NA", "4"), (1, 0, "247.5", "247.5"), (2, 1, "247.6", "NA")])
            obs_csv, qa_csv = io.StringIO(), io.StringIO()
            self.preparation.write_station(path, "Aotizhongxin", float(UPPER_FENCE), csv.writer(obs_csv), csv.writer(qa_csv))
            observations = list(csv.DictReader(io.StringIO(obs_csv.getvalue()), fieldnames=OBSERVATION_COLUMNS))
            quality = list(csv.DictReader(io.StringIO(qa_csv.getvalue()), fieldnames=QUALITY_COLUMNS))

        self.assertEqual([row["No"] for row in observations], ["1", "2", "3"])
        self.assertEqual([row["PM2.5"] for row in observations], ["247.5", "247.6", "NA"])
        self.assertEqual([row["target_observed"] for row in observations], ["1", "1", "0"])
        self.assertEqual([row["PM10_missing"] for row in observations], ["0", "1", "0"])
        self.assertEqual([row["pm25_high_iqr_candidate"] for row in quality], ["0", "1", ""])
        self.assertEqual([row["pm25_gt_pm10"] for row in quality], ["0", "", ""])

    def test_rejects_duplicate_keys_invalid_times_and_incomplete_source_grid(self):
        hours = {START, START + timedelta(hours=1)}
        cases = {
            "Duplicate station/datetime": [(1, 0, 4, 5), (2, 0, 4, 5)],
            "Duplicate source No": [(1, 0, 4, 5), (1, 1, 4, 5)],
            "Invalid source row identifier or calendar components": [(1, 24, 4, 5)],
            "Hourly grid mismatch": [(1, 0, 4, 5)],
        }
        with TemporaryDirectory() as directory, patch.object(self.preparation, "EXPECTED_HOURS", hours):
            path = Path(directory) / "station.csv"
            for message, rows in cases.items():
                with self.subTest(message=message):
                    self.write_source(path, rows)
                    with self.assertRaisesRegex(ValueError, message):
                        self.preparation.read_station(path, "Aotizhongxin")


if __name__ == "__main__":
    unittest.main()
