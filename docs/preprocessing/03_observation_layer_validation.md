# Phase 2B-1. Observation layer validation

**BLM4143 Artificial Intelligence** · Air Quality Level Prediction Using PM2.5 Estimation

The canonical observation layer contains **420,768 rows** from **12 stations**, with **35,064 hourly observations per station**. Each station covers 2013-03-01 00:00 through 2017-02-28 23:00, inclusive. The outputs use `(station, datetime)` as a unique one-to-one join key.

The input contract comes from the [Phase 1 audit](01_data_audit.md), [audit profile](data_profile.json), [Phase 2A plan](02_cleaning_decision_plan.md), and [missing-run analysis](missing_run_analysis.csv).

## Output contract

- [observations.csv](../../data/interim/observations.csv) has 30 columns. It preserves the 18 source fields verbatim, including `No`, numeric text, compass labels, and the literal `NA` missing marker. Read `NA` as missing when importing the CSV. The `datetime` field uses `YYYY-MM-DD HH:MM` as recorded, with no timezone conversion.
- `target_observed` is `1` for finite observed PM2.5 and `0` for missing PM2.5. Use it for label eligibility. The ten `<column>_missing` indicators are `1` for missing original numeric measurements and `0` for observed values. They cover `PM10`, `SO2`, `NO2`, `CO`, `O3`, `TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`. The calendar components and `No` are required source fields.
- [quality_flags.csv](../../data/interim/quality_flags.csv) has 7 columns and one row for every observation key. The PM2.5 flags use `1` for a candidate, `0` for an evaluated negative result, and an empty field when the required readings are missing. `raw_missing_cell_count` counts missing fields among the 18 source columns. `raw_numeric_predictor_missing_count` sums the ten original numeric predictor masks, and `raw_wd_missing` records missing wind direction.

For Emre's handoff, use `target_observed` for eligibility and `PM2.5` as the label. Treat `No` as a source reference and `(station, datetime)` as the key. Keep the entire quality sidecar out of the feature matrix, since the PM2.5 flags and the all-fields missing count can reveal the target. Select approved inputs explicitly.

## Missingness and quality findings

There are **74,027 missing source cells (0.98%)** across **38,600 rows (9.17%)**. The numeric predictor indicators mark **63,466** missing values. `wd` is missing on **1,822** rows. There are **412,029 observed PM2.5 labels (97.92%)** and **8,739 missing labels (2.08%)**. Every missing-label hour is present in both files.

The documented audit fence flags PM2.5 strictly above **247.5 µg/m³**. It marks **19,142 of 412,029 observed readings (4.65%)** and is unevaluated on **8,739** rows. The consistency flag marks **21,312 of 411,813 observed PM2.5/PM10 pairs (5.18%)** and is unevaluated on **8,955** rows. **1,959** rows meet both conditions. Both flags are for review. The raw measurements, including the 999 µg/m³ PM2.5 maximum, are preserved.

### By station

| Station | Rows | Missing source cells | Missing PM2.5 | High PM2.5 candidates | PM2.5 > PM10 |
| --- | --- | --- | --- | --- | --- |
| Aotizhongxin | 35,064 | 7,271 | 925 | 1,717 | 1,183 |
| Changping | 35,064 | 5,166 | 774 | 1,152 | 1,684 |
| Dingling | 35,064 | 7,015 | 779 | 1,142 | 2,949 |
| Dongsi | 35,064 | 7,600 | 750 | 1,979 | 2,156 |
| Guanyuan | 35,064 | 5,279 | 616 | 1,632 | 1,369 |
| Gucheng | 35,064 | 4,728 | 646 | 1,704 | 1,591 |
| Huairou | 35,064 | 7,485 | 953 | 1,021 | 1,485 |
| Nongzhanguan | 35,064 | 4,090 | 628 | 1,973 | 1,850 |
| Shunyi | 35,064 | 8,523 | 913 | 1,593 | 1,884 |
| Tiantan | 35,064 | 5,277 | 677 | 1,631 | 1,620 |
| Wanliu | 35,064 | 6,447 | 382 | 1,723 | 1,902 |
| Wanshouxigong | 35,064 | 5,146 | 696 | 1,875 | 1,639 |

### By source column

| Source column | Missing count | Share of observations |
| --- | --- | --- |
| CO | 20,701 | 4.92% |
| O3 | 13,277 | 3.16% |
| NO2 | 12,116 | 2.88% |
| SO2 | 9,021 | 2.14% |
| PM2.5 | 8,739 | 2.08% |
| PM10 | 6,449 | 1.53% |
| wd | 1,822 | 0.43% |
| DEWP | 403 | 0.10% |
| TEMP | 398 | 0.09% |
| PRES | 393 | 0.09% |
| RAIN | 390 | 0.09% |
| WSPM | 318 | 0.08% |
| No | 0 | 0.00% |
| year | 0 | 0.00% |
| month | 0 | 0.00% |
| day | 0 | 0.00% |
| hour | 0 | 0.00% |
| station | 0 | 0.00% |

## Validation and reproduction

| Preparation check | Result |
| --- | --- |
| Exact source inventory and headers | Passed for all 12 CSVs |
| Station labels, source row identifiers, and Gregorian timestamps | Passed for all 420,768 rows |
| Unique hourly keys and full chronological grid at every station | Passed with zero gaps and duplicate keys |
| Per-station row counts, source missingness, target eligibility, flag counts, and measurement domain checks | Matched Phase 1 |
| Original CSV SHA-256 checksums | Matched before and after preparation for all 12 sources |

Run `python -B -m air_quality.data.prepare_observation_layer` from the project root with PYTHONPATH set to src to regenerate these outputs. Run `python -B -m unittest discover -s tests -v` for independent checks of every source field and indicator, the sorted one-to-one join, flag rules and boundaries, and the pinned source and prior-report SHA-256 checksums.
