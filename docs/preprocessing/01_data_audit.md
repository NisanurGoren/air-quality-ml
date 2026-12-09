# Phase 1. Raw data inspection and quality audit

**BLM4143 Artificial Intelligence** · Air Quality Level Prediction Using PM2.5 Estimation

The audit read **12 original station CSVs** in `PRSA_Data_20130301-20170228/`, with **420,768 rows and 18 columns** in the combined dataset. **38,600 (9.17%)** of rows contain a missing field. **8,739 (2.08%)** of rows are missing the PM2.5 target.

The published dataset describes hourly observations from 2013-03-01 through 2017-02-28 and uses `NA` for missing values. [UCI Beijing Multi-Site Air Quality documentation](https://archive.ics.uci.edu/dataset/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality)

## Source inventory and schema

Each station file passed the expected header and 18-field record-width checks. The station table identifies every file by its station name. Filenames follow `PRSA_Data_<station>_20130301-20170228.csv`.

| Type | Columns |
| --- | --- |
| Integer | `No`, `year`, `month`, `day`, `hour` |
| Floating-point measurement | `PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `O3`, `TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM` |
| Categorical text | `wd`, `station` |

The numeric fields contained 0 (0.00%) nonmissing tokens that failed integer or finite-number parsing. The files contain 0 (0.00%) station labels that differ from their filename station.

## Timestamp and record integrity

The expected grid runs from **2013-03-01 00:00** through **2017-02-28 23:00**, inclusive, using the calendar components as stored. It contains **35,064 hours per station** and **420,768 station-hours**. Coverage is based on distinct valid station-hour keys within the expected grid.

| Check | Count and rate |
| --- | --- |
| Missing expected station-hours | 0 (0.00%) |
| Invalid or incomplete timestamps | 0 (0.00%) |
| Valid timestamps outside the expected period | 0 (0.00%) |
| Timestamps earlier than the preceding valid timestamp in the same file | 0 (0.00%) |
| Rows without a usable station-hour key | 0 (0.00%) |
| Duplicate full records beyond the first in each group | 0 (0.00%) |
| Duplicate station-hour records beyond the first in each group | 0 (0.00%) |

There were **0 full-record duplicate groups** and **0 repeated station-hour groups**. Full records are compared across all 18 original field strings. Station-hour keys use the exact station label and a validated Gregorian date and hour.

## Missing values

There are **74,027 (0.98%)** missing cells across all 7,573,824 cells. That includes 74,027 `NA` fields and 0 blank or whitespace-only fields. Column rates use all 420,768 rows.

| Column | Missing count | Missing rate |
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

### Station comparison

**Shunyi** has the most rows with a missing field and **Nongzhanguan** has the fewest. For the target specifically, **Huairou** has the most missing rows and **Wanliu** has the fewest. The first two rates below use station rows. The final rate uses station cells. `missing_values.csv` contains every station-by-column count and rate.

| Station | Rows | Missing hours | Rows with missing fields | Missing PM2.5 | Missing cells |
| --- | --- | --- | --- | --- | --- |
| Aotizhongxin | 35,064 | 0 | 3,249 (9.27%) | 925 (2.64%) | 7,271 (1.15%) |
| Changping | 35,064 | 0 | 2,383 (6.80%) | 774 (2.21%) | 5,166 (0.82%) |
| Dingling | 35,064 | 0 | 3,758 (10.72%) | 779 (2.22%) | 7,015 (1.11%) |
| Dongsi | 35,064 | 0 | 4,726 (13.48%) | 750 (2.14%) | 7,600 (1.20%) |
| Guanyuan | 35,064 | 0 | 2,801 (7.99%) | 616 (1.76%) | 5,279 (0.84%) |
| Gucheng | 35,064 | 0 | 2,560 (7.30%) | 646 (1.84%) | 4,728 (0.75%) |
| Huairou | 35,064 | 0 | 3,356 (9.57%) | 953 (2.72%) | 7,485 (1.19%) |
| Nongzhanguan | 35,064 | 0 | 1,950 (5.56%) | 628 (1.79%) | 4,090 (0.65%) |
| Shunyi | 35,064 | 0 | 4,870 (13.89%) | 913 (2.60%) | 8,523 (1.35%) |
| Tiantan | 35,064 | 0 | 2,221 (6.33%) | 677 (1.93%) | 5,277 (0.84%) |
| Wanliu | 35,064 | 0 | 4,430 (12.63%) | 382 (1.09%) | 6,447 (1.02%) |
| Wanshouxigong | 35,064 | 0 | 2,296 (6.55%) | 696 (1.98%) | 5,146 (0.82%) |

## PM2.5 target quality

**412,029 (97.92%)** of station rows have a finite numeric PM2.5 reading. Among these, 0 (0.00%) are negative and 0 (0.00%) are zero. The target has 0 (0.00%) nonmissing parse failures.

PM2.5 has **2,837 runs of consecutive hours with missing readings**, including 42 lasting at least 24 hours. The longest run lasted **343 hours** at Aotizhongxin, from 2014-12-17 10:00 through 2014-12-31 16:00, inclusive.

The median is **55 µg/m³** and the 99th percentile is **370 µg/m³**. The highest reading is **999 µg/m³** at Wanshouxigong on 2016-02-08 02:00 (source `No` 25,779).

PM2.5 exceeded PM10 in **21,312 (5.18%)** of the 411,813 rows with both readings available. These are cross-field consistency flags. Confirm the paired measurements against station records before deciding whether either value is erroneous.

The pooled PM2.5 IQR screen flagged **19,142 (4.65%)** above 247.5 µg/m³ and 0 (0.00%) below -116.5 µg/m³.

| Station | Longest missing PM2.5 run (h) | Maximum (µg/m³) | Above pooled upper fence | PM2.5 > PM10 |
| --- | --- | --- | --- | --- |
| Aotizhongxin | 343 | 898 | 1,717 (5.03%) | 1,183 (3.47%) |
| Changping | 167 | 882 | 1,152 (3.36%) | 1,684 (4.91%) |
| Dingling | 72 | 881 | 1,142 (3.33%) | 2,949 (8.61%) |
| Dongsi | 58 | 737 | 1,979 (5.77%) | 2,156 (6.29%) |
| Guanyuan | 71 | 680 | 1,632 (4.74%) | 1,369 (3.98%) |
| Gucheng | 54 | 770 | 1,704 (4.95%) | 1,591 (4.62%) |
| Huairou | 208 | 762 | 1,021 (2.99%) | 1,485 (4.36%) |
| Nongzhanguan | 56 | 844 | 1,973 (5.73%) | 1,850 (5.37%) |
| Shunyi | 197 | 941 | 1,593 (4.66%) | 1,884 (5.52%) |
| Tiantan | 24 | 821 | 1,631 (4.74%) | 1,620 (4.71%) |
| Wanliu | 23 | 957 | 1,723 (4.97%) | 1,902 (5.49%) |
| Wanshouxigong | 43 | 999 | 1,875 (5.46%) | 1,639 (4.77%) |

Station upper-fence rates use finite PM2.5 readings. Cross-field flag rates use paired readings. The checks can overlap.

## Descriptive statistics

The table includes every numerical field. It uses finite parsed values, sample standard deviation, and linearly interpolated quartiles. Values are displayed to at most two decimal places. The JSON also includes p95 and p99.

| Column | Unit | Count | Mean | SD | Min | Q1 | Median | Q3 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No | — | 420,768 | 17,532.5 | 10,122.12 | 1 | 8,766.75 | 17,532.5 | 26,298.25 | 35,064 |
| year | — | 420,768 | 2,014.66 | 1.18 | 2,013 | 2,014 | 2,015 | 2,016 | 2,017 |
| month | — | 420,768 | 6.52 | 3.45 | 1 | 4 | 7 | 10 | 12 |
| day | — | 420,768 | 15.73 | 8.8 | 1 | 8 | 16 | 23 | 31 |
| hour | — | 420,768 | 11.5 | 6.92 | 0 | 5.75 | 11.5 | 17.25 | 23 |
| PM2.5 | µg/m³ | 412,029 | 79.79 | 80.82 | 2 | 20 | 55 | 111 | 999 |
| PM10 | µg/m³ | 414,319 | 104.6 | 91.77 | 2 | 36 | 82 | 145 | 999 |
| SO2 | µg/m³ | 411,747 | 15.83 | 21.65 | 0.29 | 3 | 7 | 20 | 500 |
| NO2 | µg/m³ | 408,652 | 50.64 | 35.13 | 1.03 | 23 | 43 | 71 | 290 |
| CO | µg/m³ | 400,067 | 1,230.77 | 1,160.18 | 100 | 500 | 900 | 1,500 | 10,000 |
| O3 | µg/m³ | 407,491 | 57.37 | 56.66 | 0.21 | 11 | 45 | 82 | 1,071 |
| TEMP | °C | 420,370 | 13.54 | 11.44 | -19.9 | 3.1 | 14.5 | 23.3 | 41.6 |
| PRES | hPa | 420,375 | 1,010.75 | 10.47 | 982.4 | 1,002.3 | 1,010.4 | 1,019 | 1,042.8 |
| DEWP | °C | 420,365 | 2.49 | 13.79 | -43.4 | -8.9 | 3.1 | 15.1 | 29.1 |
| RAIN | mm | 420,378 | 0.06 | 0.82 | 0 | 0 | 0 | 0 | 72.5 |
| WSPM | m/s | 420,450 | 1.73 | 1.25 | 0 | 0.9 | 1.4 | 2.2 | 13.2 |

## Domain checks and potential outliers

The six pollutant concentrations, rainfall, wind speed, and pressure contained **0** invalid negative values. Pressure also contained 0 zeros. Negative air temperatures (64,249) and dew points (185,393) are permissible in Celsius.

The 1.5 × IQR screen compares pooled measurements strictly below or above the fences. It identifies potential outliers for review. For rainfall, the screen uses positive readings to compare wet-hour intensities, while the descriptive statistics include dry hours. IDs and time components are covered by the structural checks.

| Measurement | Screened | Lower fence | Upper fence | Below | Above | Flagged rate |
| --- | --- | --- | --- | --- | --- | --- |
| PM2.5 | 412,029 | -116.5 | 247.5 | 0 | 19,142 | 4.65% |
| PM10 | 414,319 | -127.5 | 308.5 | 0 | 14,658 | 3.54% |
| SO2 | 411,747 | -22.5 | 45.5 | 0 | 35,566 | 8.64% |
| NO2 | 408,652 | -49 | 143 | 0 | 7,021 | 1.72% |
| CO | 400,067 | -1,000 | 3,000 | 0 | 28,054 | 7.01% |
| O3 | 407,491 | -95.5 | 188.5 | 0 | 16,599 | 4.07% |
| TEMP | 420,370 | -27.2 | 53.6 | 0 | 0 | 0.00% |
| PRES | 420,375 | 977.25 | 1,044.05 | 0 | 0 | 0.00% |
| DEWP | 420,365 | -44.9 | 51.1 | 0 | 0 | 0.00% |
| RAIN | 16,520 | -1.6 | 3.2 | 0 | 1,957 | 11.85% |
| WSPM | 420,450 | -1.05 | 4.15 | 0 | 23,079 | 5.49% |

## Recommended cleaning decisions for Phase 2

1. Use station and validated timestamp as the observation key. Keep `No` as a source row reference for traceability.

2. Preserve missing-target rows for coverage analysis. Use observed PM2.5 as the supervised target and keep a record of omitted target hours, particularly the long runs.

3. Profile missing predictor runs by station and variable. Consider gap-length-aware treatment and retain missingness indicators where missingness is informative. Base any forecasting imputation on information available at prediction time.

4. Review large PM2.5 values and PM2.5/PM10 reversals with nearby stations, adjacent hours, and source quality notes. Keep plausible pollution peaks and apply documented corrections only where source evidence supports them.
