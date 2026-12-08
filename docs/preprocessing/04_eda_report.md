# Phase 3. Exploratory data analysis

**BLM4143 Artificial Intelligence** · Air Quality Level Prediction Using PM2.5 Estimation

The observation layer contains **420,768 station-hours** from **12 stations** between **2013-03-01 00:00** and **2017-02-28 23:00**, using the recorded timestamps. **412,029 (97.92%)** have observed PM2.5 and **8,739 (2.08%)** have missing PM2.5. The QA sidecar matched all observation keys one-to-one.

Inputs were [observations.csv](../../data/interim/observations.csv) and [quality_flags.csv](../../data/interim/quality_flags.csv). Definitions and prior checks come from the [Phase 1 audit](01_data_audit.md), [Phase 2A decision plan](02_cleaning_decision_plan.md), and [observation layer validation](03_observation_layer_validation.md).

## Descriptive statistics

Statistics use all observed values for each of the 11 original numerical measurements. The standard deviation is the sample standard deviation. Quantiles use linear interpolation. The observed count varies by measurement.

| Measurement | Unit | Observed | Mean | SD | Min | Median | P95 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PM2.5 | µg/m³ | 412,029 | 79.79 | 80.82 | 2.00 | 55.00 | 242.00 | 999.00 |
| PM10 | µg/m³ | 414,319 | 104.60 | 91.77 | 2.00 | 82.00 | 279.00 | 999.00 |
| SO2 | µg/m³ | 411,747 | 15.83 | 21.65 | 0.29 | 7.00 | 60.00 | 500.00 |
| NO2 | µg/m³ | 408,652 | 50.64 | 35.13 | 1.03 | 43.00 | 117.00 | 290.00 |
| CO | µg/m³ | 400,067 | 1,230.77 | 1,160.18 | 100.00 | 900.00 | 3,500.00 | 10,000.00 |
| O3 | µg/m³ | 407,491 | 57.37 | 56.66 | 0.21 | 45.00 | 177.00 | 1,071.00 |
| TEMP | °C | 420,370 | 13.54 | 11.44 | -19.90 | 14.50 | 30.60 | 41.60 |
| PRES | hPa | 420,375 | 1,010.75 | 10.47 | 982.40 | 1,010.40 | 1,027.90 | 1,042.80 |
| DEWP | °C | 420,365 | 2.49 | 13.79 | -43.40 | 3.10 | 22.10 | 29.10 |
| RAIN | mm | 420,378 | 0.06 | 0.82 | 0.00 | 0.00 | 0.00 | 72.50 |
| WSPM | m/s | 420,450 | 1.73 | 1.25 | 0.00 | 1.40 | 4.30 | 13.20 |

## PM2.5 distribution

Hourly PM2.5 is right-skewed. The mean is **79.79 µg/m³** and the median is **55 µg/m³**. The middle half lies between **20 and 111 µg/m³**. The 95th and 99th percentiles are **242** and **370 µg/m³**, respectively. The maximum is **999 µg/m³** at Wanshouxigong on 2016-02-08 02:00 (source `No` 25,779).

![Observed hourly PM2.5 histogram and overall boxplot](../../results/figures/preprocessing/01_pm25_distribution.png)

The log-count histogram makes the sparse upper tail visible. The boxplot uses 1.5 × IQR whiskers and displays all points outside them. Both panels use the full observed range and exclude only missing PM2.5 from the statistic.

## Station comparisons

**Dongsi** has the highest observed mean (**86.19 µg/m³**) and **Dingling** has the lowest (**65.99 µg/m³**). Station medians range from **41 to 61 µg/m³**. Each station contributes 35,064 scheduled rows with its own observed denominator.

| Station | Observed PM2.5 | Missing PM2.5 | Mean (µg/m³) | Median (µg/m³) |
| --- | --- | --- | --- | --- |
| Dongsi | 34,314 | 750 | 86.19 | 61.00 |
| Wanshouxigong | 34,368 | 696 | 85.02 | 60.00 |
| Nongzhanguan | 34,436 | 628 | 84.84 | 59.00 |
| Gucheng | 34,418 | 646 | 83.85 | 60.00 |
| Wanliu | 34,682 | 382 | 83.37 | 59.00 |
| Guanyuan | 34,448 | 616 | 82.93 | 59.00 |
| Aotizhongxin | 34,139 | 925 | 82.77 | 58.00 |
| Tiantan | 34,387 | 677 | 82.16 | 59.00 |
| Shunyi | 34,151 | 913 | 79.49 | 55.00 |
| Changping | 34,290 | 774 | 71.10 | 46.00 |
| Huairou | 34,111 | 953 | 69.63 | 47.00 |
| Dingling | 34,285 | 779 | 65.99 | 41.00 |

![Boxplots of all observed PM2.5 readings at the 12 stations](../../results/figures/preprocessing/02_pm25_by_station.png)

Station boxes overlap substantially and the upper tails extend well beyond the middle half. The mean markers show how high readings pull station averages toward the upper tail. Whiskers use station-specific quartiles.

## Temporal and seasonal patterns

Daily and monthly means pool available station-hours in each period. Every observed station-hour gets equal weight. The **1,461 daily** and **48 monthly** summaries retain each period's observed and scheduled counts. Daily coverage ranges from **153 to 288** observed values out of **288** scheduled station-hours. Missing readings can change which stations contribute to a period.

![Daily and calendar-month means for PM2.5 from March 2013 through February 2017](../../results/figures/preprocessing/03_daily_monthly_pm25.png)

Daily means show brief peaks that the monthly means smooth over. The highest daily mean is **472.57 µg/m³** on **2015-12-01** (285/288 observed). The highest monthly mean is **150.52 µg/m³** in **2015-12** (8,765/8,928 observed).

Seasonal groups pool recorded months across all years. Winter is December–February, spring is March–May, summer is June–August, and autumn is September–November. Calendar-year summaries cover the available months in each year.

| Season | Observed PM2.5 | Mean (µg/m³) | Median (µg/m³) |
| --- | --- | --- | --- |
| Winter | 101,907 | 95.48 | 56.00 |
| Spring | 103,705 | 76.97 | 58.00 |
| Summer | 103,671 | 64.67 | 51.00 |
| Autumn | 102,746 | 82.33 | 56.00 |

| Year | Days covered | Calendar coverage | Observed PM2.5 | Mean (µg/m³) | Median (µg/m³) |
| --- | --- | --- | --- | --- | --- |
| 2013 | 306 | Partial | 86,897 | 80.04 | 59.00 |
| 2014 | 365 | Full | 102,260 | 85.58 | 63.00 |
| 2015 | 365 | Full | 102,993 | 79.63 | 52.00 |
| 2016 | 366 | Full | 103,151 | 71.93 | 48.00 |
| 2017 | 59 | Partial | 16,728 | 92.68 | 46.00 |

![PM2.5 seasonal and annual means and medians, with partial edge years marked](../../results/figures/preprocessing/04_seasonal_yearly_pm25.png)

**Winter** has the highest pooled mean (**95.48 µg/m³**) and **Summer** the lowest (**64.67 µg/m³**). The full-calendar-year means decline from 85.58 in 2014, 79.63 in 2015, to 71.93 in 2016 (all in µg/m³). The hatched bars indicate the partial years at either end of the dataset.

## Correlation analysis

Pearson coefficients use pairwise complete observations at the same station-hour. Each coefficient uses its own count of rows where both measurements are observed. The calculation is pooled across stations and periods.

| Measurement paired with PM2.5 | Observed pairs | Pearson r |
| --- | --- | --- |
| PM10 | 411,813 | +0.884 |
| SO2 | 408,331 | +0.482 |
| NO2 | 405,282 | +0.667 |
| CO | 396,867 | +0.790 |
| O3 | 403,884 | -0.150 |
| TEMP | 411,631 | -0.131 |
| PRES | 411,636 | +0.019 |
| DEWP | 411,626 | +0.115 |
| RAIN | 411,639 | -0.014 |
| WSPM | 411,712 | -0.272 |

![Pairwise Pearson correlation heatmap of PM2.5 and original numeric measurements](../../results/figures/preprocessing/05_measurement_correlations.png)

PM2.5 has its strongest positive observed association with **PM10 (r = +0.884)** and its most negative with **WSPM (r = -0.272)** in this set. Shared seasonality, station differences, and contemporaneous conditions can affect the coefficients. These are pooled descriptive associations.

## Missing data

The 18 source fields contain **74,027 missing cells (0.98%)**. **CO** has the highest overall missingness (**20,701 values, 4.92%**). The largest station-column rate is **CO at Dongsi** (**3,197 values, 9.12%**).

![Overall missing percentages and a station-by-field missingness heatmap](../../results/figures/preprocessing/06_missingness_by_column_and_station.png)

The heatmap shows that missingness varies by station and field. PM2.5 missingness spans **1.09%** at Wanliu to **2.72%** at Huairou. Overall column rates divide by all station-hours. Each station cell divides by that station's scheduled rows. The Phase 2A run analysis provides outage durations behind these rates.

## High PM2.5 and consistency flags

The documented pooled IQR fence of **247.5 µg/m³** marks **19,142 observed readings (4.65%)** as high candidates. Group rates divide by observed PM2.5. The threshold is an audit convention for describing the upper tail.

| Season | High candidates | Observed PM2.5 | High rate |
| --- | --- | --- | --- |
| Winter | 9,454 | 101,907 | 9.28% |
| Spring | 3,242 | 103,705 | 3.13% |
| Summer | 634 | 103,671 | 0.61% |
| Autumn | 5,812 | 102,746 | 5.66% |

![High PM2.5 candidate rates by station and calendar month](../../results/figures/preprocessing/07_high_pm25_patterns.png)

High readings are concentrated in time. **Winter** has the highest rate (**9.28%**) and accounts for **49.39%** of all candidates. The peak month by rate is **2015-12** with **1,913 of 8,765** observed readings (**21.83%**). Station rates range from **2.99%** at Huairou to **5.77%** at Dongsi. This comparison describes concentration across groups.

PM2.5 exceeds PM10 in **21,312 of 411,813 observed pairs (5.18%)**. Both audit flags are present in **1,959** rows. Among the reversals the median positive gap is **19 µg/m³**, the 95th percentile is **66 µg/m³**, and **3,882 (18.22%)** have a gap of at most 5 µg/m³.

![Density of observed PM2.5 and PM10 pairs and reversal rates by station](../../results/figures/preprocessing/08_pm25_pm10_consistency.png)

The region above the equality line represents PM2.5 greater than PM10. **Dingling** has the highest station reversal rate (**8.61%**). A reversal is a review flag. Establishing a cause or confirming an error would require evidence about the paired source measurements. Rows missing either measurement are outside the paired denominator.

## PM2.5 and meteorology

The chart groups observed PM2.5 by fixed weather ranges at the same station-hour. A row contributes to a panel when both PM2.5 and that weather variable are observed. Dots show medians and bars span the 25th to 75th percentiles of PM2.5 within each bin. The bars show spread among readings. The CSV gives the observed and eligible counts for each bin.

![PM2.5 medians and interquartile ranges by observed weather measurement bins](../../results/figures/preprocessing/09_pm25_and_meteorology.png)

Median PM2.5 is **77 µg/m³** below 1 m/s and **13 µg/m³** at 4 m/s or above (111,186 and 26,465 observed pairs). It is **61 µg/m³** below 0 °C and **48 µg/m³** at 30 °C or above. For zero rainfall the median is **56 µg/m³**, versus **55 µg/m³** above 5 mm (395,509 versus 1,120 observed pairs). Pressure-bin medians span **23–65 µg/m³**, and dew-point-bin medians span **19–82 µg/m³**. The bins pool different stations, seasons, and background conditions.

## Limitations and modeling-team handoff

- Missingness is concentrated in some station-variable combinations and outages. Observed-only summaries describe the available readings, and coverage varies by period and across pairs.
- The data contain repeated hourly observations at the same stations. The temporal and pooled weather patterns support descriptive comparisons without causal attribution. Calendar coverage differs in the first and last years.
- Coordinate evaluation coverage with Emre. Track how often each evaluation period has a real label and report coverage by station, calendar period, and predictor-missingness status. Report prediction errors across the observed concentration range when an evaluation plan is approved.
- Base future feature and model choices on the approved chronological training and validation workflow and on what is available at prediction time. Reserve the full-period statistics, correlations, and IQR fence here for descriptive reporting. Keep the QA sidecar and the `target_observed` eligibility indicator outside model inputs.

## Reproduce the analysis

Run `python -B -m air_quality.data.run_eda` from the project root with PYTHONPATH set to src in a Python environment with Pandas, Matplotlib (3.10 or newer), and NumPy. This execution used Pandas 3.1.1, Matplotlib 3.11.2, and NumPy 2.4.6.

[eda_summary.csv](eda_summary.csv) is a long-format table indexed by `section`, `group`, `variable`, and `statistic`. `n_used` is the available reading, observed-pair, or evaluated-flag count relevant to the statistic. `n_total` is the size of the corresponding reference group. Missingness rates use `n_total`, whereas QA flag rates use `n_used`.
