# Phase 2A. Cleaning decision plan and missing data patterns

**BLM4143 Artificial Intelligence** · Air Quality Level Prediction Using PM2.5 Estimation

Use observed PM2.5 labels, a training-fitted station median for missing numeric predictors, and an explicit missing category for wind direction. Keep the hourly station grid for validation and later lag features. Complete-case deletion is a coverage baseline. Limited forward filling is a candidate experiment for selected weather variables.

## Phase 1 verification

The Phase 1 audit was recomputed from the 12 original station files and matched all four existing reports exactly in memory. The raw data contain **420,768 rows and 18 columns** with **35,064 hourly observations per station**. The audit found zero missing station-hours, invalid timestamps, duplicate full records, duplicate station-hour keys, or invalid negative measurements. All **74,027 missing cells (0.98%)** use `NA`. They occur in **38,600 rows (9.17%)**.

The Phase 2A script also checks each station's complete hourly sequence and reconciles missing counts for all 18 columns, target run counts and longest endpoints, and the Phase 1 PM2.5 flags against the JSON profile. Verification references are [the audit report](01_data_audit.md), [the JSON profile](data_profile.json), [the missing-value counts](missing_values.csv), and [the station summary](station_summary.csv).

## Predictor gaps

A run consists of consecutive missing readings for one field at one station. Both endpoints are inclusive and use the timestamps as recorded in the source. Pooled counts sum station-level runs. A missing predictor hour in this section represents one missing cell for a specific field, station, and hour. Multiple predictors may be missing on the same row.

There were **65,288 missing predictor cells in 20,810 runs**. Single-hour gaps account for **14,403 runs (69.21%)**. The **270 runs of at least 24 hours (1.30% of runs)** account for **24,656 missing predictor cells (37.76%)**. CO alone has **20,701 missing cells**, of which **10,903 (52.67%)** are in runs lasting at least 24 hours. All runs of at least 24 hours were in pollutant predictors. The station label and `year`, `month`, `day`, and `hour` were complete. `No` was also complete and serves as a source row identifier.

| Predictor | Missing cells | Runs | 1 h | 2–3 h | 4–23 h | ≥24 h | Longest (h) | Example longest gap by station, inclusive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PM10 | 6,449 | 2,321 | 1,521 | 524 | 247 | 29 | 343 | Aotizhongxin, 2014-12-17 10:00 to 2014-12-31 16:00 |
| SO2 | 9,021 | 2,846 | 1,853 | 651 | 290 | 52 | 457 | Tiantan, 2014-05-15 09:00 to 2014-06-03 09:00 |
| NO2 | 12,116 | 3,743 | 2,536 | 782 | 370 | 55 | 900 | Dongsi, 2014-01-19 09:00 to 2014-02-25 20:00 |
| CO | 20,701 | 4,767 | 3,160 | 995 | 529 | 83 | 1,517 | Dongsi, 2013-06-11 12:00 to 2013-08-13 16:00 |
| O3 | 13,277 | 4,550 | 3,187 | 861 | 451 | 51 | 497 | Shunyi, 2016-09-05 17:00 to 2016-09-26 09:00 |
| TEMP | 398 | 234 | 186 | 21 | 27 | 0 | 7 | Gucheng, 2013-08-13 00:00 to 2013-08-13 06:00 |
| PRES | 393 | 235 | 187 | 23 | 25 | 0 | 7 | Gucheng, 2013-08-13 00:00 to 2013-08-13 06:00 |
| DEWP | 403 | 237 | 188 | 22 | 27 | 0 | 7 | Gucheng, 2013-08-13 00:00 to 2013-08-13 06:00 |
| RAIN | 390 | 238 | 191 | 23 | 24 | 0 | 6 | Aotizhongxin, 2016-09-25 19:00 to 2016-09-26 00:00 |
| wd | 1,822 | 1,439 | 1,239 | 148 | 52 | 0 | 13 | Huairou, 2015-02-20 21:00 to 2015-02-21 09:00 |
| WSPM | 318 | 200 | 155 | 21 | 24 | 0 | 5 | Aotizhongxin, 2016-09-25 19:00 to 2016-09-25 23:00 |
| **All predictors** | **65,288** | **20,810** | **14,403** | **4,071** | **2,066** | **270** | **1,517** | |

Shunyi had the most missing predictor cells (**7,610**) and runs (**2,880**). Dongsi had **6,850** missing predictor cells in **1,235** runs, including the longest predictor gap. Nongzhanguan had the fewest missing predictor cells (**3,462**). The [missing-run CSV](missing_run_analysis.csv) gives the exact length distribution for all **216 station-column groups**. Each row reports the number of runs at that length and its share of the group's runs and missing hours. For tied longest runs, the CSV gives the earliest interval and the number of ties. A zero-length row indicates a group with no missing values, with empty share and date fields.

## PM2.5 target gaps and complete-case coverage

There were **8,739 missing PM2.5 readings (2.08% of rows)** in **2,837 runs**. The distribution was **1,653** one-hour runs, **821** runs of 2–3 hours, **321** runs of 4–23 hours, and **42** runs of at least 24 hours. The ≥24-hour runs account for **2,555 missing labels (29.24%)**. Aotizhongxin's **343-hour** target gap ran from 2014-12-17 10:00 to 2014-12-31 16:00, exactly matching its longest PM10 gap. Huairou had the highest target missing count (**953 of 35,064, 2.72%**), and Wanliu had the lowest (**382 of 35,064, 1.09%**).

| PM2.5 label | All audited predictors present | At least one predictor missing | Total |
| --- | ---: | ---: | ---: |
| Observed | 382,168 | 29,861 | 412,029 |
| Missing | 2,124 | 6,615 | 8,739 |
| **Total** | **384,292** | **36,476** | **420,768** |

With the audited predictor set, a complete-case baseline covers **382,168 labeled rows (92.75% of observed labels)** and excludes **29,861 labeled rows (7.25%)**. Recompute that coverage for the agreed production predictor list and by partition after Emre assigns the splits. Keep target-missing rows on the grid with an eligibility mask. A genuine observed label is required for supervised fitting and scoring. The **2,124** target-missing rows with complete predictors can support later inference if desired, with their label field left missing.

## PM2.5 outliers and PM10 consistency

The Phase 1 pooled IQR screen flags **19,142 of 412,029** observed PM2.5 readings (**4.65%**) above **247.5 µg/m³**. The maximum is **999 µg/m³** at Wanshouxigong on 2016-02-08 at 02:00. The cross-field check flags **21,312 of 411,813** paired readings (**5.18%**) where PM2.5 exceeds PM10. Both checks flagged **1,959** rows. Among the IQR-flagged readings, **1,504** would be omitted from the complete-case baseline because at least one predictor is missing.

Keep these observed readings and record both flags for audit review. Review the maximum and selected reversals against station documentation, nearby stations, and adjacent hours to distinguish plausible episodes from confirmed measurement or reporting errors. A correction requires source evidence and an audit log. An imputed PM10 value does not support a consistency decision about an observed PM2.5 label. Restrict the Phase 1 pooled fence to descriptive reporting. Exclude both target-derived flags from the feature matrix.

## Strategy comparison

| Strategy | Recommended treatment | Reason and constraints |
| --- | --- | --- |
| Complete-case deletion | Benchmark using labeled rows with every agreed input observed. Keep the original keyed grid and preserve a separate eligibility mask. | Simple benchmark with a measurable coverage cost. Long outages can remove whole episodes and alter station or seasonal representation. Compare methods on the same eligible evaluation rows and report each method's coverage on all observed labels. |
| Limited station-specific forward fill | Optional experiment for `TEMP`, `PRES`, and `DEWP`. Try a one-hour limit first, with a two-hour variant only if agreed before validation. Use the last genuinely observed value at the same station and mark originally missing cells. Use the median fallback when the carry expires or history is unavailable. | A one-hour window can reach **706 of 1,194** missing cells (**59.13%**) across those three variables on the full raw grid. Across all numeric predictors, one- and two-hour windows could reach **19,369 (30.52%)** and **25,574 (40.30%)** of **63,466** missing cells, respectively, assuming uninterrupted access to prior observations. Long pollution gaps, changing wind, and intermittent rain make carry-forward a poor default. These are counts of eligible positions under the proposed rule. |
| Training-fitted numeric median | Primary same-hour strategy. For each numeric predictor, learn a median from its observed values at each station in the training window, including usable predictor values on unlabeled training rows. Fall back to the pooled training median if that station has no observed training value. If the pooled training column is also empty, flag it for a jointly approved feature-list decision. | Reproducible with a clear fallback and preserves labeled rows through outages. Medians flatten variability, so retain a pre-fill missingness indicator for each numeric predictor. If RAIN has a fitted median of zero, provenance distinguishes an imputation from observed dry weather. |
| Categorical wind direction (`wd`) | Map a missing reading to a reserved `__MISSING__` category and preserve observed compass labels. Make the reserved category part of the feature contract. Have Feature Engineering handle previously unseen nonmissing directions separately. | Wind direction has **1,822 missing readings** across **1,439** runs. A mode fill would assign a compass direction without evidence and suppress the missingness signal. |
| KNN imputation | Postpone as an optional experiment on a feasible training-only donor pool. Use numeric predictor inputs available at inference, training-fitted scaling, validation-selected settings, and a documented fallback for sparse overlap. Exclude PM2.5 from donor inputs and keep categorical direction on its own path. | Distance can be driven by measurement units and shared missingness. Donors may be poor substitutes during long outages and neighbor searches add cost at this dataset size. In rolling evaluation, the donor pool must be available by the evaluation cutoff. [scikit-learn KNNImputer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.impute.KNNImputer.html) |

## Leakage controls for same-hour and lag experiments

- **Same-hour availability.** The task estimates PM2.5 at hour `t` using inputs available at the agreed prediction time for `t`. Confirm that same-hour PM10 and other pollution readings are actually available then. If a field arrives later, exclude its same-hour value or use an agreed lagged version. Restrict the feature set to fields available at inference, including the missingness indicators. Keep `No` for provenance.
- **Fitted preprocessing.** Compute medians, any optional KNN donor pool and scaler, and learned encoding parameters from training inputs only. Repeat fitting inside each chronological validation fold if cross-validation is used. Freeze the selected pipeline before final test evaluation. Use the full-period findings in this report for audit and planning. Use training-period evidence for any thresholds or statistics that alter model inputs. [scikit-learn guidance on data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
- **Causal forward filling.** Only use an observed value from an earlier hour at the same station and count the elapsed hours from that observation. Fill only the first `k` eligible positions of a run, even if it ultimately lasts longer. Deciding whether to fill an early position from the eventual length would use future information. Backfilling, interpolation using a later endpoint, and centered rolling windows also use future information.
- **Lag features.** Create lags by actual time offsets on the complete per-station grid before selecting eligible labels. A one-hour lag at `t` references `t−1 hour`, even if that hour lacks a label. Build rolling summaries from strictly earlier hours. Permit a lagged PM2.5 feature only when a real historical reading would have been available at prediction time. Track missing lag values and keep the target eligibility mask independent of lag construction.
- **Evaluation boundaries.** If the deployment scenario provides continuous history, late training hours can supply past context to validation and earlier validation hours can supply context to test. Those hours provide inputs only. If history is unavailable, leave boundary inputs missing and report the resulting warm-up coverage. Treat a boundary-crossing run by elapsed time from the last available observation under the agreed policy. Any PM2.5 history used as an input must also meet the agreed label-publication timing.

## Ownership and coordination with Emre

| Owner | Phase 2B responsibility after approval |
| --- | --- |
| Data Cleaning | Define the canonical `(station, timestamp)` key, retain source row references, validate units and domains, and maintain the hourly observation layer with source missingness, target eligibility, and QA flags. Own the predictor imputation policy, training-only fit and partition transforms, fallback rules, and imputation provenance. Supply coverage and integrity checks to the team. |
| Feature Engineering | Select deployable predictors and build calendar features, categorical encoding, scaling where needed, and station-specific lags or past-only rolling features. Consume the cleaning masks and fitted transformations, exclude the target and target-derived audit flags, and verify feature availability and lag alignment. Fit encoders and scalers within the training scope. |
| Emre, data splitting | Define and publish the chronological partition manifest keyed by timestamp, assign all stations at the same hour together, and record cutoff metadata and eligible row counts. Own the split implementation and coordinate how each consumer applies the manifest. |

Agree on these items before implementation.

1. **Partition definition.** Use the ordered unique hours of the complete grid and one shared pair of cutoffs for every station. Propose the earliest 70% for training, the next 15% for validation, and the latest 15% for test. With cumulative floors at `0.70 × N` and `0.85 × N`, the proposed sizes are **24,544 / 5,260 / 5,260 unique hours** before any eligibility filters. Emre should confirm the rounding rule, timestamp convention, exact cutoffs, and inclusive/exclusive boundary convention. Attach the manifest before applying target or complete-case masks.
2. **Prediction-time contract.** Agree whether same-hour pollutants are available, what history crosses each boundary, whether recent observed PM2.5 is available for lag experiments, and how lag warm-up hours will be counted. Keep a corresponding predictor list for each experiment.
3. **Fit, evaluation, and handoff.** Confirm that training-window observations can fit numeric medians even when that row has no target. Agree on chronological folds if needed, index and file formats for the manifest, matched baseline evaluation rows, station and missingness coverage summaries, and the point at which preprocessing and model choices are frozen. Keep the test partition reserved for final evaluation.

## Proposed validation checklist for Phase 2B

- [ ] Source hashes match the audit inputs. The canonical table contains 12 station series of 35,064 hours, with one row per `(station, timestamp)`, valid time components, and uninterrupted hourly ordering.
- [ ] The raw observed PM2.5 values are preserved, subject only to separately documented and approved source corrections. The 8,739 raw missing labels reconcile to the eligibility mask, and every scored row has a real observed label.
- [ ] Emre's manifest covers every unique hour exactly once. The partitions are ordered and disjoint, all stations at an hour share the same partition, and eligibility filtering happens after assignment. Publish counts by split and station before and after the filters.
- [ ] Predictor imputation changes only originally missing cells. Indicators and provenance match the raw missingness counts. Document station medians, pooled fallbacks, and training date ranges by feature and fold. Confirm that every approved model input is populated or handled explicitly.
- [ ] Wind direction preserves observed compass labels and distinguishes the missing category from unseen nonmissing labels. Recheck physical domains and preserve QA flags as metadata. Review flagged extremes without automatic clipping or removal.
- [ ] If forward filling or lags are enabled, checks cover station boundaries, the carry limit, long runs, start-of-series missingness, and split boundaries. Every historical donor is from the same station, strictly earlier and available at prediction time.
- [ ] Validate the comparator on a shared evaluation subset and report coverage on all eligible observed labels. Summarize performance and data coverage by split, station, and missingness status to make the reach of each strategy visible.

To reproduce the Phase 2A analysis, run `python -B scripts/analyze_missing_patterns.py` from the project root. The script reads the original files and the Phase 1 JSON and writes `reports/missing_run_analysis.csv`.
