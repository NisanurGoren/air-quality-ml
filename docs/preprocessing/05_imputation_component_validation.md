# Phase 2B-2A. Imputation component validation

**BLM4143 Artificial Intelligence** · Air Quality Level Prediction Using PM2.5 Estimation

The station-median candidate implements the training-fitted numeric median and missing wind direction decisions. All fitting and transformation checks in this phase used synthetic DataFrames. The existing observation-layer tests read the real data to verify its integrity. Real-data application requires Emre's approved chronological manifest. [Cleaning decision plan](02_cleaning_decision_plan.md), [observation-layer validation](03_observation_layer_validation.md)

## Component contract

| API | Behavior |
| --- | --- |
| `StationMedianImputer.fit(observations, manifest=manifest)` | Requires the observation frame and a manifest covering its distinct timestamps. Computes medians for the ten numeric predictors from observed values in the `train` partition. Training rows with missing PM2.5 can still contribute observed predictor values. |
| `transform(observations)` | Uses frozen station medians, with a pooled training median when the station lacks an observed training value for a predictor or is absent from training. Changes only missing predictor and wind fields. The input frame, observed values, original masks, PM2.5, `target_observed`, keys, source `No`, row order, and index are preserved. |
| `target_eligibility(observations)` | Validates the original `target_observed` indicator against PM2.5 availability and returns the Boolean eligibility mask for supervised fitting and scoring. |
| `model_inputs(observations, columns=...)` | Projects an explicit caller-supplied list from the allowed set of numeric predictors, original numeric predictor masks, and `wd`. Rejects PM2.5, `target_observed`, source references, keys, and audit metadata, including unrecognized QA fields. Emre owns the choice of inputs and their feature transformations. |

The pooled fallback is the median of individual observed training readings, with one contribution per reading. If a predictor has zero observed values in all training rows, fitting raises an error naming the predictor so the team can resolve its treatment. The fitted `station_medians_` and `pooled_medians_` attributes expose the values for review.

The component recognizes Pandas nulls, `NA`, and blank or whitespace-only tokens as missing in original source columns. It verifies each `<column>_missing` indicator before filling the corresponding predictor and copies the indicator unchanged. Missing `wd` becomes `__MISSING__`. Observed compass labels retain their original values. Supply numerical predictor columns as parsed numbers for numeric output. Mixed source text is preserved exactly, so a filled column in a text-loaded frame can contain both original strings and numeric replacements.

Use `transform` on original observations with their source missingness indicators. Treat its result as an observation frame with labels and provenance. Build any model input view through the explicit projection and keep the QA sidecar separate.

## Handoff to Emre

The proposed manifest interface uses a Pandas DataFrame with `datetime` and `split` columns. Assign each distinct recorded hour exactly once to `train`, `validation`, or `test`. Use the recorded, timezone-naive hourly timestamps from the observation layer. Each timestamp assignment applies to every station at that hour. The component validates exact grid coverage and chronological partition order based on timestamps. The manifest's physical row order is immaterial.

After the manifest is approved, pass it with the unfiltered observation frame so observed predictors from all training hours are eligible donors. Apply the fitted component to original rows in each approved partition, and use `target_eligibility` to select genuine labels for supervised fitting and scoring. Emre owns the split assignments and feature engineering. The component consumes existing assignments directly.

## Validation results

| Check | Verified result |
| --- | --- |
| Training-only fit | Changing synthetic validation and test PM10 readings left all fitted medians and both partition transforms identical on the same inputs. The pooled PM10 median was 90, versus station medians of 20 and 100. The observation of 30 on an unlabeled training row contributed to the station median of 20. |
| Fallback behavior | A station without a PM10 donor and an unseen station both received 90 for missing PM10. The station without a PM10 donor still used its own wind-speed median of 7. A predictor with only held-out observations caused fitting to fail. |
| Source fidelity | Tests verified every numeric mask, preserved observed measurements, exercised exact source text and a large observed integer, and confirmed the input frame was untouched. They also checked deterministic output, original source IDs, keys, and row order with shuffled input and a repeated Pandas index. |
| Wind and target eligibility | Missing wind direction mapped to `__MISSING__`, and observed directions were preserved. Missing and observed PM2.5 values and eligibility indicators matched the original inputs. |
| Leakage controls and invalid inputs | The projection rejected PM2.5, eligibility, keys, and both documented target-derived flags, as well as other audit columns. Invalid manifests, duplicate observation keys, inconsistent masks, and attempts to transform before fitting raised explicit errors. |
| Protected files | The 12 source CSVs, two interim CSVs, and all 18 prior report files and figures matched their pre-phase SHA-256 hashes. |

**All 21 tests passed** using Python 3.11.1, Pandas 3.0.3, and NumPy 2.4.4. The suite includes 14 synthetic imputation tests and seven existing observation-layer regression tests. Run `python -B -m unittest discover -s tests -v` from the project root with PYTHONPATH set to src in an environment with Pandas and NumPy.

[Imputation component](../../src/air_quality/features/impute_predictors.py) · [Synthetic unit tests](../../tests/test_impute_predictors.py)
