# Reproduce Hatim's preprocessing work

This workflow audits the 12 original UCI station files, builds the full observation and quality tables, and runs descriptive EDA. The original source fields and missing labels are retained. PM2.5 concentration is measured in µg/m³. The EDA covers all recorded hours and its statistics are descriptive.

## Environment and inputs

From the repository root, activate a Python 3.12 virtual environment and install the team's pinned packages with `python -m pip install -r requirements.txt`. Set the package search path in the same shell before using the commands below.

```powershell
# Windows PowerShell
$env:PYTHONPATH = "src"
```

```sh
# Linux or macOS
export PYTHONPATH=src
```

Extract the 12 original `PRSA_Data_<station>_20130301-20170228.csv` files directly into `data/raw/`. Preserve the filenames and bytes. The original archive directory name in the published audit and JSON identifies this dataset. [Team data conventions](../data.md) · [UCI dataset](https://doi.org/10.24432/C5RK5G)

## Run the workflow

The commands regenerate files at fixed paths. Use a disposable working copy for a full rebuild when comparing with the published artifacts.

```sh
python -B -m air_quality.data.audit_data
python -B -m air_quality.data.analyze_missing_patterns
python -B -m air_quality.data.prepare_observation_layer
python -B -m air_quality.data.run_eda
python -B -m unittest discover -s tests -v
```

| Step | Outputs |
| --- | --- |
| Audit | `01_data_audit.md`, `data_profile.json`, `missing_values.csv`, `station_summary.csv` in this directory |
| Missing patterns | `missing_run_analysis.csv` in this directory |
| Observation layer | `data/interim/observations.csv`, `data/interim/quality_flags.csv`, and [observation-layer validation](03_observation_layer_validation.md) |
| Descriptive EDA | [EDA report](04_eda_report.md), [summary](eda_summary.csv), and nine [figures](../../results/figures/preprocessing/) |

With the published fixtures present, only the observation-layer command is required before running the full test suite. The synthetic imputation suite can run independently with `python -B -m unittest discover -s tests -p test_impute_predictors.py -v`.

## Published evidence

The observation tests pin the SHA-256 of the four audit outputs, [cleaning plan](02_cleaning_decision_plan.md), and missing-run CSV, alongside the hashes of all 12 original station files. Preserve the six published report files byte-for-byte. The original directory name in report 01 and older invocation in report 02 are part of the historical fixtures. Use the module commands above for this repository. Report 03 and report 04 and their generators use repository-relative links to the ignored interim data. Report 04 and its generator point to the published figures under `results/figures/preprocessing/`. The environment line in the published EDA report identifies the run that produced the original figures.

An independent Windows rebuild using Python 3.12.16 and the team requirements reproduced the two interim CSVs, the EDA summary, and all nine figures byte-for-byte. The six report fixture hashes matched. All 21 preprocessing tests and eight gradient-boosting tests passed. The synthetic timestamp setup emitted a NumPy timedelta deprecation warning under the team pins.

## Candidate imputation and Emre's split

Import `StationMedianImputer`, `target_eligibility`, and `model_inputs` from `air_quality.features.impute_predictors`. The tested API is `fit(observations, manifest=manifest)` followed by `transform(observations)`. The candidate computes station medians using only observed training predictors and falls back to the pooled training median. Original missingness flags and missing labels are preserved. Use `target_observed` for label eligibility and keep the QA sidecar out of model inputs. [Component contract and synthetic validation](05_imputation_component_validation.md)

The observation key in these artifacts is `(station, datetime)`. The candidate accepts a DataFrame with one `datetime, split` assignment per distinct recorded hour, shared by every station. The team uses `(station, timestamp)` and records data provenance, split dates, and features in `data/processed/manifest.json`. Emre owns the final chronological split and the mapping between these representations. The station-median method is a candidate for comparison. Real-data imputation and the final adapter await agreement on that contract.
