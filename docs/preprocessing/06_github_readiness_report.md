# GitHub readiness report

**BLM4143 Artificial Intelligence · Air Quality Level Prediction Using PM2.5 Estimation**
**Owner:** Hatim Eltaras
**Review date:** 8 December 2026

## Pre-integration record

This entry records the standalone review on 8 December 2026. The workspace had no Git repository. The review added setup instructions, dependency pins, ignore rules, fixture attributes, and this readiness report. The 12 station CSVs matched the original UCI archive. No scientific input or output changed in that review.

The current repository layout, Python 3.12 setup, reproduction commands, and split handoff are in the [preprocessing guide](README.md).

## Dependency check

The standalone review used CPython 3.11. The project directly imports NumPy `2.4.6`, pandas `3.1.1`, and Matplotlib `3.11.2` at the pinned EDA versions. No test framework package is required because the runner is `unittest`. The audit, missing-run, and observation-layer scripts use only the standard library. The EDA requires Matplotlib 3.10 or newer for the `orientation` argument to `Axes.boxplot`. Official releases provide Windows x64 wheels for CPython 3.11 for all three pins. [NumPy](https://pypi.org/project/numpy/2.4.6/) · [pandas](https://pypi.org/project/pandas/3.1.1/) · [Matplotlib](https://pypi.org/project/matplotlib/3.11.2/) · [Matplotlib boxplot API](https://matplotlib.org/3.10.0/api/_as_gen/matplotlib.axes.Axes.boxplot.html)

On the review machine, bare `python` initially selected MSYS2 Python 3.12.12, which had neither pip nor the project’s scientific packages. A fresh Windows x64 virtual environment using native CPython 3.11.1 installed all three pins from PyPI. The version imports matched `requirements.txt`, and `python -m pip check` reported `No broken requirements found`. The integrated workflow uses the team environment in the preprocessing guide.

## Test results

`python -B -m unittest discover -s tests -v` passed **21 of 21 tests** in the fresh Windows environment with CPython 3.11.1 and all three pinned dependencies in 43.005 seconds. The existing CPython 3.11.1 environment with NumPy 2.4.4 and pandas 3.0.3 also passed all 21 tests in 57.728 seconds. The suite includes 14 synthetic imputation tests and seven observation-layer regression tests, including the original data and prior-report checksum checks.

The README’s imputation example ran successfully with synthetic observation and manifest CSVs. All local links in the new README and readiness report resolved.

## Reproducibility check

The following results were recorded in disposable copies of the standalone project. The table uses the corresponding integrated module names. Set `PYTHONPATH=src` for the integrated commands.

| Workflow | Verification result |
| --- | --- |
| `python -B -m air_quality.data.audit_data` | Passed in a disposable project copy. Processed 12 files and 420,768 rows. All four rebuilt audit artifacts matched the published SHA-256 hashes. |
| `python -B -m air_quality.data.analyze_missing_patterns` | Passed in the same copy. Rebuilt 1,675 histogram rows for 216 station-column groups. The CSV matched the published SHA-256 hash. |
| `python -B -m air_quality.data.prepare_observation_layer` | Passed in the same copy. Rebuilt 420,768 observations. Both interim CSVs and the validation Markdown matched the published SHA-256 hashes. |
| `python -B -m air_quality.data.run_eda` | Passed in a separate disposable copy with the pinned requirements and the validated audit and interim inputs. Analyzed 420,768 station-hours. The Markdown, 8,516-row summary CSV, and all nine PNGs matched the published files byte for byte. |

The six pinned report files mix CRLF and LF. The original review verified their byte preservation under three Git line-ending configurations. The integrated audit writer emits the published CRLF endings explicitly for the audit Markdown and JSON.

## Files excluded from Git

| Local material | Review finding |
| --- | --- |
| Original PRSA files and UCI ZIP archives | The 12 station CSVs total 32,508,303 bytes. The 8,192,212-byte UCI download currently sits in the parent folder. |
| Root `data.csv`, `test.csv`, and `2A2478DC-8517-4490-9FA7-36F9A7A542BE.JPG` | All three match ancillary files from the published UCI ZIP byte for byte. They are outside the station input set. |
| `data/interim/observations.csv` and `data/interim/quality_flags.csv` | 47,237,609 and 15,726,171 bytes respectively. These are the only workspace files at or above 10,000,000 bytes. Generate them locally using the published instructions. |
| Local Python and editor artifacts, scratch outputs, and credentials | Ignore rules cover representative virtual environments, caches, common IDE files, temporary files, `.env` files, and key files. A future `.env.example` can contain placeholders only. |

The ignore rules passed 61 checks in a disposable Git context. All 31 local-data and environment cases were ignored. All 30 intended or ordinary paths remained trackable, including the report CSVs, figures, and a candidate split manifest. A heuristic review found no common plaintext credential patterns or credential files in the workspace. The standalone workspace had no Git index or history.

## Team handoff

The station-median component was tested on synthetic data. Emre owns split assignment and feature engineering. The approved split contract and candidate-method comparison remain open. See the [component validation](05_imputation_component_validation.md) and the [current handoff](README.md#candidate-imputation-and-emres-split).
