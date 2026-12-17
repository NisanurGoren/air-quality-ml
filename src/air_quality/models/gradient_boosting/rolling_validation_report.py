"""24-hour validation report using archived GB predictions and an explicit coverage scope."""

import argparse
import hashlib
import inspect
import json
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from air_quality.models.xgboost import evaluation, rolling_evaluation
from .classification_report import POLICIES, classify_frame
from .validation_report import load_results


def _aligned_external(frame, reference):
    required = ['station', 'timestamp', 'y_true', 'y_pred']
    if not frame.columns.is_unique or not set(required).issubset(frame.columns):
        raise ValueError('Coverage CSV requires unique station/timestamp/y_true/y_pred columns.')
    external = frame[required].copy()
    # Validate keys while allowing missing predictions in coverage inputs.
    evaluation._station_hours(external, 'timestamp')
    if 'split' in frame and not frame['split'].eq('validation').all():
        raise ValueError('Coverage CSV must contain validation rows only.')
    external['timestamp'] = pd.to_datetime(external['timestamp'], errors='raise')
    external = external.sort_values(['station', 'timestamp']).reset_index(drop=True)
    if len(external) != len(reference):
        raise ValueError('Coverage CSV must contain exactly the same validation keys.')
    pd.testing.assert_frame_equal(external[['station', 'timestamp']], reference[['station', 'timestamp']])
    actual = pd.to_numeric(external.y_true, errors='raise').to_numpy(dtype=float)
    predicted = pd.to_numeric(external.y_pred, errors='raise').to_numpy(dtype=float)
    if not np.isfinite(actual).all() or not np.allclose(actual, reference.y_true, rtol=0, atol=1e-12):
        raise ValueError('Coverage CSV targets do not match GB validation targets.')
    if np.isinf(predicted).any() or (predicted < 0).any():
        raise ValueError('Coverage predictions must be nonnegative finite values or NaN.')
    return np.isfinite(predicted)


def evaluate_validation_windows(predictions, *, class_policy, min_paired_hours=18, coverage_frames=()):
    """Use the same finite hours for actual values and ALL included model predictions."""
    if class_policy not in POLICIES:
        raise ValueError('Choose an explicit class policy.')
    if isinstance(min_paired_hours, bool) or not isinstance(min_paired_hours, Integral) or not 1 <= min_paired_hours <= 24:
        raise ValueError('min_paired_hours must be an integer from 1 to 24.')
    if set(predictions) != {'S1', 'S2'}:
        raise ValueError('Both S1 and S2 validation predictions are required.')
    frames = {}
    for scenario, source in predictions.items():
        classify_frame(source, class_policy)  # Existing strict key/value/hour checks.
        frame = source.copy()
        frame['timestamp'] = pd.to_datetime(frame['timestamp'], errors='raise')
        frame[['y_true', 'y_pred']] = frame[['y_true', 'y_pred']].astype(float)
        frames[scenario] = frame.sort_values(['station', 'timestamp']).reset_index(drop=True)
    reference = frames['S1']
    pd.testing.assert_frame_equal(reference[['station', 'timestamp', 'y_true']],
                                  frames['S2'][['station', 'timestamp', 'y_true']])
    common = np.isfinite(reference.y_true.to_numpy())
    for frame in frames.values():
        common &= np.isfinite(frame.y_pred.to_numpy())
    for external in coverage_frames:
        common &= _aligned_external(external, reference)
    windows, metrics = {}, {}
    for scenario, frame in frames.items():
        actual = np.where(common, frame.y_true.to_numpy(), np.nan)
        predicted = np.where(common, frame.y_pred.to_numpy(), np.nan)
        window = rolling_evaluation.compute_rolling_averages(
            frame[['station', 'timestamp']], actual, predicted,
            time_column='timestamp', split='validation', min_periods=int(min_paired_hours),
            prediction_policy='clip_zero',
        )
        valid = window.loc[window.is_valid]
        quality = None
        regression = None
        if len(valid):
            regression = evaluation.evaluate_regression(valid.y_true_24h.to_numpy(), valid.y_pred_24h.to_numpy())
            quality = evaluation.evaluate_air_quality(valid.y_true_24h.to_numpy(), valid.y_pred_24h.to_numpy(),
                                                       class_policy=class_policy)
            quality['confusion_matrix'] = quality['confusion_matrix'].tolist()
        metrics[scenario] = {
            'total_anchor_hours': len(window), 'valid_windows': len(valid),
            'excluded_windows': len(window) - len(valid),
            'coverage_ratio': float(len(valid) / len(window)),
            'regression': regression, 'air_quality': quality,
        }
        windows[scenario] = window
    pd.testing.assert_frame_equal(windows['S1'][['station', 'datetime', 'n_paired_hours', 'is_valid', 'y_true_24h']],
                                  windows['S2'][['station', 'datetime', 'n_paired_hours', 'is_valid', 'y_true_24h']])
    coverage = reference[['station']].assign(common_hour=common).groupby('station', as_index=False).agg(
        total_hourly_rows=('common_hour', 'size'), common_hourly_rows=('common_hour', 'sum'))
    valid_counts = windows['S1'].groupby('station').is_valid.sum()
    coverage['valid_24h_windows'] = coverage.station.map(valid_counts).astype(int)
    return metrics, windows, coverage


def generate_report(results_dir='results', output_dir=None, *, class_policy, min_paired_hours=18, coverage_csvs=()):
    """No model, Parquet, training or test reads. Explicit settings are not team approval."""
    destination = Path(output_dir or f'results/figures/gradient_boosting_rolling_validation_{class_policy}_v1')
    if destination.exists():
        raise FileExistsError('Output exists; choose a new --output-dir.')
    comparison, predictions, hashes = load_results(results_dir)
    external = []
    for name in coverage_csvs:
        path = Path(name)
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        external.append(pd.read_csv(path, keep_default_na=True))
    metrics, windows, coverage = evaluate_validation_windows(
        predictions, class_policy=class_policy, min_paired_hours=min_paired_hours, coverage_frames=external)
    scope = 'gb_s1_s2_only' if not external else 'gb_plus_supplied_prediction_csvs'
    rows = []
    for scenario, item in metrics.items():
        regression, quality = item['regression'], item['air_quality']
        row = {'scenario': scenario, 'split': 'validation', 'scale': 'rolling_24h',
               'class_policy': class_policy, 'min_paired_hours': int(min_paired_hours),
               'coverage_scope': scope, 'valid_windows': item['valid_windows'],
               'total_anchor_hours': item['total_anchor_hours'], 'coverage_ratio': item['coverage_ratio']}
        row.update(regression or {key: None for key in ('rmse', 'mae', 'mse', 'r2')})
        row.update({key: quality[key] if quality else None for key in
                    ('accuracy', 'macro_f1', 'weighted_f1', 'within_one_level_accuracy')})
        rows.append(row)
    sources = {}
    for module in (evaluation, rolling_evaluation):
        path = Path(inspect.getfile(module))
        sources[module.__name__] = hashlib.sha256(path.read_bytes()).hexdigest()
    payload = {
        'split': 'validation', 'window': '(t-24h,t]', 'group_key': 'station', 'same_split': True,
        'min_paired_hours': int(min_paired_hours), 'class_policy': class_policy, 'prediction_policy': 'clip_zero',
        'coverage_scope': scope, 'additional_prediction_csv_count': len(external),
        'team_common_coverage_verified': False, 'protocol_status': 'explicit_analysis_settings_not_team_approval',
        'source_sha256': hashes, 'evaluation_code_sha256': sources,
        'experiments': comparison.loc[comparison.model.eq('tuned'),
            ['scenario', 'run_id', 'data_version', 'preprocessing_version']].to_dict('records'),
        'metrics': metrics,
        'notes': ['Only validation history is used; first windows may lack sufficient hours.',
                  'All included models use the identical hourly finite mask before either average is computed.',
                  'Anchor hours are the original validation station/hour keys; absent hours are not invented.',
                  'Zero valid windows produces null metrics, not zero accuracy.',
                  'Supplied CSVs do not establish that every team model has been included.',
                  'Concentration classes are not official AQI. The 80-percent test target is not evaluated here.',
                  'Archived PR11 preprocessing and CV protocol are preserved. No refit or test reads.'],
    }
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, scenario in zip(axes, ('S1', 'S2')):
        quality = metrics[scenario]['air_quality']
        if quality is None:
            axis.text(.5, .5, 'No valid 24h windows', ha='center', va='center', transform=axis.transAxes)
            axis.set_axis_off()
            continue
        matrix = np.asarray(quality['confusion_matrix'])
        axis.imshow(matrix, cmap='Blues')
        for i in range(6):
            for j in range(6):
                axis.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=8,
                          color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
        axis.set(xticks=range(6), yticks=range(6), xlabel='Predicted level', ylabel='Observed level',
                 title=f'{scenario} - validation 24h')
    figure.suptitle(f'{class_policy}; minimum {min_paired_hours} common hours')
    figure.tight_layout()
    destination.mkdir(parents=True, exist_ok=False)
    try:
        figure.savefig(destination / '01_rolling_confusion_matrices.png', dpi=250, bbox_inches='tight')
    finally:
        plt.close(figure)
    pd.DataFrame(rows).to_csv(destination / 'rolling_comparison.csv', index=False)
    coverage.to_csv(destination / 'coverage_by_station.csv', index=False)
    (destination / 'rolling_metrics.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--output-dir')
    parser.add_argument('--class-policy', choices=POLICIES, required=True)
    parser.add_argument('--min-paired-hours', type=int, default=18)
    parser.add_argument('--coverage-csv', action='append', default=[])
    args = parser.parse_args()
    print(generate_report(args.results_dir, args.output_dir, class_policy=args.class_policy,
                          min_paired_hours=args.min_paired_hours, coverage_csvs=args.coverage_csv))
    print('Validation only. No training or test access. Coverage scope is recorded explicitly.')


if __name__ == '__main__':
    main()
