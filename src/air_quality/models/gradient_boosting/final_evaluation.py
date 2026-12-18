"""Fixed GB final-test inference and four-model comparison, without training/refit."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .inference import GradientBoostingPredictor
from .data_integration import DATA_VERSION
from air_quality.models.xgboost.evaluation import evaluate_regression, evaluate_air_quality, pm25_to_levels, _station_hours
from air_quality.models.xgboost.rolling_evaluation import compute_rolling_averages

DEFAULT_CONFIG = 'configs/gradient_boosting_final_test.json'
DEFAULT_DATA = 'artifacts/s1_s2_modeling/02_preprocessed_data'
DEFAULT_OUTPUT = 'results/gradient_boosting_final_test_v1'
TEST_NAMES = {'S1_X_test_raw_pretransform.parquet', 'S2_X_test_raw_pretransform.parquet',
              'S2_full_context_test_pretransform.parquet', 'keys_test.parquet', 'y_test.parquet'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_config(path):
    config = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if (config.get('schema_version') != 1 or config.get('approved') is not True
            or config.get('train_validation_refit_decision') != 'keep_outer_train'
            or config.get('prediction_policy') != 'clip_zero'
            or config.get('class_policy') != 'shared_upper_inclusive'
            or config.get('data_version') != DATA_VERSION
            or config.get('rolling') != dict(window='(t-24h,t]', group_key='station', same_split=True, min_paired_hours=18)
            or config.get('success_criterion') != dict(comparison_model='linear_regression',
                min_relative_rmse_reduction=.10, min_level_accuracy=.80, accuracy_scale='hourly')
            or set(config.get('scenarios', {})) != {'S1', 'S2'}
            or set(config.get('test_parquet_sha256', {})) != TEST_NAMES):
        raise ValueError('Configuration differs from the fixed approved final protocol.')
    return config


def load_predictors(config, artifacts_dir):
    result = {}
    for scenario, record in config['scenarios'].items():
        folder = Path(artifacts_dir) / record['run_id']
        if digest(folder / 'metadata.json') != record['metadata_sha256']:
            raise ValueError(f'{scenario}: metadata SHA-256 mismatch.')
        predictor = GradientBoostingPredictor(scenario, artifacts_dir, record['model_sha256'])
        if (predictor.metadata['run_id'] != record['run_id']
                or predictor.metadata['preprocessing_version'] != config['preprocessing_version']
                or predictor.metadata['metrics']['rmse'] != record['validation_rmse']):
            raise ValueError(f'{scenario}: fixed selection/validation identity mismatch.')
        result[scenario] = predictor
    return result


def load_test_tables(config, predictors, data_dir):
    """Read only approved test bytes after both recorded model identities pass."""
    root = Path(data_dir)
    # Training contract/manifests are already recorded in each trained model.
    for name in ('tuning_contract_manifest.json', 'split_manifest.csv'):
        actual = digest(root / name)
        if any(p.metadata['input_sha256'].get(name) != actual for p in predictors.values()):
            raise ValueError(f'Existing model/data contract mismatch: {name}')
    contract = json.loads((root / 'tuning_contract_manifest.json').read_text(encoding='utf-8-sig'))
    manifest = pd.read_csv(root / 'split_manifest.csv')
    manifest['datetime'] = pd.to_datetime(manifest.datetime, errors='raise')
    hours = pd.DatetimeIndex(manifest.datetime)
    ranks = manifest['split'].map({'train': 0, 'validation': 1, 'test': 2})
    if (contract['data_version'] != DATA_VERSION or contract['negative_prediction_policy'] != 'np.clip(y_pred, 0.0, None)'
            or hours.hasnans or hours.tz is not None or not hours.is_unique
            or not hours.equals(hours.floor('h')) or not hours.is_monotonic_increasing
            or ranks.isna().any() or set(ranks) != {0, 1, 2} or not ranks.is_monotonic_increasing):
        raise ValueError('Invalid chronological test manifest/contract.')
    contents = {}
    for name, expected in config['test_parquet_sha256'].items():
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Test SHA-256 mismatch: {name}')
        contents[name] = data
    # No Parquet is decoded until all five test-file hashes are verified.
    tables = {name: pd.read_parquet(BytesIO(value)) for name, value in contents.items()}
    keys = tables['keys_test.parquet'].copy()
    context = tables['S2_full_context_test_pretransform.parquet']
    target = tables['y_test.parquet']
    if target.columns.tolist() != ['PM2.5'] or not len(keys) == len(context) == len(target) == contract['row_counts']['test']:
        raise ValueError('Test row count/target schema mismatch.')
    if not np.isfinite(target['PM2.5']).all() or (target['PM2.5'] < 0).any():
        raise ValueError('Invalid test target.')
    pd.testing.assert_frame_equal(keys[['station', 'datetime']], context[['station', 'datetime']])
    if not np.array_equal(target['PM2.5'], context['PM2.5']) or not context.target_observed.eq(1).all():
        raise ValueError('Test context/target alignment mismatch.')
    keys['datetime'] = pd.to_datetime(keys.datetime, errors='raise')
    _station_hours(keys, 'datetime')
    if (not keys['split'].eq('test').all() or not np.array_equal(keys.row_idx, np.arange(len(keys)))
            or not keys.time_group.eq(keys.datetime.dt.strftime('%Y-%m-%d %H:%M:%S')).all()
            or not keys.datetime.map(manifest.set_index('datetime')['split']).eq('test').all()
            or manifest.loc[manifest['split'].ne('test'), 'datetime'].max() >= keys.datetime.min()):
        raise ValueError('Test keys or split assignment mismatch.')
    X = {}
    for scenario, predictor in predictors.items():
        frame = tables[f'{scenario}_X_test_raw_pretransform.parquet']
        names = contract[f'{scenario.lower()}_pretransform_feature_order']
        hashed = hashlib.sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest()
        if (frame.columns.tolist() != names or list(predictor.required_features) != names
                or hashed != contract[f'{scenario.lower()}_feature_order_sha256']):
            raise ValueError('Test feature order mismatch.')
        pd.testing.assert_frame_equal(frame, context[names])
        X[scenario] = frame
    order = keys.sort_values(['datetime', 'station']).index.to_numpy()
    return {s: f.iloc[order].reset_index(drop=True) for s, f in X.items()}, target['PM2.5'].iloc[order].to_numpy(), keys.iloc[order].reset_index(drop=True)


def metrics_for_frame(frame):
    actual, predicted = frame.y_true.to_numpy(), frame.y_pred.to_numpy()
    quality = evaluate_air_quality(actual, predicted, class_policy='shared_upper_inclusive')
    quality['confusion_matrix'] = quality['confusion_matrix'].tolist()
    return {'n_samples': len(frame), 'regression': evaluate_regression(actual, predicted), 'air_quality': quality}


def rolling_metrics(frame, mask=None):
    common = np.ones(len(frame), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    windows = compute_rolling_averages(frame[['station', 'timestamp']],
        np.where(common, frame.y_true, np.nan), np.where(common, frame.y_pred, np.nan),
        time_column='timestamp', split='test', min_periods=18, prediction_policy='clip_zero')
    valid = windows.loc[windows.is_valid]
    metrics = None
    if len(valid):
        metrics = metrics_for_frame(valid.rename(columns={'y_true_24h': 'y_true', 'y_pred_24h': 'y_pred'}))
    return {'valid_windows': len(valid), 'total_anchor_hours': len(frame), 'metrics': metrics}, windows


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def evaluate_test(config_path=DEFAULT_CONFIG, artifacts_dir='artifacts', data_dir=DEFAULT_DATA,
                  output_dir=DEFAULT_OUTPUT, execute=False):
    config = read_config(config_path)
    output = Path(output_dir)
    if execute and output.exists():
        raise FileExistsError('Final output exists; existing final results will not be overwritten.')
    predictors = load_predictors(config, artifacts_dir)
    if not execute:
        return {'status': 'model_checks_passed', 'test_opened': False, 'models': list(predictors)}
    X, target, keys = load_test_tables(config, predictors, data_dir)
    frames, result = {}, {}
    for scenario, predictor in predictors.items():
        predictions = predictor.predict_batch(X[scenario]).to_numpy()
        frame = keys[['station', 'datetime']].rename(columns={'datetime': 'timestamp'}).copy()
        frame['y_true'], frame['y_pred'] = target, predictions
        frame['true_level'] = pm25_to_levels(target, class_policy='shared_upper_inclusive')
        frame['predicted_level'] = pm25_to_levels(predictions, class_policy='shared_upper_inclusive')
        frame['split'] = 'test'
        frames[scenario] = frame
        hourly = metrics_for_frame(frame)
        rolling, windows = rolling_metrics(frame)
        result[scenario] = {'run_id': config['scenarios'][scenario]['run_id'], 'hourly': hourly, 'rolling_24h': rolling}
        frames[scenario + '_windows'] = windows
    payload = {'split': 'test', 'model_family': 'Gradient Boosting', 'training_performed': False,
               'refit_performed': False, 'training_scope': 'existing_outer_train',
               'class_policy': 'shared_upper_inclusive', 'prediction_policy': 'clip_zero',
               'config_sha256': digest(config_path), 'protocol': config,
               'coverage_scope': 'gb_predictions_only_not_team_intersection',
               'project_success': {'status': 'pending_LR_and_all_model_common_coverage'},
               'experiments': {s: {'metadata': p.metadata, 'model_sha256': p.model_sha256,
                                    'metadata_sha256': p.metadata_sha256} for s, p in predictors.items()},
               'results': result}
    output.mkdir(parents=True, exist_ok=False)
    try:
        for scenario in predictors:
            grouped_errors = []
            error_frame = frames[scenario].assign(hour=frames[scenario].timestamp.dt.hour,
                                                 month=frames[scenario].timestamp.dt.to_period('M').astype(str))
            for group_name in ('station', 'hour', 'month'):
                for group_key, part in error_frame.groupby(group_name, sort=True):
                    grouped_errors.append({'group': group_name, 'value': str(group_key), 'n_samples': len(part),
                        **evaluate_regression(part.y_true.to_numpy(), part.y_pred.to_numpy())})
            pd.DataFrame(grouped_errors).to_csv(output / f'gradient_boosting_{scenario}_test_error_groups.csv', index=False)
            frames[scenario].to_csv(output / f'gradient_boosting_{scenario}_test_predictions.csv', index=False)
            frames[scenario + '_windows'].to_csv(output / f'gradient_boosting_{scenario}_test_24h.csv', index=False)
        payload['prediction_sha256'] = {s: digest(output / f'gradient_boosting_{s}_test_predictions.csv') for s in predictors}
        write_json(output / 'final_test_metrics.json', payload)
        write_figures(frames, output)
        summary = ['# Gradient Boosting nihai test sonucu', '',
            'Mevcut dış train modelleri kullanıldı; yeniden eğitim/refit yapılmadı.', '',
            '| Senaryo | Saatlik RMSE | Saatlik accuracy | 24h RMSE | 24h accuracy |', '|---|---:|---:|---:|---:|']
        for s, item in result.items():
            h, r = item['hourly'], item['rolling_24h']['metrics']
            values = (f"{r['regression']['rmse']:.6f}", f"{100*r['air_quality']['accuracy']:.2f}%") if r else ('tanımsız', 'tanımsız')
            summary.append(f"| {s} | {h['regression']['rmse']:.6f} | {100*h['air_quality']['accuracy']:.2f}% | {values[0]} | {values[1]} |")
        summary += ['', 'Kapsam yalnız GB tahminleridir. Tüm modellerin ortak maskesi ve LR karşılaştırması henüz doğrulanmadı.',
                    'Proje başarı hedefleri bu tek-model raporuyla sonuçlandırılmaz.',
                    'PR11 ön işleme ve gözlenen-saat CV farkları arşiv metaverisinde korunur.', '']
        (output / 'final_test_report.md').write_text('\n'.join(summary), encoding='utf-8')
    except Exception:
        shutil.rmtree(output)
        raise
    return {'status': 'evaluated', 'output': str(output), 'test_rows_per_scenario': len(target)}



def write_figures(frames, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(11, 9))
    for column, scenario in enumerate(('S1', 'S2')):
        frame = frames[scenario]
        sampled = frame.sample(n=min(len(frame), 5000), random_state=42)
        axis = axes[0, column]
        axis.scatter(sampled.y_true, sampled.y_pred, s=5, alpha=.3)
        upper = max(float(sampled[['y_true', 'y_pred']].max().max()), 1.)
        axis.plot([0, upper], [0, upper], '--', color='black')
        axis.set(title=f'{scenario} fixed model - test', xlabel='Observed PM2.5', ylabel='Predicted PM2.5')
        matrix = np.asarray(metrics_for_frame(frame)['air_quality']['confusion_matrix'])
        axis = axes[1, column]
        axis.imshow(matrix, cmap='Blues')
        for i in range(6):
            for j in range(6):
                axis.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=8,
                          color='white' if matrix[i, j] > matrix.max()/2 else 'black')
        axis.set(xticks=range(6), yticks=range(6), xlabel='Predicted level', ylabel='Observed level')
    figure.tight_layout()
    try:
        figure.savefig(output / 'final_test_figures.png', dpi=250, bbox_inches='tight')
    finally:
        plt.close(figure)


def read_predictions(path, reference=None):
    frame = pd.read_csv(path, float_precision='round_trip')
    if not {'station', 'timestamp', 'y_true', 'y_pred'}.issubset(frame) or not frame.columns.is_unique:
        raise ValueError('Prediction CSV requires station/timestamp/y_true/y_pred.')
    if 'split' in frame and not frame['split'].eq('test').all():
        raise ValueError('Only test predictions may be compared.')
    _station_hours(frame, 'timestamp')
    frame['timestamp'] = pd.to_datetime(frame.timestamp, errors='raise')
    frame[['y_true', 'y_pred']] = frame[['y_true', 'y_pred']].apply(pd.to_numeric, errors='raise')
    frame = frame.sort_values(['station', 'timestamp']).reset_index(drop=True)
    if not len(frame) or not np.isfinite(frame.y_true).all() or (frame.y_true < 0).any() or np.isinf(frame.y_pred).any():
        raise ValueError('Invalid targets or infinite predictions.')
    if reference is not None:
        pd.testing.assert_frame_equal(frame[['station', 'timestamp']], reference[['station', 'timestamp']])
        if not np.allclose(frame.y_true, reference.y_true, atol=1e-10, rtol=0):
            raise ValueError('Targets differ across models.')
    frame['y_pred'] = np.clip(frame.y_pred.to_numpy(dtype=float), 0, None)
    return frame


def compare_team(gb_dir, model_paths, output_dir):
    """Only comparison; archived final results are not rewritten or used for selection."""
    output, gb = Path(output_dir), Path(gb_dir)
    if output.exists():
        raise FileExistsError('Comparison output already exists.')
    if set(model_paths) != {'S1', 'S2'} or any(set(v) != {'Linear Regression', 'Random Forest', 'XGBoost'} for v in model_paths.values()):
        raise ValueError('Supply LR, RF and XGBoost predictions for both scenarios.')
    fixed = json.loads((gb / 'final_test_metrics.json').read_text(encoding='utf-8'))
    if fixed.get('split') != 'test' or fixed.get('model_family') != 'Gradient Boosting':
        raise ValueError('Expected an existing GB final test record.')
    rows, sources, shared_metrics, coverage_details = [], {}, {}, {}
    for scenario in ('S1', 'S2'):
        base_path = gb / f'gradient_boosting_{scenario}_test_predictions.csv'
        if digest(base_path) != fixed.get('prediction_sha256', {}).get(scenario):
            raise ValueError('GB final prediction CSV SHA-256 mismatch.')
        reference = read_predictions(base_path)
        expected = fixed['results'][scenario]['hourly']
        observed = metrics_for_frame(reference)
        if len(reference) != expected['n_samples'] or any(not np.isclose(observed['regression'][k], expected['regression'][k], rtol=1e-12, atol=1e-12) for k in ('rmse', 'mae', 'mse', 'r2')):
            raise ValueError('GB final prediction CSV differs from recorded final metrics.')
        frames = {'Gradient Boosting': reference}
        sources[str(base_path)] = digest(base_path)
        for family, path in model_paths[scenario].items():
            frames[family] = read_predictions(path, reference)
            sources[str(path)] = digest(path)
        common = np.logical_and.reduce([np.isfinite(f.y_pred.to_numpy()) for f in frames.values()])
        if common.sum() < 2:
            raise ValueError('Insufficient common test observations.')
        coverage_details[scenario] = {'total_keys': len(reference), 'common_hours': int(common.sum()),
            'excluded_hours': int((~common).sum()),
            'missing_prediction_hours_by_model': {name: int(f.y_pred.isna().sum()) for name, f in frames.items()}}
        lr_rmse = metrics_for_frame(frames['Linear Regression'].loc[common])['regression']['rmse']
        shared_metrics[scenario] = {}
        baseline_windows = None
        for family, frame in frames.items():
            hourly = metrics_for_frame(frame.loc[common])
            rolling, windows = rolling_metrics(frame, common)
            if baseline_windows is None:
                baseline_windows = windows[['station', 'datetime', 'n_paired_hours', 'is_valid', 'y_true_24h']]
            else:
                pd.testing.assert_frame_equal(baseline_windows, windows[['station', 'datetime', 'n_paired_hours', 'is_valid', 'y_true_24h']])
            rmse = hourly['regression']['rmse']
            reduction = 100 * (lr_rmse - rmse) / lr_rmse if lr_rmse > 0 else None
            row = {'scenario': scenario, 'model': family, 'total_test_keys': len(reference),
                   'common_hourly_rows': int(common.sum()), 'excluded_prediction_rows': int((~common).sum()),
                   'rmse': rmse, 'mae': hourly['regression']['mae'], 'r2': hourly['regression']['r2'],
                   'hourly_accuracy': hourly['air_quality']['accuracy'],
                   'relative_rmse_reduction_percent': reduction,
                   'hourly_accuracy_at_least_80_percent': hourly['air_quality']['accuracy'] >= .80,
                   'rmse_reduction_at_least_10_percent': reduction >= 10 if reduction is not None else None,
                   'valid_24h_windows': rolling['valid_windows'],
                   'accuracy_24h': rolling['metrics']['air_quality']['accuracy'] if rolling['metrics'] else None}
            rows.append(row)
            shared_metrics[scenario][family] = {'hourly': hourly, 'rolling_24h': rolling}
    payload = {'split': 'test', 'model_families': ['Gradient Boosting', 'Linear Regression', 'Random Forest', 'XGBoost'],
               'coverage_scope': 'all_four_supplied_model_families_per_scenario',
               'common_keys_targets_and_window_hours_verified': True,
               'source_model_identities': 'CSV family mapping supplied by caller; artifact identities of other models not independently verified',
               'source_sha256': sources, 'results': shared_metrics, 'coverage_details': coverage_details,
               'class_policy': 'shared_upper_inclusive', 'min_paired_hours': 18,
               'accuracy_scale_for_target': 'hourly', 'prediction_policy': 'clip_zero',
               'notes': ['Missing predictions are excluded through one common hourly mask per scenario.',
                         'All 24h target/prediction means use that same hourly mask.',
                         'No model selection, tuning or training is performed from test results.',
                         'LR=0 RMSE makes relative reduction undefined, not infinite success.']}
    output.mkdir(parents=True, exist_ok=False)
    try:
        pd.DataFrame(rows).to_csv(output / 'team_test_comparison.csv', index=False)
        write_json(output / 'team_test_metrics.json', payload)
    except Exception:
        shutil.rmtree(output)
        raise
    return {'status': 'compared', 'output': str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['check', 'evaluate', 'compare'], default='check')
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--artifacts-dir', default='artifacts')
    parser.add_argument('--data-dir', default=DEFAULT_DATA)
    parser.add_argument('--output-dir')
    parser.add_argument('--gb-results-dir', default=DEFAULT_OUTPUT)
    for family in ('lr', 'rf', 'xgb'):
        for scenario in ('s1', 's2'):
            parser.add_argument(f'--{family}-{scenario}')
    args = parser.parse_args()
    if args.mode == 'compare':
        paths = {s: {family: getattr(args, f'{flag}_{s.lower()}') for flag, family in
                     [('lr', 'Linear Regression'), ('rf', 'Random Forest'), ('xgb', 'XGBoost')]} for s in ('S1', 'S2')}
        if any(path is None for entry in paths.values() for path in entry.values()):
            parser.error('Comparison needs --lr-s1/--lr-s2/--rf-s1/--rf-s2/--xgb-s1/--xgb-s2 CSV paths.')
        result = compare_team(args.gb_results_dir, paths, args.output_dir or 'results/gradient_boosting_team_test_v1')
    else:
        result = evaluate_test(args.config, args.artifacts_dir, args.data_dir,
                               args.output_dir or DEFAULT_OUTPUT, execute=args.mode == 'evaluate')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
