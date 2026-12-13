"""Finish validation error/SHAP analysis without fitting or opening test data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .validation_report import load_results


def error_tables(frame):
    """Independent regression errors by station, hour of day and calendar month."""
    values = frame[['y_true', 'y_pred']].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expected nonnegative finite validation measurements.')
    times = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, errors='raise'))
    if times.hasnans or times.tz is not None or not times.equals(times.floor('h')):
        raise ValueError('Expected timezone-naive hourly timestamps.')
    if not frame.station.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError('Invalid station.')
    if pd.MultiIndex.from_arrays([frame.station, times]).has_duplicates:
        raise ValueError('Duplicate station/hour.')
    work = frame.copy()
    work['hour'] = times.hour
    work['month'] = times.to_period('M').astype(str)
    result = {}
    for group_column in ('station', 'hour', 'month'):
        rows = []
        for key, group in work.groupby(group_column, sort=True):
            actual = group.y_true.to_numpy(dtype=float)
            predicted = group.y_pred.to_numpy(dtype=float)
            mse = float(mean_squared_error(actual, predicted))
            rows.append({group_column: key, 'n_samples': len(group),
                         'rmse': float(np.sqrt(mse)), 'mae': float(mean_absolute_error(actual, predicted)),
                         'mse': mse, 'r2': float(r2_score(actual, predicted)) if len(group) > 1 else None,
                         'mean_error': float(np.mean(predicted - actual))})
        result[group_column] = pd.DataFrame(rows)
    return result


def shap_values_for_model(model, matrix):
    """Explain the raw GBR output in transformed space, checking additivity."""
    import shap
    if len(matrix) == 0 or not np.isfinite(np.asarray(matrix, dtype=float)).all():
        raise ValueError('Expected nonempty finite transformed input.')
    explainer = shap.TreeExplainer(model, feature_perturbation='tree_path_dependent', model_output='raw')
    values = np.asarray(explainer.shap_values(matrix, check_additivity=True), dtype=float)
    base = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    if values.shape != matrix.shape or base.size != 1 or not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError('Unexpected SHAP output shape/values.')
    raw = np.asarray(model.predict(matrix), dtype=float)
    reconstructed = float(base[0]) + values.sum(axis=1)
    if not np.allclose(raw, reconstructed, atol=1e-5, rtol=1e-7):
        raise ValueError('SHAP additivity check failed.')
    return values, float(base[0]), float(np.max(np.abs(raw - reconstructed)))


def shap_tables(values, names, sources):
    if values.ndim != 2 or values.shape[1] != len(names) or len(names) != len(sources):
        raise ValueError('SHAP feature dimensions differ.')
    if len(names) != len(set(names)) or values.shape[0] == 0 or not np.isfinite(values).all():
        raise ValueError('Invalid SHAP names/values.')
    transformed = pd.DataFrame({'feature': names, 'source_feature': sources,
                                'mean_abs_shap': np.abs(values).mean(axis=0)})
    grouped = pd.DataFrame(values, columns=names).T.groupby(sources, sort=True).sum().T
    grouped_table = pd.DataFrame({'feature': grouped.columns,
                                   'mean_abs_shap': grouped.abs().mean().to_numpy()})
    return (transformed.sort_values(['mean_abs_shap', 'feature'], ascending=[False, True]).reset_index(drop=True),
            grouped_table.sort_values(['mean_abs_shap', 'feature'], ascending=[False, True]).reset_index(drop=True))


def prepare_shap(scenario, artifacts_dir, data_dir, results_dir, sample_size):
    from .inference import GradientBoostingPredictor, check_validation
    from .data_integration import load_split
    from .feature_importance import importance_tables
    predictor = GradientBoostingPredictor(scenario, artifacts_dir)
    # Verifies the trained input hashes, every archived key/target/prediction.
    check_validation(predictor, data_dir, Path(results_dir) / 'predictions')
    X, _, keys, _ = load_split(data_dir, scenario, 'validation')
    if sample_size > len(X):
        raise ValueError('Sample size exceeds validation rows.')
    positions = np.sort(np.random.default_rng(42).choice(len(X), size=sample_size, replace=False))
    matrix = predictor.pipeline.named_steps['preprocessing'].transform(X.iloc[positions])
    mapping, _ = importance_tables(predictor.pipeline, predictor.required_features)
    names = list(predictor.pipeline.named_steps['preprocessing'].feature_names_out_)
    sources = mapping.set_index('feature').loc[names, 'source_feature'].tolist()
    values, base, additivity_error = shap_values_for_model(predictor.pipeline.named_steps['model'], matrix)
    sample_keys = keys.iloc[positions][['station', 'datetime']].reset_index(drop=True)
    sample_keys.insert(0, 'validation_position', positions)
    source = {'run_id': predictor.metadata['run_id'], 'model_sha256': predictor.model_sha256,
              'metadata_sha256': predictor.metadata_sha256, 'expected_raw_value': base,
              'max_additivity_error': additivity_error,
              'data_version': predictor.metadata['data_version'],
              'preprocessing_version': predictor.metadata['preprocessing_version'],
              'input_sha256': predictor.metadata['input_sha256']}
    return matrix, values, names, sources, sample_keys, source



def compare_preprocessor_outputs(left, right):
    if list(left.columns) != list(right.columns) or left.shape != right.shape:
        raise ValueError('Preprocessor feature names/order or shapes differ.')
    a, b = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite preprocessor output.')
    different = ~np.isclose(a, b, atol=1e-12, rtol=0.)
    return {'rows': len(left), 'features': left.shape[1],
            'different_rows': int(different.any(axis=1).sum()),
            'different_columns': [str(c) for c in left.columns[different.any(axis=0)]],
            'max_absolute_difference': float(np.abs(a - b).max()) if a.size else 0.}


def audit_protocol(data_dir, artifacts_dir):
    from sklearn.model_selection import TimeSeriesSplit
    from .common_preprocessing import CommonFoldPreprocessor
    from .data_integration import load_split
    from .tuning import hourly_time_splits
    from air_quality.features.fold_preprocessor import FoldPreprocessor
    import inspect
    root = Path(data_dir)
    manifest = pd.read_csv(root / 'split_manifest.csv')
    hours = pd.DatetimeIndex(pd.to_datetime(manifest.loc[manifest['split'].eq('train'), 'datetime']))
    if (hours.empty or hours.hasnans or hours.tz is not None or not hours.is_unique
            or not hours.is_monotonic_increasing or not hours.equals(hours.floor('h'))
            or not (np.diff(hours.to_numpy(dtype='datetime64[ns]')) == np.timedelta64(1, 'h')).all()):
        raise ValueError('Training manifest must be continuous unique chronological hours.')
    comparisons, boundaries = [], []
    for scenario in ('S1', 'S2'):
        X, _, keys, _ = load_split(root, scenario, 'train')
        meta_path = Path(artifacts_dir) / f'gradient_boosting_{scenario}_common_tuned_v1' / 'metadata.json'
        meta = json.loads(meta_path.read_text(encoding='utf-8-sig'))
        for name in ('tuning_contract_manifest.json', 'split_manifest.csv', 'keys_train.parquet',
                     f'{scenario}_X_train_raw_pretransform.parquet'):
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != meta['input_sha256'].get(name):
                raise ValueError(f'Training audit input differs from recorded experiment: {name}')
        times = pd.DatetimeIndex(keys.datetime)
        if not times.isin(hours).all():
            raise ValueError('Observed hours outside training manifest.')
        full_splits = []
        for fold, (tr, va) in enumerate(TimeSeriesSplit(n_splits=3).split(hours), start=1):
            train = np.flatnonzero(times.isin(hours[tr]))
            val = np.flatnonzero(times.isin(hours[va]))
            if not len(train) or not len(val):
                raise ValueError('Empty audit fold.')
            full_splits.append((train, val))
            boundaries.append({'scenario': scenario, 'axis': 'full_manifest', 'fold': fold,
                               'train_hours': len(tr), 'validation_hours': len(va),
                               'validation_start': hours[va[0]].isoformat(),
                               'validation_end': hours[va[-1]].isoformat(),
                               'train_rows': len(train), 'validation_rows': len(val)})
        for fold, (tr, va) in enumerate(hourly_time_splits(times), start=1):
            boundaries.append({'scenario': scenario, 'axis': 'observed_hours', 'fold': fold,
                               'train_hours': times[tr].nunique(), 'validation_hours': times[va].nunique(),
                               'validation_start': times[va].min().isoformat(),
                               'validation_end': times[va].max().isoformat(),
                               'train_rows': len(tr), 'validation_rows': len(va)})
        for fold, (train, val) in enumerate(full_splits, start=1):
            print(f'{scenario}: preprocessing audit fold {fold}/3 (no regressor fitting).', flush=True)
            old = CommonFoldPreprocessor(list(X.columns), scale=False).fit(X.iloc[train])
            shared = FoldPreprocessor(list(X.columns), scale=False).fit(X.iloc[train])
            for part, indices in [('train', train), ('validation', val)]:
                comparison = compare_preprocessor_outputs(old.transform(X.iloc[indices]), shared.transform(X.iloc[indices]))
                comparisons.append({'scenario': scenario, 'fold': fold, 'part': part, **comparison})
    source_hashes = {}
    for cls in (CommonFoldPreprocessor, FoldPreprocessor):
        path = Path(inspect.getfile(cls))
        source_hashes[cls.__name__] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'comparisons': comparisons, 'class_source_sha256': source_hashes,
            'comparison_axis': 'full_training_manifest_TimeSeriesSplit_3_gap_0',
            'absolute_tolerance': 1e-12, 'relative_tolerance': 0.,
            'preapplied_imputer': False, 'regressor_training_performed': False,
            'note': 'Preprocessors are fit separately within each fold. Differences do not automatically invalidate archived experiments.'}, pd.DataFrame(boundaries)


def generate_delivery_analysis(results_dir='results', artifacts_dir='artifacts',
                               data_dir='artifacts/s1_s2_modeling/02_preprocessed_data',
                               output_dir='results/figures/gradient_boosting_delivery_validation_v1',
                               sample_size=300, mode='all'):
    if mode not in ('all', 'errors', 'shap', 'audit'):
        raise ValueError('Unsupported mode.')
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 1:
        raise ValueError('Sample size must be a positive integer.')
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError('Output exists; use a new --output-dir.')
    if mode in ('all', 'shap'):
        import shap
    comparison, predictions, hashes = load_results(results_dir)
    protocol = audit_protocol(data_dir, artifacts_dir) if mode in ('all', 'audit') else None
    tables, shap_data = {}, {}
    for scenario in ('S1', 'S2'):
        if mode in ('all', 'errors'):
            tables[scenario] = error_tables(predictions[scenario])
        if mode in ('all', 'shap'):
            print(f'{scenario}: SHAP on {sample_size} validation rows; no training.', flush=True)
            shap_data[scenario] = prepare_shap(scenario, artifacts_dir, data_dir, results_dir, sample_size)
    if shap_data:
        pd.testing.assert_frame_equal(shap_data['S1'][4], shap_data['S2'][4])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    destination.mkdir(parents=True, exist_ok=False)
    for scenario, group_tables in tables.items():
        for name, table in group_tables.items():
            table.to_csv(destination / f'{scenario}_errors_by_{name}.csv', index=False)
    if tables:
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for axis, grouping in zip(axes, ('station', 'month')):
            for scenario in ('S1', 'S2'):
                table = tables[scenario][grouping]
                axis.plot(table[grouping].astype(str), table.rmse, marker='o', label=scenario)
            axis.set(title=f'Validation RMSE by {grouping}', ylabel='PM2.5 RMSE (ug/m3)')
            axis.tick_params(axis='x', labelrotation=65)
            axis.legend()
            axis.grid(alpha=.25)
        figure.tight_layout()
        figure.savefig(destination / '01_station_month_errors.png', dpi=250, bbox_inches='tight')
        plt.close(figure)
    for scenario, (matrix, values, names, sources, keys, source) in shap_data.items():
        transformed, grouped = shap_tables(values, names, sources)
        transformed.to_csv(destination / f'{scenario}_shap_transformed.csv', index=False)
        grouped.to_csv(destination / f'{scenario}_shap_grouped.csv', index=False)
        shap.summary_plot(values, matrix, feature_names=names, max_display=20, show=False)
        figure = plt.gcf()
        figure.suptitle(f'{scenario} - raw GBR SHAP, validation sample', y=1.02)
        figure.savefig(destination / f'{scenario}_shap_beeswarm.png', dpi=200, bbox_inches='tight')
        plt.close(figure)
    if protocol is not None:
        (destination / 'preprocessor_comparison.json').write_text(json.dumps(protocol[0], indent=2, allow_nan=False), encoding='utf-8')
        protocol[1].to_csv(destination / 'cv_boundary_comparison.csv', index=False)
    if shap_data:
        shap_data['S1'][4].to_csv(destination / 'shap_sample_keys.csv', index=False)
    payload = {'split': 'validation', 'mode': mode, 'random_state': 42,
               'shap_sample_size': sample_size if shap_data else None,
               'shap_version': shap.__version__ if shap_data else None,
               'source_sha256': hashes,
               'experiments': comparison.loc[comparison.model.eq('tuned'),
                   ['scenario', 'run_id', 'data_version', 'preprocessing_version']].to_dict('records'),
               'shap_sources': {s: value[5] for s, value in shap_data.items()},
               'notes': ['No fitting or test data access. Existing models unchanged.',
                         'SHAP explains RAW GBR predictions before zero clipping, in transformed feature space.',
                         'Tree-path-dependent SHAP uses stored training tree path counts, no external background.',
                         'Grouped SHAP sums signed one-hot contributions per row BEFORE mean absolute value.',
                         'SHAP is not causality; correlated features can share attribution.',
                         'Hour means hour of day; month means calendar year-month.',
                         'Segment tables use all validation rows; single-row R2 is undefined.',
                         'Original PR11 preprocessing and observed-hour CV remain archived, not relabelled.']}
    (destination / 'delivery_sources.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    summary = ["# Gradient Boosting validation teslim özeti", "",
               "Bu dosya mevcut validation sonuçlarından üretilmiştir. Test başarısı değildir.", "",
               "## Deneyler", "", "| Senaryo | Validation RMSE | MAE | R2 |", "|---|---:|---:|---:|"]
    for _, row in comparison.loc[comparison.model.eq('tuned')].iterrows():
        # Tests may provide identity-only comparison fixtures.
        if 'rmse' in row:
            summary.append(f"| {row['scenario']} | {row['rmse']:.4f} | {row['mae']:.4f} | {row['r2']:.4f} |")
    if tables:
        summary += ["", "## İstasyon ve zaman hataları", ""]
        for scenario, grouped_errors in tables.items():
            worst = grouped_errors['station'].sort_values('rmse', ascending=False).iloc[0]
            summary.append(f"- {scenario}: en yüksek validation RMSE istasyonu {worst['station']}; RMSE={worst['rmse']:.4f}, n={int(worst['n_samples'])}.")
        summary.append("Saat tabloları günün saatini, ay tabloları takvimdeki yıl-ay dönemini gösterir; tek gözlemde R2 tanımsızdır.")
    if shap_data:
        summary += ["", "## SHAP", "", f"Her senaryoda aynı {sample_size} validation satırı, seed=42 kullanılmıştır.",
                    "SHAP, sıfıra kırpmadan önceki model çıktısını açıklar; nedensellik göstermez."]
        for scenario, (_, values, names, sources, _, source) in shap_data.items():
            _, grouped = shap_tables(values, names, sources)
            top = ', '.join(grouped.feature.head(3))
            summary.append(f"- {scenario}: en yüksek ortalama mutlak gruplandırılmış katkılar: {top}.")
    if protocol is not None:
        summary += ["", "## Ön işleme ve CV denetimi", "",
                    "İki sınıf ham v5 train verisinde aynı tam-manifesto CV katlarında ayrı ayrı fit edilmiştir. Önceden doldurma uygulanmamıştır."]
        for scenario in ('S1', 'S2'):
            for part in ('train', 'validation'):
                records = [r for r in protocol[0]['comparisons'] if r['scenario'] == scenario and r['part'] == part]
                if records:
                    summary.append(f"- {scenario} {part}: üç kattaki farklı satır sayıları: " + ', '.join(str(r['different_rows']) for r in records) + '.')
        summary.append("CV tablosu eski gözlenen-saat sınırlarını tam manifesto sınırlarıyla yan yana gösterir. Denetim mevcut modelleri veya aramalarını değiştirmez.")
    summary += ["", "## Teslim ve açık kararlar", "",
                "- Eğitim/tuning, validation regresyon ve saatlik sınıf çıktıları, ağaç/permutation önemleri ve inference kodu mevcut teslimlerdir.",
                "- Model dosyaları ayrı GB_Streamlit_Models_v1.zip paketindedir; bu rapor modeli tekrar eğitmez.",
                "- Nihai test, tüm modellerin ortak 24 saatlik maskesi ve train/refit tercihi ekip kararı sonrasında tamamlanacaktır.",
                "- Linear Regression karşılaştırması aynı test anahtarları üzerinden ilgili model sorumlusuyla yapılacaktır.",
                "- Streamlit ekran bağlantısını Berke doğrulayacaktır.",
                "- Eski protokol farkları korunur; tüm modellerle birebir eşit protokol iddiası yapılmaz.", ""]
    (destination / 'delivery_summary.md').write_text('\n'.join(summary), encoding='utf-8')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--artifacts-dir', default='artifacts')
    parser.add_argument('--data-dir', default='artifacts/s1_s2_modeling/02_preprocessed_data')
    parser.add_argument('--output-dir', default='results/figures/gradient_boosting_delivery_validation_v1')
    parser.add_argument('--sample-size', type=int, default=300)
    parser.add_argument('--mode', choices=['all', 'errors', 'shap', 'audit'], default='all')
    args = parser.parse_args()
    print(generate_delivery_analysis(**vars(args)))
    print('Validation only; no training or test access.')


if __name__ == '__main__':
    main()
