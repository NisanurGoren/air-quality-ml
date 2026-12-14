import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from air_quality.models.gradient_boosting.delivery_analysis import (
    error_tables, shap_tables, shap_values_for_model, generate_delivery_analysis, compare_preprocessor_outputs,
)


def observations():
    return pd.DataFrame({'station': ['A', 'A', 'B', 'B'],
                         'timestamp': pd.to_datetime(['2020-01-01 00:00', '2020-01-01 01:00',
                                                      '2020-01-01 00:00', '2020-02-01 01:00']),
                         'y_true': [1., 3., 2., 6.], 'y_pred': [2., 2., 2., 4.]})


class DeliveryAnalysisTests(unittest.TestCase):
    def test_group_metrics_and_coverage_are_independent(self):
        frame = observations()
        before = frame.copy(deep=True)
        tables = error_tables(frame)
        self.assertEqual(tables['station'].n_samples.sum(), 4)
        self.assertEqual(tables['hour'].n_samples.sum(), 4)
        self.assertEqual(tables['month'].n_samples.sum(), 4)
        a = tables['station'].set_index('station').loc['A']
        self.assertEqual(a.rmse, 1.)
        self.assertEqual(a.mae, 1.)
        self.assertEqual(a.mean_error, 0.)
        month = tables['month'].set_index('month').loc['2020-02']
        self.assertTrue(pd.isna(month.r2))
        self.assertEqual(month.rmse, 2.)
        pd.testing.assert_frame_equal(frame, before)

    def test_invalid_and_duplicate_measurements_fail(self):
        for column, value in [('y_pred', np.nan), ('y_true', -1.), ('timestamp', '2020-01-01 00:30')]:
            frame = observations().astype({'timestamp': object})
            frame.loc[0, column] = value
            with self.assertRaises(ValueError):
                error_tables(frame)
        with self.assertRaises(ValueError):
            error_tables(pd.concat([observations(), observations().iloc[:1]], ignore_index=True))

    def test_group_shap_signed_sum_precedes_absolute(self):
        values = np.array([[2., -2., 4.], [-3., 1., -2.]])
        transformed, grouped = shap_tables(values, ['station_A', 'station_B', 'PM10'], ['station', 'station', 'PM10'])
        self.assertEqual(grouped.set_index('feature').loc['station', 'mean_abs_shap'], 1.)
        self.assertEqual(grouped.set_index('feature').loc['PM10', 'mean_abs_shap'], 3.)
        self.assertEqual(len(transformed), 3)
        with self.assertRaises(ValueError):
            shap_tables(values, ['a'], ['a'])

    def test_real_shap_additivity_without_refit(self):
        X = pd.DataFrame({'a': np.arange(30, dtype=float), 'b': np.tile([0., 1.], 15)})
        model = GradientBoostingRegressor(n_estimators=8, max_depth=2, random_state=42).fit(X, X.a * 2 + X.b - 20)
        before = model.predict(X.iloc[:8])
        with patch.object(model, 'fit', side_effect=AssertionError('No retraining')):
            values, base, error = shap_values_for_model(model, X.iloc[:8])
        np.testing.assert_allclose(base + values.sum(1), before, atol=1e-5)
        self.assertLess(error, 1e-5)

    def test_errors_export_is_read_only_and_refuses_overwrite(self):
        comparison = pd.DataFrame([dict(scenario=s, model='tuned', run_id=s,
                                        data_version='v5', preprocessing_version='pr11') for s in ('S1', 'S2')])
        frames = {s: observations() for s in ('S1', 'S2')}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'delivery'
            with patch('air_quality.models.gradient_boosting.delivery_analysis.load_results',
                       return_value=(comparison, frames, {'source.csv': 'hash'})):
                generate_delivery_analysis(output_dir=output, mode='errors')
                with self.assertRaises(FileExistsError):
                    generate_delivery_analysis(output_dir=output, mode='errors')
            self.assertEqual(len(list(output.iterdir())), 9)
            payload = json.loads((output / 'delivery_sources.json').read_text())
            self.assertEqual(payload['split'], 'validation')
            self.assertEqual(payload['source_sha256'], {'source.csv': 'hash'})
        pd.testing.assert_frame_equal(frames['S1'], observations())


    def test_full_export_shap_plots_tables_and_same_sample(self):
        comparison = pd.DataFrame([dict(scenario=s, model='tuned', run_id=s,
                                        data_version='v5', preprocessing_version='pr11') for s in ('S1', 'S2')])
        matrix = pd.DataFrame({'PM10': [1., 2., 3.], 'station_A': [1., 0., 1.]})
        values = np.array([[1., .1], [2., -.1], [-1., .2]])
        keys = pd.DataFrame({'validation_position': [0, 1, 2], 'station': ['A', 'B', 'A'],
                             'datetime': pd.date_range('2020-01-01', periods=3, freq='h')})
        prepared = (matrix, values, list(matrix.columns), ['PM10', 'station'], keys, {'max_additivity_error': 0.})
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'complete'
            with patch('air_quality.models.gradient_boosting.delivery_analysis.load_results',
                       return_value=(comparison, {s: observations() for s in ('S1', 'S2')}, {})), \
                 patch('air_quality.models.gradient_boosting.delivery_analysis.prepare_shap', return_value=prepared), \
                 patch('air_quality.models.gradient_boosting.delivery_analysis.audit_protocol', return_value=({'comparisons': []}, pd.DataFrame({'fold': [1, 2, 3]}))):
                generate_delivery_analysis(output_dir=output, sample_size=3)
            self.assertEqual(len(list(output.iterdir())), 18)
            source = json.loads((output / 'delivery_sources.json').read_text())
            self.assertEqual(source['shap_sample_size'], 3)
            self.assertEqual(set(source['shap_sources']), {'S1', 'S2'})


    def test_preprocessor_compare_checks_absolute_differences_and_names(self):
        a = pd.DataFrame({'RH': [1., 2.], 'TEMP_DEWP_DIFF': [3., 4.]})
        b = a.copy()
        b.loc[0, 'RH'] += .01
        result = compare_preprocessor_outputs(a, b)
        self.assertEqual(result['different_rows'], 1)
        self.assertEqual(result['different_columns'], ['RH'])
        with self.assertRaises(ValueError):
            compare_preprocessor_outputs(a, b[['TEMP_DEWP_DIFF', 'RH']])
        b.loc[1, 'RH'] = np.nan
        with self.assertRaises(ValueError):
            compare_preprocessor_outputs(a, b)



    def test_protocol_audit_has_three_real_folds_and_no_regressor_fit(self):
        import hashlib
        from air_quality.models.gradient_boosting.delivery_analysis import audit_protocol
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hours = pd.date_range('2020-01-01', periods=8, freq='h')
            pd.DataFrame({'datetime': hours, 'split': 'train'}).to_csv(root / 'split_manifest.csv', index=False)
            X = pd.DataFrame({'station': ['A'] * 8, 'wd': ['N'] * 8,
                               'TEMP': [10., 12., np.nan, 18., 20., 22., 24., 26.],
                               'DEWP': [3., 4., 5., 6., 7., 8., 9., 10.],
                               'TEMP_DEWP_DIFF': np.zeros(8), 'RH': np.zeros(8)})
            keys = pd.DataFrame({'datetime': hours, 'station': ['A'] * 8})
            (root / 'tuning_contract_manifest.json').write_text('{}')
            (root / 'keys_train.parquet').write_bytes(b'fixture')
            for scenario in ('S1', 'S2'):
                name = f'{scenario}_X_train_raw_pretransform.parquet'
                (root / name).write_bytes(b'fixture')
                folder = root / f'gradient_boosting_{scenario}_common_tuned_v1'
                folder.mkdir()
                inputs = ['tuning_contract_manifest.json', 'split_manifest.csv', 'keys_train.parquet', name]
                hashes = {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in inputs}
                (folder / 'metadata.json').write_text(json.dumps({'input_sha256': hashes}))
            with patch('air_quality.models.gradient_boosting.data_integration.load_split', return_value=(X, np.ones(8), keys, {})), \
                 patch.object(GradientBoostingRegressor, 'fit', side_effect=AssertionError('No regressor fitting')):
                result, boundaries = audit_protocol(root, root)
            self.assertEqual(len(result['comparisons']), 12)
            self.assertEqual(len(boundaries), 12)
            self.assertEqual(set(boundaries.fold), {1, 2, 3})
            self.assertEqual(set(boundaries.axis), {'observed_hours', 'full_manifest'})
            self.assertFalse(result['preapplied_imputer'])
            self.assertTrue(any(r['different_rows'] > 0 for r in result['comparisons']))


if __name__ == '__main__':
    unittest.main()
