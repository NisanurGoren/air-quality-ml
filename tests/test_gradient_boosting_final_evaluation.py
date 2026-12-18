import copy
import hashlib
import json
import platform
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from air_quality.models.gradient_boosting.common_preprocessing import CommonFoldPreprocessor, PREPROCESSING_VERSION
from air_quality.models.gradient_boosting.data_integration import DATA_VERSION
from air_quality.models.gradient_boosting.final_evaluation import evaluate_test, compare_team, digest, read_config


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        self.output = self.root / 'output'
        self.config = json.loads(Path('configs/gradient_boosting_final_test.json').read_text())
        hours = pd.date_range('2020-01-01', periods=52, freq='h')
        manifest = pd.DataFrame({'datetime': hours, 'split': ['train'] * 8 + ['validation'] * 8 + ['test'] * 36})
        manifest.to_csv(self.data / 'split_manifest.csv', index=False)
        features = ['station', 'wd', 'PM10', 'TEMP', 'DEWP', 'RH', 'TEMP_DEWP_DIFF']
        contract = dict(data_version=DATA_VERSION, negative_prediction_policy='np.clip(y_pred, 0.0, None)', row_counts={'test': 36})
        for s in ('s1', 's2'):
            contract[s + '_pretransform_feature_order'] = features
            contract[s + '_feature_order_sha256'] = hashlib.sha256(json.dumps(features, ensure_ascii=False).encode()).hexdigest()
        (self.data / 'tuning_contract_manifest.json').write_text(json.dumps(contract))
        self.X = pd.DataFrame({'station': ['A'] * 36, 'wd': ['N'] * 36,
                               'PM10': np.arange(36, dtype=float) + 1,
                               'TEMP': np.arange(36, dtype=float) + 10,
                               'DEWP': np.arange(36, dtype=float), 'RH': np.ones(36), 'TEMP_DEWP_DIFF': np.ones(36)})
        target = np.arange(36, dtype=float) + 2
        keys = pd.DataFrame({'station': ['A'] * 36, 'datetime': hours[16:], 'split': 'test',
                              'row_idx': np.arange(36), 'time_group': hours[16:].strftime('%Y-%m-%d %H:%M:%S')})
        context = self.X.copy()
        for col in keys:
            context[col] = keys[col]
        context['PM2.5'], context['target_observed'] = target, 1
        tables = {'S1_X_test_raw_pretransform.parquet': self.X, 'S2_X_test_raw_pretransform.parquet': self.X,
                  'keys_test.parquet': keys, 'y_test.parquet': pd.DataFrame({'PM2.5': target}),
                  'S2_full_context_test_pretransform.parquet': context}
        for name, frame in tables.items():
            frame.to_parquet(self.data / name, index=False)
        self.config['test_parquet_sha256'] = {name: digest(self.data / name) for name in tables}
        for scenario in ('S1', 'S2'):
            record = self.config['scenarios'][scenario]
            folder = self.root / record['run_id']
            folder.mkdir()
            pipeline = Pipeline([('preprocessing', CommonFoldPreprocessor(features)),
                                  ('model', GradientBoostingRegressor(n_estimators=5, max_depth=2, random_state=42))])
            pipeline.fit(self.X, target)
            # Fixture model training only. The tested final path is forbidden to fit.
            joblib.dump(pipeline, folder / 'pipeline.joblib')
            metadata = dict(run_id=record['run_id'], scenario=scenario, mode='tune', split='validation',
                data_version=DATA_VERSION, preprocessing_version=PREPROCESSING_VERSION,
                negative_prediction_policy='np.clip(y_pred, 0.0, None)', feature_order=features,
                versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                              pandas=pd.__version__, joblib=joblib.__version__),
                model_params=pipeline.named_steps['model'].get_params(), metrics={'rmse': record['validation_rmse']},
                input_sha256={n: digest(self.data / n) for n in ['tuning_contract_manifest.json', 'split_manifest.csv']})
            (folder / 'metadata.json').write_text(json.dumps(metadata))
            record['model_sha256'], record['metadata_sha256'] = digest(folder / 'pipeline.joblib'), digest(folder / 'metadata.json')
        self.path = self.root / 'config.json'
        self.save_config()

    def save_config(self):
        self.path.write_text(json.dumps(self.config))

    def run_evaluate(self, execute=True):
        return evaluate_test(self.path, self.root, self.data, self.output, execute)

    def team_inputs(self):
        result = {}
        for s in ('S1', 'S2'):
            ref = pd.read_csv(self.output / f'gradient_boosting_{s}_test_predictions.csv')
            result[s] = {}
            for name in ('Linear Regression', 'Random Forest', 'XGBoost'):
                f = ref.copy()
                f['y_pred'] = f.y_true + (3 if name == 'Linear Regression' else 1)
                p = self.root / f'{s}_{name}.csv'
                f.to_csv(p, index=False)
                result[s][name] = p
        return result

    def test_check_does_not_open_or_decode_test(self):
        with patch('pandas.read_parquet', side_effect=AssertionError('Test must remain unopened')), \
             patch('air_quality.models.gradient_boosting.final_evaluation.load_test_tables', side_effect=AssertionError('No test')):
            self.assertFalse(self.run_evaluate(execute=False)['test_opened'])
        self.assertFalse(self.output.exists())

    def test_fixed_pipeline_full_output_without_refit(self):
        before = {p: digest(p) for p in self.root.glob('gradient_boosting_*/*')}
        with patch.object(CommonFoldPreprocessor, 'fit', side_effect=AssertionError('No preprocessing refit')), \
             patch.object(GradientBoostingRegressor, 'fit', side_effect=AssertionError('No regressor training')):
            result = self.run_evaluate()
        self.assertEqual(result['test_rows_per_scenario'], 36)
        self.assertEqual(len(list(self.output.iterdir())), 9)
        record = json.loads((self.output / 'final_test_metrics.json').read_text())
        self.assertEqual(record['project_success']['status'], 'pending_LR_and_all_model_common_coverage')
        f = pd.read_csv(self.output / 'gradient_boosting_S1_test_predictions.csv')
        self.assertEqual(len(f), 36)
        self.assertTrue(f['split'].eq('test').all())
        self.assertTrue(f.predicted_level.between(0, 5).all())
        self.assertEqual(record['results']['S1']['rolling_24h']['valid_windows'], 19)
        self.assertEqual(before, {p: digest(p) for p in before})

    def test_bad_test_hash_prevents_all_parquet_decoding(self):
        (self.data / 'y_test.parquet').write_bytes(b'changed')
        with patch('pandas.read_parquet', side_effect=AssertionError('No decode before hashes pass')):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                self.run_evaluate()
        self.assertFalse(self.output.exists())

    def test_model_hash_is_checked_before_unpickling(self):
        self.config['scenarios']['S1']['model_sha256'] = '0' * 64
        self.save_config()
        with patch('joblib.load', side_effect=AssertionError('No unpickling')):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                self.run_evaluate()

    def test_context_target_misalignment_is_rejected(self):
        path = self.data / 'y_test.parquet'
        frame = pd.read_parquet(path)
        frame.iloc[0, 0] += 1
        frame.to_parquet(path, index=False)
        self.config['test_parquet_sha256'][path.name] = digest(path)
        self.save_config()
        with self.assertRaisesRegex(ValueError, 'alignment'):
            self.run_evaluate()
        self.assertFalse(self.output.exists())

    def test_protocol_changes_are_not_silently_accepted(self):
        self.config['train_validation_refit_decision'] = 'refit_train_validation'
        self.save_config()
        with self.assertRaises(ValueError):
            read_config(self.path)

    def test_existing_final_output_is_not_overwritten(self):
        self.output.mkdir()
        marker = self.output / 'marker'
        marker.write_text('keep')
        with patch('joblib.load', side_effect=AssertionError('No loading')):
            with self.assertRaises(FileExistsError):
                self.run_evaluate()
        self.assertEqual(marker.read_text(), 'keep')

    def test_four_model_common_mask_and_rmse_reference(self):
        self.run_evaluate()
        inputs = self.team_inputs()
        for s in ('S1', 'S2'):
            path = inputs[s]['Random Forest']
            frame = pd.read_csv(path)
            frame.loc[0:9, 'y_pred'] = np.nan
            frame.to_csv(path, index=False)
        target = self.root / 'comparison'
        compare_team(self.output, inputs, target)
        table = pd.read_csv(target / 'team_test_comparison.csv')
        self.assertEqual(len(table), 8)
        self.assertTrue(table.common_hourly_rows.eq(26).all())
        self.assertTrue(table.valid_24h_windows.eq(9).all())
        xgb = table.loc[table.model.eq('XGBoost')]
        np.testing.assert_allclose(xgb.relative_rmse_reduction_percent, 100 * 2 / 3)
        final = json.loads((target / 'team_test_metrics.json').read_text())
        self.assertTrue(final['common_keys_targets_and_window_hours_verified'])

    def test_comparison_rejects_conflicting_target_and_incomplete_families(self):
        self.run_evaluate()
        inputs = self.team_inputs()
        frame = pd.read_csv(inputs['S1']['XGBoost'])
        frame.loc[0, 'y_true'] += 1
        frame.to_csv(inputs['S1']['XGBoost'], index=False)
        with self.assertRaises(ValueError):
            compare_team(self.output, inputs, self.root / 'bad_compare')
        self.assertFalse((self.root / 'bad_compare').exists())
        inputs['S2'].pop('Linear Regression')
        with self.assertRaises(ValueError):
            compare_team(self.output, inputs, self.root / 'bad_compare')

    def test_zero_lr_rmse_and_archived_prediction_integrity(self):
        self.run_evaluate()
        inputs = self.team_inputs()
        for s in ('S1', 'S2'):
            path = inputs[s]['Linear Regression']
            f = pd.read_csv(path)
            f.y_pred = f.y_true
            f.to_csv(path, index=False)
        compare_team(self.output, inputs, self.root / 'zero_lr')
        f = pd.read_csv(self.root / 'zero_lr' / 'team_test_comparison.csv')
        self.assertTrue(f.relative_rmse_reduction_percent.isna().all())
        p = self.output / 'gradient_boosting_S1_test_predictions.csv'
        p.write_bytes(p.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            compare_team(self.output, inputs, self.root / 'tampered')


if __name__ == '__main__':
    unittest.main()
