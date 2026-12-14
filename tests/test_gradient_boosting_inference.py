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
from sklearn.pipeline import Pipeline

from air_quality.models.gradient_boosting.common_preprocessing import CommonFoldPreprocessor, PREPROCESSING_VERSION
from air_quality.models.gradient_boosting.data_integration import DATA_VERSION
from air_quality.models.gradient_boosting.model import build_model
from air_quality.models.gradient_boosting.inference import GradientBoostingPredictor, check_validation, sha256


class InferenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = 'gradient_boosting_S1_common_tuned_v1'
        self.folder = self.root / self.run
        self.folder.mkdir()
        self.X = pd.DataFrame({'station': ['A', 'B'] * 10, 'wd': ['N', 'S'] * 10,
                               'PM10': np.arange(20, dtype=float)}, index=np.arange(20) + 30)
        self.y = np.arange(20, dtype=float) - 12
        self.pipe = Pipeline([('preprocessing', CommonFoldPreprocessor(list(self.X.columns))),
                              ('model', build_model(n_estimators=5, max_depth=2))]).fit(self.X, self.y)
        joblib.dump(self.pipe, self.folder / 'pipeline.joblib')
        self.meta = dict(run_id=self.run, scenario='S1', mode='tune', split='validation',
                         data_version=DATA_VERSION, preprocessing_version=PREPROCESSING_VERSION,
                         negative_prediction_policy='np.clip(y_pred, 0.0, None)',
                         feature_order=list(self.X.columns), model_params=self.pipe.named_steps['model'].get_params(),
                         versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                                       numpy=np.__version__, pandas=pd.__version__, joblib=joblib.__version__))
        self.write()

    def write(self):
        (self.folder / 'metadata.json').write_text(json.dumps(self.meta), encoding='utf-8')

    def test_batch_single_row_order_clipping_and_no_fit(self):
        before = self.X.copy(deep=True)
        predictor = GradientBoostingPredictor('S1', self.root)
        with patch.object(CommonFoldPreprocessor, 'fit', side_effect=AssertionError('fit forbidden')):
            actual = predictor.predict_batch(self.X[['PM10', 'wd', 'station']])
            single = predictor.predict_one(self.X.iloc[0].to_dict())
        np.testing.assert_allclose(actual, np.clip(self.pipe.predict(self.X), 0, None))
        self.assertEqual(single, actual.iloc[0])
        self.assertTrue(actual.index.equals(self.X.index))
        pd.testing.assert_frame_equal(self.X, before)
        self.assertTrue((actual == 0).any())

    def test_schema_empty_and_infinite_rejected(self):
        predictor = GradientBoostingPredictor('S1', self.root)
        bad = self.X.copy()
        bad.loc[30, 'PM10'] = np.inf
        for frame in [self.X.drop(columns='PM10'), self.X.assign(target=1),
                      self.X[['station', 'wd', 'PM10', 'PM10']], bad, self.X.iloc[:0]]:
            with self.assertRaises(ValueError):
                predictor.predict_batch(frame)

    def test_missing_values_unknown_categories_do_not_change_state(self):
        predictor = GradientBoostingPredictor('S1', self.root)
        X = self.X.copy()
        X.loc[30, 'PM10'] = np.nan
        X.loc[30, 'station'] = 'UNKNOWN'
        X.loc[30, 'wd'] = None
        before = predictor.pipeline.named_steps['preprocessing'].pooled_medians_.copy()
        self.assertTrue(np.isfinite(predictor.predict_batch(X)).all())
        pd.testing.assert_series_equal(before, predictor.pipeline.named_steps['preprocessing'].pooled_medians_)

    def test_versions_identity_hash_fail_before_load(self):
        for key, value in [('scenario', 'S2'), ('preprocessing_version', 'different'),
                           ('versions', {'sklearn': '0'})]:
            original = self.meta[key]
            self.meta[key] = value
            self.write()
            with patch('joblib.load', side_effect=AssertionError('must not load')):
                with self.assertRaises(ValueError):
                    GradientBoostingPredictor('S1', self.root)
            self.meta[key] = original
        self.write()
        with patch('joblib.load', side_effect=AssertionError('must not load')):
            with self.assertRaises(ValueError):
                GradientBoostingPredictor('S1', self.root, expected_model_sha256='wrong')

    def test_model_metadata_parameter_mismatch(self):
        self.meta['model_params']['n_estimators'] = 999
        self.write()
        with self.assertRaises(ValueError):
            GradientBoostingPredictor('S1', self.root)

    def test_validation_full_row_key_prediction_and_hash_check(self):
        data = self.root / 'data'
        data.mkdir()
        names = ['tuning_contract_manifest.json', 'split_manifest.csv', 'keys_val.parquet',
                 'y_val.parquet', 'S1_X_val_raw_pretransform.parquet']
        for name in names:
            (data / name).write_bytes(name.encode())
        self.meta['input_sha256'] = {name: sha256(data / name) for name in names}
        self.write()
        predictor = GradientBoostingPredictor('S1', self.root)
        keys = pd.DataFrame({'station': self.X.station.to_numpy(),
                             'datetime': pd.date_range('2020-01-01', periods=20, freq='h')})
        saved = keys.rename(columns={'datetime': 'timestamp'}).copy()
        saved['y_true'] = self.y
        saved['y_pred'] = predictor.predict_batch(self.X).to_numpy()
        path = self.root / f'{self.run}_validation.csv'
        saved.to_csv(path, index=False)
        with patch('air_quality.models.gradient_boosting.data_integration.load_split',
                   return_value=(self.X, self.y, keys, {})) as loader:
            self.assertEqual(check_validation(predictor, data, self.root), 20)
            self.assertEqual(loader.call_args.args[2], 'validation')
            saved.loc[0, 'station'] = 'wrong'
            saved.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                check_validation(predictor, data, self.root)
            saved.loc[0, 'station'] = keys.loc[0, 'station']
            saved.loc[0, 'y_pred'] += 1
            saved.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                check_validation(predictor, data, self.root)
        (data / names[0]).write_text('changed')
        with self.assertRaises(ValueError):
            check_validation(predictor, data, self.root)


if __name__ == '__main__':
    unittest.main()
