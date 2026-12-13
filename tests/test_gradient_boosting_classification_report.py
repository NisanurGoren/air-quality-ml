import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from air_quality.models.gradient_boosting.classification_report import classify_frame, generate_report
from air_quality.models.xgboost.evaluation import pm25_to_levels


def frame():
    return pd.DataFrame({
        'station': ['A'] * 6,
        'timestamp': pd.date_range('2020-01-01', periods=6, freq='h'),
        'y_true': [0., 20., 40., 70., 150., 250.],
        'y_pred': [0., 20., 40., 70., 150., 250.],
    })


class HourlyClassificationTests(unittest.TestCase):
    def test_exact_boundaries_and_policy_difference(self):
        bounds = np.array([9., 35.4, 55.4, 125.4, 225.4])
        for i, value in enumerate(bounds):
            values = np.array([np.nextafter(value, -np.inf), value, np.nextafter(value, np.inf)])
            np.testing.assert_array_equal(pm25_to_levels(values, class_policy='shared_upper_inclusive'), [i, i, i + 1])
        f = frame().iloc[:1].copy()
        f['y_true'], f['y_pred'] = 9.05, 9.
        self.assertEqual(classify_frame(f, 'shared_upper_inclusive')['accuracy'], 0.)
        self.assertEqual(classify_frame(f, 'truncate_to_one_decimal')['accuracy'], 1.)

    def test_all_six_classes_perfect_and_missing_class_macro(self):
        result = classify_frame(frame(), 'shared_upper_inclusive')
        self.assertEqual(result['accuracy'], 1.)
        self.assertEqual(result['macro_f1'], 1.)
        np.testing.assert_array_equal(result['confusion_matrix'], np.eye(6, dtype=int))
        result = classify_frame(frame().iloc[:1], 'shared_upper_inclusive')
        self.assertAlmostEqual(result['macro_precision'], 1 / 6)
        self.assertAlmostEqual(result['macro_recall'], 1 / 6)

    def test_confusion_orientation_and_input_preserved(self):
        f = frame()
        f.loc[0, 'y_pred'] = 20.
        before = f.copy(deep=True)
        result = classify_frame(f, 'shared_upper_inclusive')
        self.assertEqual(result['confusion_matrix'][0][1], 1)
        self.assertEqual(result['confusion_matrix'][1][0], 0)
        self.assertAlmostEqual(result['accuracy'], 5 / 6)
        pd.testing.assert_frame_equal(f, before)

    def test_bad_values_and_keys_are_rejected(self):
        for column, value in [('station', ''), ('timestamp', '2020-01-01 00:30'),
                              ('timestamp', None), ('y_true', -1.), ('y_pred', np.nan), ('y_pred', np.inf)]:
            f = frame().astype({'timestamp': object})
            f.loc[0, column] = value
            with self.subTest(column=column, value=value):
                with self.assertRaises(ValueError):
                    classify_frame(f, 'shared_upper_inclusive')
        duplicate = pd.concat([frame(), frame().iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            classify_frame(duplicate, 'shared_upper_inclusive')
        with self.assertRaises(ValueError):
            classify_frame(frame(), 'unknown')

    def test_export_records_policy_sources_and_never_overwrites(self):
        comparison = pd.DataFrame([
            dict(scenario=s, model='tuned', run_id=f'run_{s}', data_version='v5', preprocessing_version='pr11')
            for s in ('S1', 'S2')])
        predictions = {s: frame() for s in ('S1', 'S2')}
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / 'report'
            with patch('air_quality.models.gradient_boosting.classification_report.load_results',
                       return_value=(comparison, predictions, {'source.csv': 'abc'})):
                generate_report('unused', destination, class_policy='shared_upper_inclusive')
                with self.assertRaises(FileExistsError):
                    generate_report('unused', destination, class_policy='shared_upper_inclusive')
            self.assertEqual(len(list(destination.iterdir())), 4)
            payload = json.loads((destination / 'hourly_metrics.json').read_text())
            self.assertEqual(payload['split'], 'validation')
            self.assertEqual(payload['class_policy'], 'shared_upper_inclusive')
            self.assertEqual(payload['source_sha256'], {'source.csv': 'abc'})
            self.assertEqual(payload['metrics']['S1']['n_samples'], 6)
            self.assertEqual(len(pd.read_csv(destination / 'hourly_per_class.csv')), 12)
            for value in predictions.values():
                pd.testing.assert_frame_equal(value, frame())


if __name__ == '__main__':
    unittest.main()
