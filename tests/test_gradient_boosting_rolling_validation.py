import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from air_quality.models.gradient_boosting.rolling_validation_report import (
    evaluate_validation_windows, generate_report,
)


def predictions(hours=None):
    hours = pd.date_range('2020-01-01', periods=36, freq='h') if hours is None else hours
    frame = pd.DataFrame({'station': ['A'] * len(hours), 'timestamp': hours,
                          'y_true': np.arange(len(hours), dtype=float) + 1,
                          'y_pred': np.arange(len(hours), dtype=float) + 2})
    other = frame.copy()
    other.y_pred += 1
    return {'S1': frame, 'S2': other}


def evaluate(frames, **kwargs):
    return evaluate_validation_windows(frames, class_policy='shared_upper_inclusive', **kwargs)


class RollingValidationTests(unittest.TestCase):
    def test_eighteen_hour_boundary_and_cross_midnight(self):
        frames = predictions(pd.date_range('2020-01-01 12:00', periods=36, freq='h'))
        metrics, windows, _ = evaluate(frames)
        w = windows['S1']
        self.assertFalse(w.iloc[16].is_valid)
        self.assertTrue(w.iloc[17].is_valid)
        self.assertEqual(w.iloc[17].n_paired_hours, 18)
        self.assertAlmostEqual(w.iloc[17].y_true_24h, np.mean(np.arange(1, 19)))
        self.assertEqual(w.iloc[23].n_paired_hours, 24)
        self.assertEqual(metrics['S1']['valid_windows'], 19)
        self.assertAlmostEqual(metrics['S1']['regression']['rmse'], 1.)
        self.assertAlmostEqual(metrics['S2']['regression']['rmse'], 2.)

    def test_time_gap_uses_actual_hours_not_row_count(self):
        h = pd.Timestamp('2020-01-01') + pd.to_timedelta(list(range(18)) + list(range(40, 58)), unit='h')
        _, windows, _ = evaluate(predictions(h))
        self.assertEqual(windows['S1'].iloc[18].n_paired_hours, 2)
        self.assertFalse(windows['S1'].iloc[18].is_valid)
        self.assertEqual(windows['S1'].iloc[-1].n_paired_hours, 18)

    def test_external_missingness_masks_actual_and_both_predictions(self):
        frames = predictions()
        external = frames['S1'].copy()
        external.loc[:9, 'y_pred'] = np.nan
        before = external.copy(deep=True)
        metrics, windows, coverage = evaluate(frames, coverage_frames=[external])
        self.assertFalse(windows['S1'].iloc[26].is_valid)
        self.assertTrue(windows['S1'].iloc[27].is_valid)
        self.assertAlmostEqual(windows['S1'].iloc[27].y_true_24h, np.mean(np.arange(11, 29)))
        self.assertEqual(metrics['S1']['valid_windows'], metrics['S2']['valid_windows'])
        self.assertEqual(int(coverage.iloc[0].common_hourly_rows), 26)
        pd.testing.assert_frame_equal(external, before)

    def test_station_history_is_not_shared(self):
        frames = predictions()
        for s in frames:
            second = frames[s].copy()
            second.station = 'B'
            second[['y_true', 'y_pred']] += 100
            frames[s] = pd.concat([frames[s], second], ignore_index=True).sample(frac=1, random_state=1)
        _, windows, coverage = evaluate(frames)
        self.assertEqual(len(coverage), 2)
        for station in ('A', 'B'):
            part = windows['S1'][windows['S1'].station.eq(station)]
            self.assertEqual(part.iloc[0].n_paired_hours, 1)
            self.assertEqual(int(part.is_valid.sum()), 19)

    def test_bad_external_keys_targets_and_policy_are_rejected(self):
        frames = predictions()
        for column, value in [('station', 'wrong'), ('y_true', 999.), ('y_pred', -1.), ('y_pred', np.inf)]:
            external = frames['S1'].copy()
            external.loc[0, column] = value
            with self.subTest(column=column, value=value):
                with self.assertRaises((ValueError, AssertionError)):
                    evaluate(frames, coverage_frames=[external])
        for value in (0, 25, True, 18.5):
            with self.assertRaises(ValueError):
                evaluate(frames, min_paired_hours=value)
        with self.assertRaises(ValueError):
            evaluate_validation_windows(frames, class_policy='unapproved_unknown')

    def test_zero_valid_windows_has_null_metrics(self):
        frames = predictions()
        external = frames['S1'].copy()
        external.y_pred = np.nan
        metrics, _, _ = evaluate(frames, coverage_frames=[external])
        self.assertEqual(metrics['S1']['valid_windows'], 0)
        self.assertIsNone(metrics['S1']['regression'])
        self.assertIsNone(metrics['S1']['air_quality'])

    def test_explicit_class_policies_preserved_on_rolling_values(self):
        frames = predictions()
        for frame in frames.values():
            frame.y_true, frame.y_pred = 9.05, 9.
        shared, _, _ = evaluate(frames)
        truncated, _, _ = evaluate_validation_windows(frames, class_policy='truncate_to_one_decimal')
        self.assertEqual(shared['S1']['air_quality']['accuracy'], 0.)
        self.assertEqual(truncated['S1']['air_quality']['accuracy'], 1.)

    def test_export_records_scope_sources_and_preserves_files(self):
        frames = predictions()
        comparison = pd.DataFrame([dict(scenario=s, model='tuned', run_id=s,
                                        data_version='v5', preprocessing_version='pr11') for s in frames])
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'report'
            with patch('air_quality.models.gradient_boosting.rolling_validation_report.load_results',
                       return_value=(comparison, frames, {'predictions.csv': 'hash'})), \
                 patch('joblib.load', side_effect=AssertionError('No model loading')):
                generate_report('unused', output, class_policy='shared_upper_inclusive')
                before = {p.name: p.read_bytes() for p in output.iterdir()}
                with self.assertRaises(FileExistsError):
                    generate_report('unused', output, class_policy='shared_upper_inclusive')
            self.assertEqual(len(before), 4)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})
            payload = json.loads((output / 'rolling_metrics.json').read_text())
            self.assertEqual(payload['coverage_scope'], 'gb_s1_s2_only')
            self.assertFalse(payload['team_common_coverage_verified'])
            self.assertEqual(payload['source_sha256'], {'predictions.csv': 'hash'})
            self.assertEqual(payload['min_paired_hours'], 18)
            self.assertEqual(payload['split'], 'validation')
        pd.testing.assert_frame_equal(frames['S1'], predictions()['S1'])


if __name__ == '__main__':
    unittest.main()
