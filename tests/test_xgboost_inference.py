import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from air_quality.models.xgboost.data_integration import _FEATURES
from air_quality.models.xgboost.inference import XGBoostPredictor, load_predictor, required_features
from air_quality.models.xgboost.run_final_test import DEFAULT_SELECTION


def _row(scenario="S1"):
    return dict.fromkeys(_FEATURES[scenario], 0.0) | {
        "station": "Aotizhongxin", "wd": "NW", "month": 12, "dayofweek": 4,
    }


class XGBoostInferenceTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = Mock()
        self.pipeline.predict.side_effect = lambda frame: np.resize(np.array([-2.0, 9.05]), len(frame))

    def _predictor(self, scenario="S1"):
        return XGBoostPredictor(scenario, f"xgboost_{scenario}_common_tuned_v1", _FEATURES[scenario], self.pipeline)

    def test_feature_contract_and_invalid_scenario(self):
        self.assertEqual(len(required_features("S1")), 35)
        self.assertEqual(len(required_features("S2")), 73)
        self.assertEqual(required_features("S2")[:35], required_features("S1"))
        self.assertNotIn("PM2.5", required_features("S2"))
        for scenario in ("s1", "S3", None, []):
            with self.subTest(scenario=scenario), self.assertRaisesRegex(ValueError, "Geçersiz senaryo"):
                load_predictor(scenario)

    def test_batch_and_single_expose_hourly_raw_clipped_and_provisional_level(self):
        for scenario in ("S1", "S2"):
            with self.subTest(scenario=scenario):
                predictor = self._predictor(scenario)
                frame = pd.DataFrame([_row(scenario), _row(scenario)], index=[4, 4])
                original = frame.copy(deep=True)
                predicted = predictor.predict_batch(frame)
                pd.testing.assert_frame_equal(frame, original)
                pd.testing.assert_index_equal(predicted.index, frame.index)
                self.assertEqual(self.pipeline.predict.call_args.args[0].index.tolist(), [0, 1])
                self.assertEqual(predicted["pm25_raw"].tolist(), [-2.0, 9.05])
                self.assertEqual(predicted["pm25_clip_zero"].tolist(), [0.0, 9.05])
                self.assertEqual(predicted["air_quality_level"].tolist(), [0, 1])
                single = predictor.predict_one(dict(reversed(list(_row(scenario).items()))))
                self.assertEqual(single, predicted.to_dict("records")[0])
                self.assertEqual(single["unit"], "µg/m³")
                self.assertEqual(single["time_scale"], "hourly")
                self.assertEqual(single["prediction_policy"], "clip_zero")
                self.assertEqual(single["class_policy"], "shared_upper_inclusive")
                self.assertTrue(single["class_policy_provisional"])
                json.dumps(single)
        self.pipeline.fit.assert_not_called()
        self.pipeline.fit_transform.assert_not_called()

    def test_batch_requires_exact_column_set_and_order(self):
        frame = pd.DataFrame([_row()])
        for data, message in (
            (frame.drop(columns="wd"), "Eksik sütunlar: wd"),
            (frame.assign(**{"PM2.5": [12]}), "Beklenmeyen sütunlar: PM2.5"),
            (frame.iloc[:, ::-1], "özellik sırası"),
            (pd.concat([frame, frame[["wd"]]], axis=1), "Yinelenen sütun"),
            (frame.iloc[:0], "en az bir satır"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self._predictor().predict_batch(data)
        self.pipeline.predict.assert_not_called()

    def test_input_types_and_nonfinite_values_are_rejected(self):
        predictor = self._predictor()
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            predictor.predict_batch([_row()])
        with self.assertRaisesRegex(TypeError, "eşlemesi"):
            predictor.predict_one(pd.DataFrame([_row()]))
        for fields, message in (
            ({"PM10": "12.5"}, "PM10: sayısal"),
            ({"PM10": True}, "PM10: sayısal"),
            ({"PM10": 2 + 3j}, "PM10: sayısal"),
            ({"PM10": np.inf}, "PM10: sonsuz"),
            ({"station": 17}, "station: metin"),
            ({"station": None}, "station: geçerli"),
            ({"wd": 3}, "wd: metin"),
            ({"hour": None}, "hour: takvim"),
            ({"is_weekend": 2}, "is_weekend: 0 veya 1"),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, message):
                predictor.predict_one(_row() | fields)
        self.pipeline.predict.assert_not_called()

    def test_contract_missing_values_pass_through_to_pipeline(self):
        row = _row("S2") | {
            "wd": None, "wd_missing": 1, "wind_u": None,
            "PM10": pd.NA, "PM10_missing": 1, "PM2.5_lag_1": np.nan, "PM2.5_lag_1_missing": 1,
            "PM2.5_roll_std_3": None,
        }
        self._predictor("S2").predict_one(row)
        called = self.pipeline.predict.call_args.args[0]
        for name in ("wd", "wind_u", "PM10", "PM2.5_lag_1", "PM2.5_roll_std_3"):
            self.assertTrue(pd.isna(called.at[0, name]), name)
        for name in ("wd_missing", "PM10_missing", "PM2.5_lag_1_missing"):
            self.assertEqual(called.at[0, name], 1)

    def test_unknown_station_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "station: geçerli bir v5 istasyon adı"):
            self._predictor().predict_one(_row() | {"station": "Beijing"})
        self.pipeline.predict.assert_not_called()

    def test_invalid_wind_direction_is_rejected(self):
        frame = pd.DataFrame([_row(), _row() | {"wd": "NNNW"}])
        with self.assertRaisesRegex(ValueError, "wd: geçersiz rüzgâr yönü"):
            self._predictor().predict_batch(frame)
        self.pipeline.predict.assert_not_called()

    def test_allowed_missing_wind_directions_reach_pipeline_with_flag(self):
        missing_directions = [None, np.nan, pd.NA, "", "NA", "__MISSING__", " NA "]
        frame = pd.DataFrame([_row() | {"wd": direction, "wd_missing": 1} for direction in missing_directions])
        self._predictor().predict_batch(frame)
        received = self.pipeline.predict.call_args.args[0]
        pd.testing.assert_frame_equal(received[["wd", "wd_missing"]], frame[["wd", "wd_missing"]])

    def test_missing_indicators_are_binary_and_agree_with_values(self):
        for fields, message in (
            ({"PM10": None}, "PM10_missing: PM10"),
            ({"PM10_missing": 2}, "PM10_missing: eksik olmayan 0 veya 1"),
            ({"PM2.5_lag_1_missing": 1}, "PM2.5_lag_1_missing: PM2.5_lag_1"),
            ({"wd": "__MISSING__", "wd_missing": 0}, "wd_missing: wd"),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, message):
                self._predictor("S2").predict_one(_row("S2") | fields)

    def test_nullable_integer_measurements_allow_fractional_pipeline_imputation(self):
        frame = pd.DataFrame([_row(), _row()])
        frame["PM10"] = pd.array([pd.NA, 17], dtype="Int64")
        frame["PM10_missing"] = [1, 0]
        self._predictor().predict_batch(frame)
        received = self.pipeline.predict.call_args.args[0]["PM10"]
        self.assertEqual(received.dtype.kind, "f")
        self.assertTrue(received.isna().iloc[0])
        self.assertEqual(frame["PM10"].dtype, pd.Int64Dtype())

    def test_lost_s2_columns_are_reported_without_predicting(self):
        with self.assertRaisesRegex(ValueError, "Eksik sütunlar: .*PM2.5_lag_1"):
            self._predictor("S2").predict_one(_row())
        self.pipeline.predict.assert_not_called()

    def test_selection_must_match_pinned_hash_before_loading(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / DEFAULT_SELECTION
            path.parent.mkdir(parents=True)
            path.write_bytes(b'{"scenarios": {}}')
            with patch("air_quality.models.xgboost.inference._read_selected_model") as read:
                with self.assertRaisesRegex(ValueError, "Model seçim kaydı SHA256 değeri uyuşmuyor"):
                    load_predictor("S1", repository_root=root)
                read.assert_not_called()

    def test_selected_model_loader_is_reused_after_selection_check(self):
        entry = {"run_id": "xgboost_S2_common_tuned_v1"}
        selection = {"scenarios": {"S2": entry}}
        contents = json.dumps(selection).encode("utf-8")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / DEFAULT_SELECTION
            path.parent.mkdir(parents=True)
            path.write_bytes(contents)
            with (
                patch("air_quality.models.xgboost.inference._SELECTION_SHA256", sha256(contents).hexdigest()),
                patch(
                    "air_quality.models.xgboost.inference._read_selected_model",
                    return_value=(self.pipeline, entry, {}),
                ) as read,
            ):
                predictor = load_predictor("S2", repository_root=root)
        read.assert_called_once_with(root.resolve(), "S2", selection, entry)
        self.assertEqual(predictor.run_id, entry["run_id"])
        self.assertEqual(predictor.feature_names, _FEATURES["S2"])


if __name__ == "__main__":
    unittest.main()
