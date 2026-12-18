import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from air_quality.models.random_forest import final_evaluation as rf


class FinalEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = rf.protocol()
        self.f = pd.DataFrame({
            "station": np.repeat(list("ABCDEFGHIJKL"), 25),
            "timestamp": np.tile(rf.HOURS[:25], 12),
            "y_true": np.tile(np.arange(25.), 12),
        })
        self.f["y_pred"] = self.f.y_true+1
        self.models = {s: SimpleNamespace(required_features=["station", "a"],
                                          run_id=e["run_id"]) for s, e in self.config["scenarios"].items()}
        k = self.f.rename(columns={"timestamp": "datetime"})
        k = k.assign(row_idx=k.index, split="test", time_group=k.datetime.astype(str))
        ctx = k.assign(a=2., target_observed=1)
        ctx["PM2.5"] = k.y_true
        self.tables = {"keys_test.parquet": k[["row_idx", "station", "datetime", "split", "time_group"]],
                       "y_test.parquet": ctx[["PM2.5"]],
                       "S2_full_context_test_pretransform.parquet": ctx}
        self.x = "S1_X_test_raw_pretransform.parquet"
        for s in rf.SC:
            self.tables[s+"_X_test_raw_pretransform.parquet"] = ctx[["station", "a"]].copy()
        size = patch.object(rf, "N", len(k))
        size.start()
        self.addCleanup(size.stop)

    def test_approval(self):
        for key, value in (("approved", False), ("class_policy", "other")):
            with patch.object(Path, "read_bytes", return_value=json.dumps({**self.config, key: value}).encode()):
                self.assertRaises(ValueError, rf.protocol)

    def test_selection(self):
        with patch.object(rf.inference, "_read_selection", return_value={
                "scenarios": {"S1": {"selected_run_id": "other"}}}):
            self.assertRaises(ValueError, rf.check, self.config)

    def test_trust(self):
        for field in ("metadata_sha256", "pipeline_sha256"):
            path = self.root/field
            path.write_bytes(b"wrong")
            self.assertRaises(ValueError, rf.checked, path, self.config["scenarios"]["S1"][field])

    def test_gate(self):
        hashes = self.config["test_parquet_sha256"]
        with patch.object(pd, "read_parquet") as decode, patch.object(rf, "DATA", self.root):
            for name in hashes:
                (self.root/name).write_bytes(b"x")
            values = dict.fromkeys(hashes, rf.digest(b"x"))
            values["y_test.parquet"] = "wrong"
            self.assertRaises(ValueError, rf.load_test, values, self.models)
            self.assertRaises(ValueError, rf.load_test, {}, self.models)
            decode.assert_not_called()

    def test_alignment(self):
        base, xs = rf.align(self.tables, self.models)
        self.assertTrue(base.station.equals(xs["S1"].station))
        for name, col, value in ((self.x, "a", 3), (self.x, "a", np.inf),
                                 ("keys_test.parquet", "split", "train"),
                                 ("keys_test.parquet", "row_idx", 5),
                                 ("y_test.parquet", "PM2.5", 3),
                                 ("S2_full_context_test_pretransform.parquet", "target_observed", 0)):
            t = self.tables[name].copy()
            t.loc[0, col] = value
            self.assertRaises((AssertionError, ValueError), rf.align, {**self.tables, name: t}, self.models)
        for cols in (["a", "station"], ["station"]):
            self.assertRaises(ValueError, rf.align, {**self.tables, self.x: self.tables[self.x][cols]}, self.models)

    def test_invalid_rows(self):
        for v in (-1, np.nan, np.inf):
            self.assertRaises(ValueError, rf.validate, self.f.assign(y_true=v), rf.N)
        self.f.loc[0] = self.f.loc[1]
        self.assertRaises(ValueError, rf.validate, self.f, rf.N)

    def test_manifest(self):
        dates = pd.date_range(end=rf.HOURS[-1], periods=len(rf.HOURS)+2, freq="h")
        m = pd.DataFrame(dict(datetime=dates, split=["train", "validation"]+["test"]*len(rf.HOURS)))
        rf.manifest_hours(m)
        self.assertRaises(ValueError, rf.manifest_hours, m.drop(index=4))
        m.loc[4, "split"] = "train"
        self.assertRaises(ValueError, rf.manifest_hours, m)

    def test_levels(self):
        y = np.array([9., 35.4, 55.4, 125.4, 225.4])
        q = rf.scores(y, np.nextafter(y, np.inf))
        self.assertEqual(q["accuracy"], 0)
        self.assertEqual(q["within_one_level_accuracy"], 1)
        np.testing.assert_array_equal(q["confusion_matrix"], np.eye(6, k=1))
        self.assertEqual(rf.scores(self.f.y_true, self.f.y_pred)["rmse"], 1)

    def test_windows(self):
        f = rf.ordered(self.f.drop(index=1))
        w = rf.windows(f, "test")
        rf.reference(f, w)
        self.assertEqual(w[w.station == "A"].n_paired_hours.iloc[-1], 23)
        self.assertEqual(w[w.station == "B"].is_valid.sum(), 8)
        self.assertTrue(w.loc[~w.is_valid, "y_true_24h"].isna().all())
        self.assertRaises(ValueError, rf.windows, f.assign(split="validation"), "test")

    def test_default(self):
        with patch.object(rf, "check") as check, patch.object(rf, "load_test") as load:
            rf.main([])
            check.assert_called_once()
            load.assert_not_called()

    def test_existing(self):
        with patch.object(rf, "OUT", self.root):
            self.assertRaises(FileExistsError, rf.evaluate, self.config)

    def test_roundtrip(self):
        self.f = rf.ordered(self.f)
        def fake_plots(folder, *args):
            for i, name in enumerate(rf.PLOTS, 1):
                (folder/f"{i:02}_{name}.png").write_bytes(b"image")

        for model in self.models.values():
            model.predict_batch = Mock(return_value=pd.DataFrame(
                dict(pm25_raw=self.f.y_true-1, pm25_clip_zero=(self.f.y_true-1).clip(lower=0))))
        with patch.multiple(rf, OUT=self.root/"out", FIG=self.root/"fig", ZIP=self.root/"a.zip",
                            check=Mock(return_value=(self.models, {"models": {"S1": {}, "S2": {}}})),
                            load_test=Mock(return_value=(self.f[rf.BASE], self.models)),
                            validation=Mock(return_value=rf.ordered(self.f)), plots=fake_plots), \
                patch.object(rf.inference, "load_predictor", side_effect=AssertionError):
            rf.evaluate(self.config)
            rf.main(["--mode", "verify"])
            for model in self.models.values():
                model.predict_batch.assert_called_once()
            m = json.loads((rf.OUT/"final_test_metrics.json").read_bytes())
            self.assertEqual(m["project_success_status"], "pending")
            self.assertEqual(m["scenarios"]["S1"]["clipped_count"], 12)
            name = rf.filenames(self.config)[0]
            self.assertEqual(list(rf.read_csv(rf.OUT/name)), rf.BASE+["y_pred"])
            (rf.OUT/name).write_bytes(b"bad")
            self.assertRaises(ValueError, rf.verify, self.config)
            self.assertRaises(ValueError, rf.verify_zip, rf.OUT, rf.ZIP, rf.filenames(self.config))
