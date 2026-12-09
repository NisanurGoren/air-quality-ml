"""Ortak v5 ham veri sözleşmesinin Gradient Boosting bağlantısı."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted


DATA_VERSION = "air_quality_s1_s2_v5_unimputed_pretransform_contract"
WIND_DIRECTIONS = dict(zip(
    ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
     "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"],
    np.arange(16) * 22.5,
))


def load_split(directory, scenario, split):
    """Yalnızca train/validation okur; X/y/keys birlikte zamana sıralanır."""
    if scenario not in ("S1", "S2") or split not in ("train", "validation"):
        raise ValueError("Yalnızca S1/S2 ve train/validation desteklenir.")
    root = Path(directory)
    contract = json.loads((root / "tuning_contract_manifest.json").read_text(encoding="utf-8-sig"))
    if contract["data_version"] != DATA_VERSION:
        raise ValueError("Beklenmeyen veri sürümü.")
    if contract["negative_prediction_policy"] != "np.clip(y_pred, 0.0, None)":
        raise ValueError("Negatif tahmin politikası uyuşmuyor.")
    tag = "val" if split == "validation" else "train"
    features = contract[f"{scenario.lower()}_pretransform_feature_order"]
    digest = hashlib.sha256(json.dumps(features, ensure_ascii=False).encode()).hexdigest()
    if digest != contract[f"{scenario.lower()}_feature_order_sha256"]:
        raise ValueError("Özellik sırası özeti uyuşmuyor.")
    X = pd.read_parquet(root / f"{scenario}_X_{tag}_raw_pretransform.parquet")
    y = pd.read_parquet(root / f"y_{tag}.parquet")
    keys = pd.read_parquet(root / f"keys_{tag}.parquet")
    context = pd.read_parquet(root / f"S2_full_context_{tag}_pretransform.parquet")
    if not len(X) == len(y) == len(keys) == len(context) == contract["row_counts"][split]:
        raise ValueError("Satır sayıları uyuşmuyor.")
    if X.columns.tolist() != features or y.columns.tolist() != ["PM2.5"]:
        raise ValueError("Özellik/hedef sütunları uyuşmuyor.")
    pd.testing.assert_frame_equal(X, context[features])
    pd.testing.assert_frame_equal(keys[["station", "datetime"]], context[["station", "datetime"]])
    if not np.array_equal(y["PM2.5"], context["PM2.5"]):
        raise ValueError("Hedef satır eşleşmesi hatalı.")
    if not np.isfinite(y["PM2.5"]).all() or not (context["target_observed"] == 1).all():
        raise ValueError("Gözlenmeyen veya geçersiz hedef.")
    keys = keys.copy()
    keys["datetime"] = pd.to_datetime(keys["datetime"], errors="raise")
    if keys[["station", "datetime", "split", "time_group"]].isna().any().any():
        raise ValueError("Eksik satır anahtarı.")
    if keys.duplicated(["station", "datetime"]).any():
        raise ValueError("Tekrarlı satır anahtarı.")
    if not np.array_equal(keys["row_idx"], np.arange(len(keys))):
        raise ValueError("row_idx eşleşmesi hatalı.")
    manifest = pd.read_csv(root / "split_manifest.csv")
    manifest["datetime"] = pd.to_datetime(manifest["datetime"])
    if manifest["datetime"].duplicated().any():
        raise ValueError("Manifestte tekrarlı saat.")
    hours = manifest.sort_values("datetime")
    ranks = hours["split"].map({"train": 0, "validation": 1, "test": 2})
    if ranks.isna().any() or not ranks.is_monotonic_increasing or set(ranks) != {0, 1, 2}:
        raise ValueError("Manifest kronolojik değil.")
    assigned = keys["datetime"].map(manifest.set_index("datetime")["split"])
    if not (assigned == split).all() or not (keys["split"] == split).all():
        raise ValueError("Bölme ataması uyuşmuyor.")
    if not (keys["time_group"] == keys["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")).all():
        raise ValueError("time_group uyuşmuyor.")
    order = keys.sort_values(["datetime", "station"]).index.to_numpy()
    return (X.iloc[order].reset_index(drop=True),
            y["PM2.5"].iloc[order].to_numpy(),
            keys.iloc[order].reset_index(drop=True), contract)


class FoldPreprocessor(TransformerMixin, BaseEstimator):
    """Ortak notebook fit_transform_fold mantığının fit/transform uyarlaması.

    Medyanlar ve OHE yalnızca fit girdisinden öğrenilir. Fiziksel özellikler
    doldurulmuş güncel ölçümlerden tekrar hesaplanır. Ham geçmiş özellikleri
    değiştirilmez, boşlukları fold eğitim medyanlarıyla doldurulur.
    Ağaç modeli için ölçekleme uygulanmaz.
    """

    def __init__(self, feature_list, numeric_predictors):
        self.feature_list = feature_list
        self.numeric_predictors = numeric_predictors

    def _input(self, X):
        if not isinstance(X, pd.DataFrame) or X.columns.tolist() != list(self.feature_list):
            raise ValueError("Girdi özellik sırası sözleşmeyle aynı olmalı.")
        return X.copy()

    @staticmethod
    def _fill(frame, columns, station_medians, pooled_medians):
        for column in columns:
            frame[column] = frame[column].fillna(
                frame["station"].map(station_medians[column])
            ).fillna(pooled_medians[column])
        return frame

    def _base(self, X):
        frame = self._input(X)
        for column in self.numeric_predictors:
            indicator = f"{column}_missing"
            if indicator in frame:
                frame[indicator] = frame[column].isna().astype(np.int8)
        frame["wd_missing"] = (frame["wd"].isna() | frame["wd"].eq("__MISSING__")).astype(np.int8)
        frame = self._fill(frame, self.numeric_predictors, self.station_medians_, self.pooled_medians_)
        frame["wd"] = frame["wd"].fillna("__MISSING__").astype(str)
        frame["TEMP_DEWP_DIFF"] = frame["TEMP"] - frame["DEWP"]
        es = 6.112 * np.exp(17.67 * frame["TEMP"] / (frame["TEMP"] + 243.5))
        e = 6.112 * np.exp(17.67 * frame["DEWP"] / (frame["DEWP"] + 243.5))
        frame["RH"] = np.clip(e / es * 100.0, 0.0, 100.0)
        rad = np.deg2rad(frame["wd"].map(WIND_DIRECTIONS))
        frame["wind_u"] = (-frame["WSPM"] * np.sin(rad)).fillna(0.0)
        frame["wind_v"] = (-frame["WSPM"] * np.cos(rad)).fillna(0.0)
        return frame

    def fit(self, X, y=None):
        frame = self._input(X)
        columns = list(self.numeric_predictors)
        self.station_medians_ = frame.groupby("station")[columns].median()
        self.pooled_medians_ = frame[columns].median()
        if self.pooled_medians_.isna().any():
            raise ValueError("Fold eğitiminde tümü eksik sayısal ölçüm var.")
        frame = self._base(X)
        self.numeric_columns_ = [c for c in self.feature_list if c not in ("station", "wd")]
        self.extra_station_medians_ = frame.groupby("station")[self.numeric_columns_].median()
        self.extra_pooled_medians_ = frame[self.numeric_columns_].median()
        if self.extra_pooled_medians_.isna().any():
            raise ValueError("Fold eğitiminde tümü eksik özellik var; veri protokolünü kontrol edin.")
        self.encoder_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.encoder_.fit(frame[["station", "wd"]].astype(str))
        return self

    def transform(self, X):
        check_is_fitted(self, "encoder_")
        frame = self._base(X)
        frame = self._fill(frame, self.numeric_columns_, self.extra_station_medians_, self.extra_pooled_medians_)
        encoded = self.encoder_.transform(frame[["station", "wd"]].astype(str))
        result = np.column_stack([frame[self.numeric_columns_].to_numpy(dtype=float), encoded])
        if not np.isfinite(result).all():
            raise ValueError("Ön işleme çıktısında sonlu olmayan değer var.")
        return result
