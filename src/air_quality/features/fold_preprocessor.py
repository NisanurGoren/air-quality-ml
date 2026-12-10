"""Ortak sızıntısız ön işleme, kırpma ve gerçek 24 saatlik pencere değerlendirme modülü.

`air_quality.features.impute_predictors` sözleşmesiyle (`NUMERIC_PREDICTORS`,
`MISSING_INDICATORS`, `WIND_MISSING`) tam uyumlu çalışır; `sklearn.base.clone()`,
`joblib.dump`/`joblib.load` ve `get_feature_names_out()` standartlarını sağlar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

try:
    from air_quality.features.impute_predictors import (
        MISSING_INDICATORS,
        NUMERIC_PREDICTORS,
        WIND_MISSING,
    )
except ImportError:
    NUMERIC_PREDICTORS = ("PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM")
    MISSING_INDICATORS = tuple(f"{c}_missing" for c in NUMERIC_PREDICTORS)
    WIND_MISSING = "__MISSING__"

DEFAULT_DECIMALS = 2

WIND_DIR_MAP = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}


def clip_predictions(y_pred) -> np.ndarray:
    """Negatif PM2.5 tahminlerini fiziksel alt sınır olan 0.0 değerine kırpar."""
    return np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)


def round_metric(val: float, decimals: int = DEFAULT_DECIMALS) -> float:
    return round(float(val), decimals)


def compute_rmse(y_true, y_pred, *, clip_negatives: bool = True, decimals: int | None = None) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = clip_predictions(y_pred) if clip_negatives else np.asarray(y_pred, dtype=np.float64)
    rmse_val = float(root_mean_squared_error(y_t, y_p))
    return round_metric(rmse_val, decimals) if decimals is not None else rmse_val


def compute_meteorological_derived(df: pd.DataFrame) -> pd.DataFrame:
    """TEMP_DEWP_DIFF, RH, wind_u ve wind_v bileşenlerini tek standartla üretir."""
    out = df.copy()
    if {"TEMP", "DEWP"}.issubset(out.columns):
        temp = pd.to_numeric(out["TEMP"], errors="coerce")
        dewp = pd.to_numeric(out["DEWP"], errors="coerce")
        out["TEMP_DEWP_DIFF"] = temp - dewp
        es = 6.112 * np.exp((17.67 * temp) / (temp + 243.5))
        e = 6.112 * np.exp((17.67 * dewp) / (dewp + 243.5))
        out["RH"] = np.clip((e / es) * 100.0, 0.0, 100.0)

    if {"wd", "WSPM"}.issubset(out.columns):
        wd_clean = out["wd"].fillna(WIND_MISSING).astype(str)
        wspm = pd.to_numeric(out["WSPM"], errors="coerce").fillna(0.0)
        rad = np.deg2rad(wd_clean.map(WIND_DIR_MAP))
        out["wind_u"] = (-wspm * np.sin(rad)).fillna(0.0)
        out["wind_v"] = (-wspm * np.cos(rad)).fillna(0.0)
    return out


class FoldPreprocessor(BaseEstimator, TransformerMixin):
    """sklearn.clone(), joblib ve get_feature_names_out() uyumlu ortak ön işleme dönüştürücüsü.

    Akış sırası (tek standart):
    1. Mevcut <col>_missing göstergeleri korunur; eksikse ham gözlemden üretilir.
    2. NUMERIC_PREDICTORS yalnızca eğitim fold'undan öğrenilen istasyon/genel medyanlarla doldurulur;
       wd eksik değerleri '__MISSING__' kategorisine atanır.
    3. TEMP_DEWP_DIFF, RH, wind_u ve wind_v doldurulmuş temiz girdilerden tek aşamada hesaplanır.
    4. Kalan sayısal sütunlar (örn. S2 lag/rolling boşlukları) eğitim fold medyanlarıyla doldurulur.
    5. Kategorik sütunlar OneHotEncoder ile kodlanır ve istenirse StandardScaler uygulanır.
    """

    def __init__(self, feature_list, scale: bool = False):
        self.feature_list = feature_list
        self.scale = scale

    def _prepare_missing_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        feat_set = set(self.feature_list)
        for col in NUMERIC_PREDICTORS:
            ind_col = f"{col}_missing"
            if ind_col in feat_set:
                if ind_col in out.columns:
                    out[ind_col] = pd.to_numeric(out[ind_col], errors="coerce").fillna(0).astype(np.int8)
                elif col in out.columns:
                    out[ind_col] = pd.to_numeric(out[col], errors="coerce").isna().astype(np.int8)
        if "wd" in out.columns:
            if "wd_missing" in out.columns:
                out["wd_missing"] = pd.to_numeric(out["wd_missing"], errors="coerce").fillna(0).astype(np.int8)
            else:
                out["wd_missing"] = (
                    out["wd"].isna() | (out["wd"].astype(str).str.strip().isin({"", "NA", str(WIND_MISSING)}))
                ).astype(np.int8)
        return out

    def _impute_base_predictors(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        has_station = "station" in out.columns
        for col in self.base_num_cols_:
            vals = pd.to_numeric(out[col], errors="coerce")
            m = vals.isna()
            if m.any():
                if self.base_station_medians_ is not None and has_station:
                    rep = out.loc[m, "station"].map(self.base_station_medians_[col]).fillna(self.base_pooled_medians_[col])
                else:
                    rep = self.base_pooled_medians_[col]
                vals.loc[m] = rep
            out[col] = vals.fillna(0.0)

        if "wd" in out.columns:
            wd_s = out["wd"].astype("string")
            wd_mask = wd_s.isna() | wd_s.str.strip().isin({"", "NA"})
            out["wd"] = wd_s.mask(wd_mask, WIND_MISSING).astype(str)
        return out

    def fit(self, X: pd.DataFrame, y=None):
        feat_list = list(self.feature_list)
        tr_df = self._prepare_missing_flags(X)

        self.base_num_cols_ = [c for c in NUMERIC_PREDICTORS if c in tr_df.columns]
        if self.base_num_cols_:
            base_vals = tr_df[self.base_num_cols_].apply(pd.to_numeric, errors="coerce")
            self.base_pooled_medians_ = base_vals.median()
            self.base_station_medians_ = (
                base_vals.groupby(tr_df["station"]).median() if "station" in tr_df.columns else None
            )
        else:
            self.base_pooled_medians_ = pd.Series(dtype=np.float64)
            self.base_station_medians_ = None

        tr_df = self._impute_base_predictors(tr_df)
        tr_df = compute_meteorological_derived(tr_df)

        self.cat_cols_ = [c for c in ["station", "wd"] if c in feat_list and c in tr_df.columns]
        self.num_cols_ = [c for c in feat_list if c not in self.cat_cols_]

        num_vals = tr_df[self.num_cols_].apply(pd.to_numeric, errors="coerce")
        self.pooled_medians_ = num_vals.median()
        self.station_medians_ = (
            num_vals.groupby(tr_df["station"]).median() if "station" in tr_df.columns else None
        )

        tr_filled = num_vals.copy()
        for col in self.num_cols_:
            m = tr_filled[col].isna()
            if m.any():
                if self.station_medians_ is not None and "station" in tr_df.columns:
                    tr_filled.loc[m, col] = (
                        tr_df.loc[m, "station"].map(self.station_medians_[col]).fillna(self.pooled_medians_[col])
                    )
                else:
                    tr_filled.loc[m, col] = self.pooled_medians_[col]
            tr_filled[col] = tr_filled[col].fillna(0.0)

        if self.cat_cols_:
            tr_cat = tr_df[self.cat_cols_].fillna(WIND_MISSING).astype(str)
            self.ohe_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            tr_ohe = self.ohe_.fit_transform(tr_cat)
            ohe_cols = list(self.ohe_.get_feature_names_out(self.cat_cols_))
            X_fit = pd.concat(
                [tr_filled.reset_index(drop=True), pd.DataFrame(tr_ohe, columns=ohe_cols)],
                axis=1,
            )
        else:
            self.ohe_ = None
            X_fit = tr_filled.reset_index(drop=True)

        self.feature_names_out_ = list(X_fit.columns)
        if bool(self.scale):
            self.scaler_ = StandardScaler()
            self.scaler_.fit(X_fit)
        else:
            self.scaler_ = None

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_out_")
        df = self._prepare_missing_flags(X)
        df = self._impute_base_predictors(df)
        df = compute_meteorological_derived(df)

        num_vals = df[self.num_cols_].apply(pd.to_numeric, errors="coerce")
        for col in self.num_cols_:
            m = num_vals[col].isna()
            if m.any():
                if self.station_medians_ is not None and "station" in df.columns:
                    num_vals.loc[m, col] = (
                        df.loc[m, "station"].map(self.station_medians_[col]).fillna(self.pooled_medians_[col])
                    )
                else:
                    num_vals.loc[m, col] = self.pooled_medians_[col]
            num_vals[col] = num_vals[col].fillna(0.0)

        if self.ohe_ is not None and self.cat_cols_:
            cat_vals = df[self.cat_cols_].fillna(WIND_MISSING).astype(str)
            ohe_arr = self.ohe_.transform(cat_vals)
            ohe_cols = list(self.ohe_.get_feature_names_out(self.cat_cols_))
            out = pd.concat(
                [num_vals.reset_index(drop=True), pd.DataFrame(ohe_arr, columns=ohe_cols)],
                axis=1,
            )
        else:
            out = num_vals.reset_index(drop=True)

        out = out.reindex(columns=self.feature_names_out_, fill_value=0.0)
        if self.scaler_ is not None:
            out = pd.DataFrame(self.scaler_.transform(out), columns=self.feature_names_out_)

        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)


def compute_24h_time_window_series(
    values,
    stations,
    datetimes,
    *,
    window: str = "24h",
    min_periods: int = 18,
    clip_negatives: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Son 24 satır yerine gerçek 24 saatlik zaman penceresi (rolling('24h')) ve geçerli kapsam maskesi üretir."""
    vals = clip_predictions(values) if clip_negatives else np.asarray(values, dtype=np.float64)
    frame = pd.DataFrame({
        "station": np.asarray(stations),
        "datetime": pd.to_datetime(datetimes),
        "val": vals,
    })
    frame["_orig_pos"] = np.arange(len(frame), dtype=np.int64)
    frame = frame.sort_values(["station", "datetime", "_orig_pos"]).reset_index(drop=True)

    roll_parts = []
    for _, grp in frame.groupby("station", sort=False):
        s_indexed = pd.Series(grp["val"].to_numpy(dtype=np.float64), index=grp["datetime"])
        r = s_indexed.rolling(window=window, min_periods=min_periods).mean()
        roll_parts.append(r.to_numpy(dtype=np.float64))

    frame["roll_24h"] = np.concatenate(roll_parts) if roll_parts else np.array([], dtype=np.float64)
    frame = frame.sort_values("_orig_pos").reset_index(drop=True)

    roll_arr = frame["roll_24h"].to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(roll_arr)
    return roll_arr, valid_mask
