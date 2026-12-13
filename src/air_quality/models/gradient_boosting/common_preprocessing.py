"""PR #11 ortak ön işlemesinin Gradient Boosting için uyarlaması.

Kaynak: notebook, commit 3a1fac5ca5b65a0780bf934e8da36b54c019d754.
__init__ parametreleri sklearn.clone uyumluluğu için değiştirilmeden saklanır.
Eski data_integration.FoldPreprocessor eski model dosyaları için korunur.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PREPROCESSING_VERSION = "shared_pr11_3a1fac5_gb_v1"
PREPROCESSING_SOURCE_COMMIT = "3a1fac5ca5b65a0780bf934e8da36b54c019d754"
DEFAULT_DECIMALS = 2
NUMERIC_PREDICTORS = (
    "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM",
)
WIND_MISSING = "__MISSING__"

class CommonFoldPreprocessor(BaseEstimator, TransformerMixin):
  WIND_DIR_MAP = {
      "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
      "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
      "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
      "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
  }

  def __init__(self, feature_list, scale=False, decimals=DEFAULT_DECIMALS):
    self.feature_list = feature_list
    self.scale = scale
    self.decimals = decimals

  def _compute_derived(self, df):
    out = df.copy()
    for col in NUMERIC_PREDICTORS:
      ind_col = f"{col}_missing"
      if ind_col in self.feature_list:
        out[ind_col] = pd.to_numeric(out[col], errors="coerce").isna().astype(np.int8)

    if "wd" in out.columns:
      out["wd_missing"] = (
          out["wd"].isna() | (out["wd"].astype(str) == str(WIND_MISSING))
      ).astype(np.int8)

    if "TEMP_DEWP_DIFF" in self.feature_list and {"TEMP", "DEWP"}.issubset(out.columns):
      out["TEMP_DEWP_DIFF"] = out["TEMP"] - out["DEWP"]

    if "RH" in self.feature_list and {"TEMP", "DEWP"}.issubset(out.columns):
      es = 6.112 * np.exp((17.67 * out["TEMP"]) / (out["TEMP"] + 243.5))
      e = 6.112 * np.exp((17.67 * out["DEWP"]) / (out["DEWP"] + 243.5))
      out["RH"] = np.clip((e / es) * 100.0, 0.0, 100.0)

    if (
        ("wind_u" in self.feature_list or "wind_v" in self.feature_list)
        and {"wd", "WSPM"}.issubset(out.columns)
    ):
      wd_clean = out["wd"].fillna(WIND_MISSING).astype(str)
      rad = np.deg2rad(wd_clean.map(self.WIND_DIR_MAP))
      out["wind_u"] = (-out["WSPM"] * np.sin(rad)).fillna(0.0)
      out["wind_v"] = (-out["WSPM"] * np.cos(rad)).fillna(0.0)

    return out

  def fit(self, X, y=None):
    tr_df = self._compute_derived(X)
    self.cat_cols_ = [c for c in ["station", "wd"] if c in self.feature_list and c in tr_df.columns]
    self.num_cols_ = [c for c in self.feature_list if c not in self.cat_cols_]

    num_vals = tr_df[self.num_cols_].apply(pd.to_numeric, errors="coerce")
    self.pooled_medians_ = num_vals.median()
    if "station" in tr_df.columns:
      self.station_medians_ = num_vals.groupby(tr_df["station"]).median()
    else:
      self.station_medians_ = None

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
    if self.scale:
      self.scaler_ = StandardScaler()
      self.scaler_.fit(X_fit)
    else:
      self.scaler_ = None

    return self

  def transform(self, X):
    df = self._compute_derived(X)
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
