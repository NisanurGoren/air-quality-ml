"""Model seçim kaydına bağlı, saatlik XGBoost tahmin arayüzü."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype
from sklearn.pipeline import Pipeline

from ...data.audit_data import STATIONS
from ...features.fold_preprocessor import WIND_DIR_MAP
from ...features.impute_predictors import WIND_MISSING
from .data_integration import _FEATURES
from .evaluation import ClassPolicy, pm25_to_levels
from .prediction_policy import apply_prediction_policy
from .run_final_test import DEFAULT_SELECTION, _checked_bytes, _decode_json, _read_selected_model


# Model değişikliği yeni bir güvenilir seçim kaydının açıkça sabitlenmesini gerektirir.
_SELECTION_SHA256 = "7f128bc135094899360ef09f3eec3d1b4333dd1355bcff88e2fe97ec6e0ec244"
_CLASS_POLICY: ClassPolicy = "shared_upper_inclusive"
_CALENDAR = ("month", "hour", "dayofweek", "is_weekend", "hour_sin", "hour_cos", "month_sin", "month_cos")
_WIND_MISSING_TOKENS = ("", "NA", WIND_MISSING)


class HourlyPrediction(TypedDict):
    """Tek bir gözlemin Streamlit ve JSON için kullanılabilir alanları."""

    scenario: str
    run_id: str
    pm25_raw: float
    pm25_clip_zero: float
    air_quality_level: int
    unit: str
    time_scale: str
    prediction_policy: str
    class_policy: ClassPolicy
    class_policy_provisional: bool


def required_features(scenario: str) -> tuple[str, ...]:
    """Senaryo için v5 sözleşmesindeki sıralı ham sütunları döndürür."""
    if not isinstance(scenario, str) or scenario not in _FEATURES:
        raise ValueError("Geçersiz senaryo. S1 veya S2 seçin.")
    return _FEATURES[scenario]


def _validate_columns(columns, expected):
    missing = [name for name in expected if name not in columns]
    extra = [str(name) for name in columns if name not in expected]
    problems = []
    if missing:
        problems.append(f"Eksik sütunlar: {', '.join(missing)}")
    if extra:
        problems.append(f"Beklenmeyen sütunlar: {', '.join(extra)}")
    if problems:
        raise ValueError(". ".join(problems) + ".")


def _numeric_column(column: pd.Series) -> pd.Series:
    if column.dtype.kind not in "iuf":
        # Bir satırdaki None veya object türündeki gerçek sayılar da geçerli olabilir.
        kind = infer_dtype(column.astype(object), skipna=True)
        if kind not in ("integer", "floating", "mixed-integer-float", "empty"):
            raise ValueError(f"{column.name}: sayısal değer veya izin verilen eksik değer bekleniyor.")
        column = pd.to_numeric(column, errors="raise")
    if column.dtype.kind in "iu" and column.isna().any():
        # Nullable tamsayı sütunları, öğrenilmiş kesirli medyanları kabul etmelidir.
        column = column.astype(float)
    if np.isinf(column.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(f"{column.name}: sonsuz değer kullanılamaz.")
    return column


def _validate_frame(frame: pd.DataFrame, names: tuple[str, ...]) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Toplu tahmin girdisi pandas.DataFrame olmalı.")
    if not frame.columns.is_unique:
        raise ValueError("Yinelenen sütun adları kullanılamaz.")
    _validate_columns(frame.columns, names)
    if tuple(frame.columns) != names:
        raise ValueError("Ham özellik sırası uyuşmuyor. required_features(scenario) sırasını kullanın.")
    if len(frame) == 0:
        raise ValueError("Tahmin girdisi en az bir satır içermeli.")

    # FoldPreprocessor'a benzersiz konumlar ver. Dışarıda özgün indeks korunur.
    raw = frame.reset_index(drop=True)
    for name in ("station", "wd"):
        observed = raw[name].dropna()
        if not observed.empty and infer_dtype(observed.astype(object), skipna=True) != "string":
            raise ValueError(f"{name}: metin bekleniyor.")
    if not raw["station"].isin(STATIONS).all():
        raise ValueError(f"station: geçerli bir v5 istasyon adı gerekli. Seçenekler: {', '.join(STATIONS)}.")
    wind = raw["wd"]
    wind_missing = wind.isna() | wind.astype("string").str.strip().isin(_WIND_MISSING_TOKENS)
    if not (wind_missing | wind.isin(WIND_DIR_MAP)).all():
        raise ValueError(f"wd: geçersiz rüzgâr yönü. Seçenekler: {', '.join(WIND_DIR_MAP)}.")

    for name in names[2:]:
        raw[name] = _numeric_column(raw[name])
    for name in _CALENDAR:
        if raw[name].isna().any():
            raise ValueError(f"{name}: takvim özelliği eksik olamaz.")
    if not raw["is_weekend"].isin([0, 1]).all():
        raise ValueError("is_weekend: 0 veya 1 olmalı.")

    for flag in (name for name in names if name.endswith("_missing")):
        if not raw[flag].isin([0, 1]).all():
            raise ValueError(f"{flag}: eksik olmayan 0 veya 1 olmalı.")
        name = flag.removesuffix("_missing")
        missing = wind_missing if name == "wd" else raw[name].isna()
        if not raw[flag].eq(missing).all():
            raise ValueError(f"{flag}: {name} sütununun eksiklik durumuyla uyuşmuyor.")
    return raw


@dataclass(frozen=True)
class XGBoostPredictor:
    """Doğrulanmış bir Pipeline'ı tekil ve toplu saatlik tahminlerde kullanır."""

    scenario: str
    run_id: str
    feature_names: tuple[str, ...]
    _pipeline: Pipeline = field(repr=False, compare=False)

    def predict_batch(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Ham sözleşmeyi doğrular ve girdi sırası ile indeksini koruyarak tahmin döndürür."""
        raw_input = _validate_frame(frame, self.feature_names)
        raw = apply_prediction_policy(self._pipeline.predict(raw_input), policy="raw")
        clipped = apply_prediction_policy(raw, policy="clip_zero")
        return pd.DataFrame({
            "scenario": self.scenario,
            "run_id": self.run_id,
            "pm25_raw": raw.astype(float),
            "pm25_clip_zero": clipped.astype(float),
            "air_quality_level": pm25_to_levels(clipped, class_policy=_CLASS_POLICY),
            "unit": "µg/m³",
            "time_scale": "hourly",
            "prediction_policy": "clip_zero",
            "class_policy": _CLASS_POLICY,
            "class_policy_provisional": True,
        }, index=frame.index)

    def predict_one(self, row: Mapping[str, object]) -> HourlyPrediction:
        """Sütun sırasından bağımsız bir anahtar-değer girdisinden tek tahmin döndürür."""
        if not isinstance(row, Mapping):
            raise TypeError("Tekil tahmin girdisi özellik adı ve değer eşlemesi olmalı.")
        _validate_columns(row.keys(), self.feature_names)
        frame = pd.DataFrame([[row[name] for name in self.feature_names]], columns=self.feature_names)
        return cast(HourlyPrediction, self.predict_batch(frame).to_dict("records")[0])


def load_predictor(scenario: str, *, repository_root: str | Path = ".") -> XGBoostPredictor:
    """Güvenilir proje kökündeki seçili S1 veya S2 Pipeline'ını doğrular ve yükler."""
    names = required_features(scenario)
    root = Path(repository_root).resolve()
    path = (root / DEFAULT_SELECTION).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Model seçim kaydı güvenilir proje kökü içinde olmalı.")
    content = _checked_bytes(path, _SELECTION_SHA256, "Model seçim kaydı")
    selection = _decode_json(content, "Model seçim kaydı")
    entry = selection["scenarios"][scenario]
    model, metadata, _ = _read_selected_model(root, scenario, selection, entry)
    return XGBoostPredictor(scenario, metadata["run_id"], names, model)
