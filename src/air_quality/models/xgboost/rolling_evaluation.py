"""İstasyon bazında 24 saatlik PM2.5 ortalamalarının değerlendirilmesi."""

from numbers import Integral
from typing import NamedTuple

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype

from .evaluation import (
    DEFAULT_CLASS_POLICY, ClassPolicy, _station_hours, _validate_class_policy,
    evaluate_air_quality, evaluate_regression,
)
from .prediction_policy import PredictionPolicy


class RollingEvaluation(NamedTuple):
    """24 saatlik ortalamalar, kapsama sayıları ve performans sonuçları."""

    windows: pd.DataFrame
    total_observations: int
    valid_windows: int
    regression_metrics: dict[str, float | None] | None
    air_quality_metrics: dict | None
    air_quality_error: str | None
    min_periods: int = 24
    class_policy: ClassPolicy = DEFAULT_CLASS_POLICY
    prediction_policy: PredictionPolicy = "raw"

    @property
    def coverage_ratio(self) -> float:
        return self.valid_windows / self.total_observations if self.total_observations else 0.0


def _validate_min_periods(min_periods: int) -> None:
    if isinstance(min_periods, bool) or not isinstance(min_periods, Integral) or not 1 <= min_periods <= 24:
        raise ValueError("min_periods 1 ile 24 arasında bir tam sayı olmalı.")


def _coverage_policy(min_periods: int) -> str:
    return f"{min_periods}_paired_hours_within_same_split"


def _measurements(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} boş olmayan tek boyutlu bir dizi olmalı.")
    if infer_dtype(array, skipna=True) not in {"integer", "floating", "mixed-integer-float", "empty"}:
        raise ValueError(f"{name} sayısal ölçümler veya eksik değerler içermeli.")
    numbers = np.asarray(pd.to_numeric(array), dtype=float)
    if np.isinf(numbers).any():
        raise ValueError(f"{name} sonsuz değer içeremez.")
    return numbers


def _evaluation_split(metadata: pd.DataFrame, split: str | None) -> str:
    allowed = ("train", "validation", "test")
    if "split" in metadata:
        labels = metadata["split"]
        if not labels.isin(allowed).all() or labels.nunique() != 1:
            raise ValueError("Metadata tek ve geçerli bir split içermeli.")
        recorded = labels.iloc[0]
        if split is not None and split != recorded:
            raise ValueError("Belirtilen split metadata ile eşleşmiyor.")
        return recorded
    if split not in allowed:
        raise ValueError("Metadata split sütunu içermiyorsa tek bir geçerli split belirtilmeli.")
    return split


def compute_rolling_averages(
    metadata: pd.DataFrame,
    y_true,
    y_pred,
    *,
    time_column: str = "datetime",
    split: str | None = None,
    min_periods: int = 24,
    prediction_policy: PredictionPolicy = "raw",
) -> pd.DataFrame:
    """Her istasyonun gözlem saatlerinde sağa hizalı 24 saatlik ortalamalar üretir.

    Metadata ve iki değer dizisi aynı satır sırasında olmalıdır. İndeks
    etiketleri kullanılmaz. Metadata, saat dilimsiz tam saatler içeren
    zaman sütununu ve benzersiz istasyon-saat anahtarlarını sağlamalıdır.
    Bir çağrı tek bir bölümü kapsar. Metadata `split` sütunu içermiyorsa
    çağıran önceden ayırdığı bölümün adını açıkça vermelidir.

    Pencere (t-24 saat, t] aralığıdır. Geçerli pencere en az min_periods
    eşleşmiş saat gerektirir. clip_zero, tahmini ortalamadan önce kırpar.
    Eksik çiftler
    sayılmaz. Sonuç istasyon ve zamana göre sıralıdır, `datetime` sütunu
    girişte bulunan saatleri taşır ve `is_valid` pencere uygunluğunu belirtir.
    Geçersiz pencerelerin ortalamaları eksik bırakılır.
    """
    _validate_min_periods(min_periods)
    if prediction_policy not in ("raw", "clip_zero"):
        raise ValueError("Tahmin politikası 'raw' veya 'clip_zero' olmalı.")
    actual = _measurements(y_true, "y_true")
    predicted = _measurements(y_pred, "y_pred")
    if prediction_policy == "clip_zero":
        predicted = np.clip(predicted, 0, None)
    if not len(metadata) == len(actual) == len(predicted):
        raise ValueError("Metadata, y_true ve y_pred aynı sayıda satır içermeli.")
    stations, hours = _station_hours(metadata, time_column)
    partition = _evaluation_split(metadata, split)
    paired = ~np.isnan(actual) & ~np.isnan(predicted)
    frame = pd.DataFrame({
        "station": stations,
        "datetime": hours,
        "split": partition,
        "y_true_24h": np.where(paired, actual, np.nan),
        "y_pred_24h": np.where(paired, predicted, np.nan),
    }).sort_values(["station", "datetime"])

    windows = []
    value_columns = ["y_true_24h", "y_pred_24h"]
    for _, group in frame.groupby("station", sort=False):
        group = group.set_index("datetime")
        rolling = group[value_columns].rolling("24h", min_periods=1, closed="right")
        counts = rolling.count()["y_true_24h"].astype(int)
        valid = counts.ge(min_periods)
        means = rolling.mean().where(valid, axis=0)
        windows.append(group[["station", "split"]].assign(
            n_paired_hours=counts,
            is_valid=valid,
            y_true_24h=means["y_true_24h"],
            y_pred_24h=means["y_pred_24h"],
        ).reset_index())
    return pd.concat(windows, ignore_index=True)


def evaluate_rolling_averages(
    metadata: pd.DataFrame,
    y_true,
    y_pred,
    *,
    time_column: str = "datetime",
    split: str | None = None,
    min_periods: int = 24,
    prediction_policy: PredictionPolicy = "raw",
    class_policy: ClassPolicy = DEFAULT_CLASS_POLICY,
) -> RollingEvaluation:
    """Geçerli 24 saatlik ortalamalardan regresyon ve seviye metrikleri üretir.

    Geçerli pencere yoksa iki metrik sözlüğü de `None` olur. Negatif bir
    ortalama varsa ham değerlerle regresyon hesaplanır ve seviye dönüşümünün
    engellendiği `air_quality_error` içinde açıklanır. 24 saatlik PM2.5
    konsantrasyon seviyeleri resmi günlük AQI olarak yorumlanmamalıdır.
    """
    _validate_class_policy(class_policy)
    windows = compute_rolling_averages(
        metadata, y_true, y_pred, time_column=time_column, split=split,
        min_periods=min_periods, prediction_policy=prediction_policy,
    )
    policies = (int(min_periods), class_policy, prediction_policy)
    valid = windows.loc[windows["is_valid"]]
    if valid.empty:
        return RollingEvaluation(windows, len(windows), 0, None, None, None, *policies)

    actual = valid["y_true_24h"].to_numpy()
    predicted = valid["y_pred_24h"].to_numpy()
    regression = evaluate_regression(actual, predicted)
    if (actual < 0).any() or (predicted < 0).any():
        return RollingEvaluation(
            windows, len(windows), len(valid), regression, None,
            "Negatif 24 saatlik PM2.5 ortalaması nedeniyle seviye metrikleri hesaplanamadı.",
            *policies,
        )
    quality = evaluate_air_quality(actual, predicted, class_policy=class_policy)
    return RollingEvaluation(windows, len(windows), len(valid), regression, quality, None, *policies)
