"""Saatlik PM2.5 tahminleri için XGBoost performans değerlendirmesi."""

from math import sqrt
from typing import Literal
from warnings import catch_warnings, filterwarnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)


_LEVELS = (0, 1, 2, 3, 4, 5)
_LEVEL_STARTS = (9.1, 35.5, 55.5, 125.5, 225.5)
_LEVEL_UPPER_BOUNDS = (9.0, 35.4, 55.4, 125.4, 225.4)
ClassPolicy = Literal["truncate_to_one_decimal", "shared_upper_inclusive"]
DEFAULT_CLASS_POLICY: ClassPolicy = "truncate_to_one_decimal"
CLASS_POLICIES = (DEFAULT_CLASS_POLICY, "shared_upper_inclusive")


def _validate_class_policy(class_policy: ClassPolicy) -> None:
    if not isinstance(class_policy, str) or class_policy not in CLASS_POLICIES:
        raise ValueError(f"Geçersiz sınıf politikası. Seçenekler: {', '.join(CLASS_POLICIES)}.")


def _numeric_vector(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} boş olmayan tek boyutlu bir dizi olmalı.")
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} yalnızca sonlu gerçek sayılar içermeli.")
    return array


def _paired_values(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    actual = _numeric_vector(y_true, "y_true")
    predicted = _numeric_vector(y_pred, "y_pred")
    if len(actual) != len(predicted):
        raise ValueError("y_true ve y_pred aynı sayıda satır içermeli.")
    return actual, predicted


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    mse = float(mean_squared_error(actual, predicted))
    return {
        "rmse": sqrt(mse),
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": mse,
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
    }


def evaluate_regression(y_true, y_pred) -> dict[str, float | None]:
    """Ham tahminlerle RMSE, MAE, MSE ve R² hesaplar.

    Tek gözlemde R² tanımsızdır ve `None` döner.
    """
    return _regression_metrics(*_paired_values(y_true, y_pred))


def pm25_to_levels(values, *, class_policy: ClassPolicy = DEFAULT_CLASS_POLICY) -> np.ndarray:
    """Saatlik PM2.5 değerlerini ön rapordaki 0–5 seviyelerine dönüştürür.

    Varsayılan politika, negatif olmayan değerleri bir ondalık basamağa
    doğru kesmektir. Örneğin 9.05, 9.0 seviyesinde kalır. Sınıf alt sınırları
    zaten bir ondalıklı olduğundan doğrudan karşılaştırma aynı sonucu verir
    ve kayan noktalı çarpım kaynaklı sınır hatalarını önler.
    shared_upper_inclusive, notebook gibi float64 üst eşikleriyle
    np.digitize(right=True) kullanır. Float32 girdilerde var olan temsil
    farkı korunur. Negatif değerler hata oluşturur. Saatlik seviyeler resmi günlük AQI
    olarak yorumlanmamalıdır.
    """
    _validate_class_policy(class_policy)
    concentration = _numeric_vector(values, "PM2.5")
    if (concentration < 0).any():
        raise ValueError("Hava kalitesi seviyesine negatif PM2.5 değeri dönüştürülemez.")
    if class_policy == "shared_upper_inclusive":
        return np.digitize(concentration, _LEVEL_UPPER_BOUNDS, right=True)
    # Korunan kayan nokta çözünürlüğünde tablodaki tam eşikleri temsil et.
    thresholds = np.asarray(
        _LEVEL_STARTS, dtype=np.result_type(concentration.dtype, np.float32)
    )
    return np.searchsorted(thresholds, concentration, side="right")


def evaluate_air_quality(y_true, y_pred, *, class_policy: ClassPolicy = DEFAULT_CLASS_POLICY) -> dict:
    """PM2.5 değerlerinden türetilen saatlik seviyeleri karşılaştırır.

    Sınıf sırası daima 0–5'tir. Tanımsız precision, recall ve F1 sıfır
    olarak raporlanır. Makro F1 altı sınıfı da içerir. Ağırlıklı F1 sınıf
    desteklerine göre hesaplanır. ±1 doğruluğu en fazla bir seviye sapma
    gösteren gözlemlerin oranıdır.
    """
    actual, predicted = _paired_values(y_true, y_pred)
    true_levels = pm25_to_levels(actual, class_policy=class_policy)
    predicted_levels = pm25_to_levels(predicted, class_policy=class_policy)
    precision, recall, f1, support = precision_recall_fscore_support(
        true_levels, predicted_levels, labels=_LEVELS, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(true_levels, predicted_levels)),
        "per_class": {
            level: {
                "precision": float(precision[level]),
                "recall": float(recall[level]),
                "f1": float(f1[level]),
                "support": int(support[level]),
            }
            for level in _LEVELS
        },
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "confusion_matrix": confusion_matrix(true_levels, predicted_levels, labels=_LEVELS),
        "within_one_level_accuracy": float(np.mean(np.abs(true_levels - predicted_levels) <= 1)),
    }


def evaluate_by_station_and_hour(
    metadata: pd.DataFrame, y_true, y_pred, *, time_column: str = "datetime"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """İstasyon ve günün saati bazında gözlem sayıları ile regresyon metriklerini döndürür.

    Metadata, y_true ve y_pred aynı satır sırasında olmalıdır. Pandas indeks
    etiketleri üzerinden hizalama yapılmaz. Metadata boş olmayan metin
    `station` anahtarı ve saat dilimsiz tam saat damgası içermelidir.
    `time_column` ile `timestamp` gibi bir sütun adı seçilebilir.
    Saat tablosu 0–23 aralığını kapsar. Gözlemsiz saatlerde sayı sıfır,
    metrikler eksiktir. Tek gözlemli gruplarda R² eksik bırakılır.
    """
    actual, predicted = _paired_values(y_true, y_pred)
    if len(metadata) != len(actual):
        raise ValueError("Metadata, y_true ve y_pred aynı sayıda satır içermeli.")
    stations, hours = _station_hours(metadata, time_column)

    frame = pd.DataFrame({
        "station": stations,
        "hour": hours.hour,
        "y_true": actual,
        "y_pred": predicted,
    })
    by_station = _group_metrics(frame, "station")
    by_hour = _group_metrics(frame, "hour").reindex(range(24))
    by_hour["n_samples"] = by_hour["n_samples"].fillna(0).astype(int)
    return by_station, by_hour


def _station_hours(
    metadata: pd.DataFrame, time_column: str
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    if not metadata.columns.is_unique or not {"station", time_column} <= set(metadata.columns):
        raise ValueError(f"Metadata benzersiz 'station' ve {time_column!r} sütunları içermeli.")
    stations = metadata["station"]
    if not stations.map(lambda station: isinstance(station, str) and bool(station.strip())).all():
        raise ValueError("Metadata boş olmayan station anahtarları içermeli.")
    try:
        with catch_warnings():
            filterwarnings(
                "error",
                message="In a future version of pandas, parsing datetimes with mixed time zones",
                category=FutureWarning,
            )
            hours = pd.DatetimeIndex(pd.to_datetime(metadata[time_column], format="ISO8601"))
    except (TypeError, ValueError, FutureWarning) as error:
        raise ValueError("Metadata geçerli saat damgaları içermeli.") from error
    if hours.hasnans or hours.tz is not None or not (hours == hours.floor("h")).all():
        raise ValueError("Metadata eksiksiz ve saat dilimsiz tam saat damgaları içermeli.")
    if pd.MultiIndex.from_arrays([stations, hours]).has_duplicates:
        raise ValueError("Metadata yinelenen istasyon-saat anahtarları içeriyor.")
    return stations.to_numpy(), hours


def _group_metrics(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    records = [
        {
            column: key,
            "n_samples": len(group),
            **_regression_metrics(group["y_true"].to_numpy(), group["y_pred"].to_numpy()),
        }
        for key, group in frame.groupby(column, sort=True)
    ]
    return pd.DataFrame.from_records(records, index=column).astype({"r2": float})
