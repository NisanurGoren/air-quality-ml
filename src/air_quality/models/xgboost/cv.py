"""XGBoost için saat bazında çapraz doğrulama indeksleri."""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def _read_hours(frame: pd.DataFrame, column: str, source: str) -> pd.DatetimeIndex:
    if not frame.columns.is_unique or column not in frame.columns:
        raise ValueError(f"{source} benzersiz sütun adları ve {column!r} sütunu içermeli.")
    if "split" in frame.columns and not frame["split"].isin(["train"]).all():
        raise ValueError(f"{source} yalnızca 'train' bölümüne ait kayıtları içermeli.")
    try:
        hours = pd.DatetimeIndex(pd.to_datetime(frame[column], format="ISO8601"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{source} geçerli saat damgaları içermeli.") from error
    if hours.hasnans or hours.tz is not None or not (hours == hours.floor("h")).all():
        raise ValueError(f"{source} eksiksiz ve saat dilimsiz tam saat damgaları içermeli.")
    return hours


def build_time_series_cv(
    metadata: pd.DataFrame,
    train_manifest: pd.DataFrame,
    *,
    n_splits: int = 5,
    time_column: str = "datetime",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Dış eğitim bölümündeki satırlar için kronolojik CV indeksleri döndürür.

    Metadata, model girdileriyle aynı satır sırasında olmalı ve boş olmayan
    metin değerli `station` ile `time_column` sütunlarını içermelidir.
    Manifesto, gözlemi kalmayan saatler dahil dış eğitim döneminin her tam
    saatini bir kez içermelidir. İki tabloda da saat damgaları saat dilimsiz
    olmalı, varsa `split` sütununun tüm değerleri 'train' olmalıdır.

    Katlar manifesto saatlerinden hesaplanır. Çıktılar DataFrame indeks
    etiketleri yerine sıfır tabanlı özgün satır konumlarıdır ve doğrudan
    RandomizedSearchCV'nin `cv` parametresine verilebilir.

    Bu indeksler tek başına ön işleme kaynaklı veri sızıntısını engellemez.
    RandomizedSearchCV kullanılırken öğrenilen ön işleme adımları her CV
    katının eğitim verisiyle yeniden fit edilmelidir.
    """
    row_hours = _read_hours(metadata, time_column, "Metadata")
    hours = _read_hours(train_manifest, time_column, "Eğitim manifestosu").sort_values()
    if "station" not in metadata.columns or not metadata["station"].map(
        lambda station: isinstance(station, str) and bool(station.strip())
    ).all():
        raise ValueError("Metadata boş olmayan station anahtarları içermeli.")
    if pd.MultiIndex.from_arrays([metadata["station"], row_hours]).has_duplicates:
        raise ValueError("Metadata yinelenen istasyon-saat anahtarları içeriyor.")
    if not hours.is_unique:
        raise ValueError("Eğitim manifestosu her saati yalnızca bir kez içermeli.")

    splitter = TimeSeriesSplit(n_splits=n_splits)
    if len(hours) <= n_splits:
        raise ValueError(f"{n_splits} CV katı için en az {n_splits + 1} eğitim saati gerekir.")
    if not (np.diff(hours.to_numpy()) == np.timedelta64(1, "h")).all():
        raise ValueError("Eğitim manifestosundaki saatler kesintisiz olmalı.")
    row_hour_positions = hours.get_indexer(row_hours)
    if (row_hour_positions < 0).any():
        raise ValueError("Metadata eğitim manifestosu dışında kalan saatler içeriyor.")

    folds = []
    for fold, (train_hours, val_hours) in enumerate(splitter.split(hours), start=1):
        train = np.flatnonzero(np.isin(row_hour_positions, train_hours))
        val = np.flatnonzero(np.isin(row_hour_positions, val_hours))
        if train.size == 0 or val.size == 0:
            raise ValueError(f"{fold}. CV katında eğitim veya doğrulama satırı kalmadı.")
        if row_hours[train].max() >= row_hours[val].min() or np.intersect1d(train, val).size:
            raise ValueError(f"{fold}. CV katı kronolojik ve ayrık olmalı.")
        folds.append((train, val))
    return folds
