"""Eğitim dönemi içinde, saat gruplarını koruyan parametre araması."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from .model import build_model


DEFAULT_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4],
    "min_samples_leaf": [5, 10, 20],
    "subsample": [0.8, 1.0],
}


def hourly_time_splits(timestamps, *, n_splits=3, gap_hours=0):
    """Sıralı saatleri böler; aynı saatin tüm istasyonları birlikte kalır.

    gap_hours, eğitim ile CV doğrulaması arasında bırakılan gerçek saat
    sayısıdır. Eksik saatler varsa da takvim zamanı üzerinden uygulanır.
    Satırları yeniden sıralamaz: X/y ile sıra eşleşmesi çağırana aittir.
    """
    if isinstance(gap_hours, bool) or not isinstance(gap_hours, int) or gap_hours < 0:
        raise ValueError("gap_hours sıfır veya pozitif bir tamsayı olmalı.")
    times = pd.DatetimeIndex(pd.to_datetime(timestamps, errors="raise"))
    if times.empty or times.hasnans or not times.is_monotonic_increasing:
        raise ValueError("Zamanlar boş/eksik olamaz ve artan sırada olmalı.")
    if not times.equals(times.floor("h")):
        raise ValueError("Zamanlar tam saatlik olmalı.")
    hours = times.unique()
    splits = []
    for train_hours, val_hours in TimeSeriesSplit(n_splits=n_splits).split(hours):
        cutoff = hours[val_hours[0]] - pd.Timedelta(gap_hours, unit="h")
        eligible = hours[train_hours]
        eligible = eligible[eligible < cutoff]
        train = np.flatnonzero(times.isin(eligible))
        validation = np.flatnonzero(times.isin(hours[val_hours]))
        if not len(train):
            raise ValueError("Seçilen boşluk CV eğitim bölmesini boş bırakıyor.")
        splits.append((train, validation))
    return splits


def tune_model(
    X_train,
    y_train,
    timestamps,
    *,
    preprocessor=None,
    param_distributions=None,
    n_iter=12,
    n_splits=3,
    gap_hours=0,
    random_state=42,
    n_jobs=1,
):
    """Yalnızca ortak eğitim dönemi üzerinde RMSE ile arama yapar.

    X_train, y_train ve timestamps aynı satır sırasında olmalıdır.
    Öğrenilen doldurma/kodlama/ölçekleme varsa eğitilmemiş preprocessor
    verilmelidir; her CV katında klonlanıp yalnızca o katın eğitimine fit
    edilir. Tüm eğitim dönemine önceden fit edilmiş dönüşümleri kullanmayın.
    Geçmişten özellik üretimi ve ortak split manifesti çağırana aittir.

    Dönüş: fit edilmiş RandomizedSearchCV. best_estimator_ tüm eğitim
    dönemine yeniden fit edilmiş Pipeline'dır. best_score_ negatif RMSE'dir.
    Doğrulama/test verileri bu fonksiyona verilmez.
    """
    if len(X_train) != len(y_train) or len(X_train) != len(timestamps):
        raise ValueError("X, y ve zaman uzunlukları aynı olmalı.")
    splits = hourly_time_splits(
        timestamps, n_splits=n_splits, gap_hours=gap_hours
    )
    parameters = (
        DEFAULT_PARAM_DISTRIBUTIONS
        if param_distributions is None else param_distributions
    )
    if not parameters or set(parameters) - set(DEFAULT_PARAM_DISTRIBUTIONS):
        raise ValueError("Arama yalnızca desteklenen model parametrelerini içermeli.")
    estimator = Pipeline([
        ("preprocessing", "passthrough" if preprocessor is None else clone(preprocessor)),
        ("model", build_model(random_state=random_state)),
    ])
    search = RandomizedSearchCV(
        estimator,
        {f"model__{key}": value for key, value in parameters.items()},
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=splits,
        refit=True,
        random_state=random_state,
        n_jobs=n_jobs,
        error_score="raise",
        return_train_score=False,
    )
    return search.fit(X_train, y_train)
