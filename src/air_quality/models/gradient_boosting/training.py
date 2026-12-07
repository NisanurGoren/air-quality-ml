"""Gradient Boosting eğitim ve doğrulama akışı."""

from time import perf_counter

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from .model import build_model


def train_and_validate(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    model_params=None,
):
    """Hazır verilerle modeli eğitir ve doğrulama sonucunu döndürür.

    Veriler ortak ön işleme akışından gelmelidir.
    Kronolojik ayrım ve veri sızıntısı kontrolleri çağıranın sorumluluğundadır.
    Bu fonksiyona nihai test verisi verilmemelidir.
    """
    model = build_model(**dict(model_params or {}))

    start = perf_counter()
    model.fit(X_train, y_train)
    training_seconds = perf_counter() - start

    start = perf_counter()
    predictions = model.predict(X_val)
    prediction_seconds = perf_counter() - start

    mse = float(mean_squared_error(y_val, predictions))
    metrics = {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_val, predictions)),
        "mse": mse,
        "r2": float(r2_score(y_val, predictions)),
        "training_seconds": training_seconds,
        "prediction_seconds": prediction_seconds,
    }

    return model, predictions, metrics