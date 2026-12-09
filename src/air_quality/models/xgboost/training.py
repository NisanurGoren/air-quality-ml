"""XGBoost eğitim ve doğrulama akışı."""

from collections.abc import Mapping
from math import sqrt
from time import perf_counter

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from .model import build_model


def train_and_validate(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    model_params: Mapping[str, int | float] | None = None,
) -> tuple[XGBRegressor, np.ndarray, dict[str, float]]:
    """Modeli eğitim verisiyle eğitir ve doğrulama tahminleriyle metrikleri döndürür.

    S1 ve S2 girdileri ortak veri akışından hazır gelmelidir. Kronolojik ayrım
    ve özellik sızıntısı kontrolleri bu akışın sorumluluğundadır. Aynı saate
    ait hedef PM2.5 değeri özellikler arasında yer almamalıdır.
    Doğrulama hedefleri yalnızca metrik hesabında kullanılır. Nihai test
    verisi son değerlendirme için ayrılır. Ham model tahminleri döndürülür.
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
        "rmse": sqrt(mse),
        "mae": float(mean_absolute_error(y_val, predictions)),
        "mse": mse,
        "r2": float(r2_score(y_val, predictions)),
        "training_seconds": training_seconds,
        "prediction_seconds": prediction_seconds,
    }
    return model, predictions, metrics
