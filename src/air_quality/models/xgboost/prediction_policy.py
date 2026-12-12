"""Ham model tahminlerinden değerlendirme tahmini ve RMSE üretir."""

from typing import Literal

import numpy as np
from sklearn.metrics import get_scorer, make_scorer, root_mean_squared_error

from .evaluation import _numeric_vector


PredictionPolicy = Literal["raw", "clip_zero"]


def apply_prediction_policy(y_pred, *, policy: PredictionPolicy = "raw") -> np.ndarray:
    """Sonlu, tek boyutlu tahminleri doğrular ve bağımsız bir dizi döndürür."""
    if policy not in ("raw", "clip_zero"):
        raise ValueError("Tahmin politikası 'raw' veya 'clip_zero' olmalı.")
    predictions = _numeric_vector(y_pred, "y_pred")
    if policy == "clip_zero":
        return np.clip(predictions, 0, None)
    return predictions.copy()


def compute_rmse(y_true, y_pred, *, policy: PredictionPolicy = "raw") -> float:
    """Hedefleri olduğu gibi kullanarak yuvarlanmamış RMSE hesaplar."""
    actual = _numeric_vector(y_true, "y_true")
    predictions = apply_prediction_policy(y_pred, policy=policy)
    return float(root_mean_squared_error(actual, predictions))


def make_rmse_scorer(policy: PredictionPolicy = "raw"):
    """Serileştirilebilir, sklearn uyumlu negatif RMSE scorer'ı döndürür."""
    if policy == "raw":
        return get_scorer("neg_root_mean_squared_error")
    if policy == "clip_zero":
        return make_scorer(compute_rmse, greater_is_better=False, policy=policy)
    raise ValueError("Tahmin politikası 'raw' veya 'clip_zero' olmalı.")
