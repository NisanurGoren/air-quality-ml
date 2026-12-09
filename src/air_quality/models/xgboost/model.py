"""PM2.5 tahmini için temel XGBoost modeli."""

from pathlib import Path

import joblib
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor


def build_model(
    *,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 4,
    min_child_weight: float = 1.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 0.0,
    reg_lambda: float = 1.0,
    random_state: int = 42,
    n_jobs: int = 1,
) -> XGBRegressor:
    """CPU'da çalışacak eğitilmemiş bir XGBoost regresyon modeli oluşturur.

    Varsayılanlar ilk denemeler için başlangıç değerleridir.
    Girdiler ortak ön işleme akışından gelmelidir.
    """
    return XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        device="cpu",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def save_model(model: XGBRegressor, path: str | Path) -> None:
    """Eğitilmiş XGBoost modelini gerekli klasörleri oluşturarak joblib ile kaydeder.

    Model eğitilmemişse dosya işlemlerinden önce NotFittedError yükseltilir.
    """
    if not isinstance(model, XGBRegressor):
        raise TypeError("Kaydedilecek model bir XGBRegressor olmalı.")
    check_is_fitted(model)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)


def load_model(path: str | Path) -> XGBRegressor:
    """Güvenilir bir joblib dosyasından eğitilmiş XGBoost modelini yükler.

    Dosya farklı türde bir nesne içeriyorsa TypeError, model eğitilmemişse
    NotFittedError yükseltilir.
    """
    model = joblib.load(path)
    if not isinstance(model, XGBRegressor):
        raise TypeError("Dosya bir XGBRegressor içermiyor.")
    check_is_fitted(model)
    return model
