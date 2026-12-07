"""PM2.5 tahmini için Gradient Boosting modeli."""

from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.utils.validation import check_is_fitted


def build_model(
    *,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    min_samples_leaf: int = 1,
    subsample: float = 1.0,
    random_state: int = 42,
) -> GradientBoostingRegressor:
    """Eğitilmemiş, tekrarlanabilir bir model oluşturur.

    Girdilerin sayısal ve eksik değerlerden arındırılmış olması beklenir.
    Veri hazırlama ve kronolojik ayrım ortak veri akışında yapılır.
    """
    return GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        subsample=subsample,
        random_state=random_state,
    )


def save_model(
    model: GradientBoostingRegressor,
    path: str | Path,
) -> None:
    """Eğitilmiş modeli belirtilen dosyaya kaydeder."""
    check_is_fitted(model)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)


def load_model(path: str | Path) -> GradientBoostingRegressor:
    """Güvenilir bir kaynaktan kaydedilmiş modeli yükler."""
    model = joblib.load(path)

    if not isinstance(model, GradientBoostingRegressor):
        raise TypeError("Dosya bir GradientBoostingRegressor içermiyor.")

    check_is_fitted(model)
    return model