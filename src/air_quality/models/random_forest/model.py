"""Basic Random Forest regressor construction and persistence."""

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils.validation import check_is_fitted


def build_model(
    *,
    n_estimators: int = 120,
    max_depth: int | None = 18,
    min_samples_leaf: int | float = 5,
    min_samples_split: int | float = 2,
    max_features: int | float | str | None = 0.7,
    bootstrap: bool = True,
    max_samples: int | float | None = None,
    random_state: int | None = 42,
    n_jobs: int | None = 1,
) -> RandomForestRegressor:
    """Create an unfitted Random Forest regressor."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_features=max_features,
        bootstrap=bootstrap,
        max_samples=max_samples,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def save_model(model: RandomForestRegressor, path: str | Path) -> None:
    """Save a fitted Random Forest regressor to a joblib file."""
    if not isinstance(model, RandomForestRegressor):
        raise TypeError("Kaydedilecek model bir RandomForestRegressor olmalı.")
    check_is_fitted(model)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)


def load_model(path: str | Path) -> RandomForestRegressor:
    """Load and validate a fitted Random Forest regressor from a joblib file."""
    model = joblib.load(path)
    if not isinstance(model, RandomForestRegressor):
        raise TypeError("Dosya bir RandomForestRegressor içermiyor.")
    check_is_fitted(model)
    return model
