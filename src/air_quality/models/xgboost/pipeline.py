"""Ortak ön işleyiciyle XGBoost eğitim ve doğrulama bağlantısı."""

from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from .cv import _read_hours
from .data_integration import LoadedSplit
from .evaluation import _station_hours, evaluate_regression
from .exports import _check_estimator
from .feature_importance import _booster_feature_names, _feature_name_getter, _METADATA_COLUMNS
from .model import build_model
from .optimization import optimize_hyperparameters
from .prediction_policy import PredictionPolicy, apply_prediction_policy


@dataclass(frozen=True)
class PipelineResult:
    """Dış doğrulama sonuçları ve ölçülen süreler.

    Arama kullanılmışsa training_seconds yalnızca son refit süresidir ve
    optimization_seconds bu süreyi zaten içerir. Süreler toplanmamalıdır.
    """

    pipeline: Pipeline
    scenario: str
    data_version: str
    prediction_policy: PredictionPolicy
    raw_predictions: np.ndarray
    evaluation_predictions: np.ndarray
    regression_metrics: dict[str, float | None]
    transformed_feature_names: tuple[str, ...]
    training_seconds: float
    prediction_seconds: float
    optimization_seconds: float | None = None
    best_cv_rmse: float | None = None
    best_params: dict | None = None
    cv_results: Mapping | None = None


def _clone_preprocessor(preprocessor):
    if preprocessor is None:
        raise ValueError("Ön işleyici açıkça verilmelidir.")
    if not all(callable(getattr(preprocessor, method, None)) for method in ("fit", "transform")):
        raise TypeError("Ön işleyici fit ve transform yöntemlerini desteklemeli.")
    try:
        cloned = clone(preprocessor)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("Ön işleyici sklearn.clone ile klonlanabilmeli.") from error
    if cloned is preprocessor:
        raise ValueError("sklearn.clone bağımsız bir ön işleyici döndürmeli.")
    _feature_name_getter(cloned)
    return cloned


def build_pipeline(
    preprocessor, *, model_params: Mapping[str, int | float] | None = None
) -> Pipeline:
    """Verilen ön işleyicinin bağımsız klonuyla eğitilmemiş Pipeline kurar."""
    return Pipeline([
        ("preprocessor", _clone_preprocessor(preprocessor)),
        ("model", build_model(**dict(model_params or {}))),
    ])


def validate_split_pair(train: LoadedSplit, validation: LoadedSplit) -> None:
    """Dış train ve validation çiftinin sözleşmesini ve zaman ayrımını doğrular."""
    if (train.split, validation.split) != ("train", "validation"):
        raise ValueError("Pipeline yalnızca train ve validation bölümlerini kabul eder.")
    for attribute in (
        "scenario", "data_version", "contract_id", "feature_names", "numeric_predictors",
        "prediction_policy", "allow_boundary_history", "use_lagged_pm25",
    ):
        if getattr(train, attribute) != getattr(validation, attribute):
            raise ValueError(f"Train ve validation {attribute} alanları uyuşmuyor.")
    if train.prediction_policy != "clip_zero":
        raise ValueError("Ortak veri sözleşmesi clip_zero tahmin politikasını gerektirir.")
    if _METADATA_COLUMNS.intersection(train.feature_names):
        raise ValueError("Metadata ve hedef sütunları model girdilerine dahil edilmemeli.")
    if not train.train_manifest.equals(validation.train_manifest):
        raise ValueError("Train saat manifestoları uyuşmuyor.")
    train_manifest_hours = _read_hours(train.train_manifest, "datetime", "Train manifestosu")
    if train_manifest_hours.empty:
        raise ValueError("Train saat manifestosu boş olamaz.")

    split_hours = []
    for data in (train, validation):
        if data.y.ndim != 1 or not (0 < len(data.X) == len(data.y) == len(data.metadata)):
            raise ValueError(f"{data.split} X, y ve metadata satır sayıları uyuşmuyor.")
        if data.y.dtype.kind not in "iuf" or not np.isfinite(data.y).all() or (data.y < 0).any():
            raise ValueError(f"{data.split} hedefleri sonlu ve negatif olmayan sayılar olmalı.")
        if tuple(data.X.columns) != data.feature_names:
            raise ValueError(f"{data.split} özellik sırası sözleşmeyle uyuşmuyor.")
        stations, hours = _station_hours(data.metadata, "datetime")
        if "split" not in data.metadata or not data.metadata["split"].isin([data.split]).all():
            raise ValueError(f"{data.split} metadata bölüm etiketi geçersiz.")
        if "station" in data.X and not np.array_equal(data.X["station"].to_numpy(), stations):
            raise ValueError(f"{data.split} X ve metadata istasyon sırası uyuşmuyor.")
        split_hours.append(hours)

    train_hours, validation_hours = split_hours
    if not train_hours.isin(train_manifest_hours).all():
        raise ValueError("Train gözlemleri train saat manifestosu dışında kalıyor.")
    # Kesin zaman ayrımı aynı istasyon-saat anahtarının iki bölümde bulunmasını da engeller.
    if train_manifest_hours.max() >= validation_hours.min():
        raise ValueError("Kronolojik ayrım ihlali: validation tüm train saatlerinden sonra başlamalı.")


def get_transformed_feature_names(pipeline: Pipeline, X: pd.DataFrame) -> tuple[str, ...]:
    """Fit edilmiş ön işleyicinin bildirdiği Booster sütun sırasını doğrular.

    Ön işleyici gerçek çıktı sırasını get_feature_names_out(input_features=None) ile bildirmeli,
    import edilebilir olmalı ve yeni bir süreçte joblib ile yüklenebilmelidir.
    Adlardan başka bir sıra çıkarımı yapılmaz. DataFrame çıktısında gerçek
    sütun adları da doğrulanır. Dizi çıktısında sırayı ön işleyici beyan eder.
    """
    if not isinstance(pipeline, Pipeline) or tuple(pipeline.named_steps) != ("preprocessor", "model"):
        raise TypeError("XGBoost preprocessor/model Pipeline'ı gerekli.")
    _check_estimator(pipeline)
    preprocessor = pipeline.named_steps["preprocessor"]
    if X.empty:
        raise ValueError("Özellik adlarını doğrulamak için en az bir girdi satırı gerekli.")
    names = _booster_feature_names(
        pipeline, pipeline.named_steps["model"], None, input_features=tuple(X.columns)
    )
    transformed = preprocessor.transform(X.iloc[:1])
    if getattr(transformed, "shape", None) != (1, len(names)):
        raise ValueError("Dönüştürülmüş sütun sayısı özellik adlarıyla uyuşmuyor.")
    if isinstance(transformed, pd.DataFrame) and list(transformed.columns) != names:
        raise ValueError("Dönüştürülmüş özellik isimleri gerçek sütun sırasıyla uyuşmuyor.")
    return tuple(names)


def _evaluate_pipeline(
    pipeline: Pipeline, train: LoadedSplit, validation: LoadedSplit, training_seconds: float,
    *,
    optimization_seconds: float | None = None,
    best_cv_rmse: float | None = None,
    best_params: dict | None = None,
    cv_results: Mapping | None = None,
) -> PipelineResult:
    # Bazı ön işleyiciler feature_names_in_ alanını saklamaz.
    pipeline._raw_feature_names = train.feature_names
    names = get_transformed_feature_names(pipeline, train.X)
    start = perf_counter()
    predictions = pipeline.predict(validation.X)
    prediction_seconds = perf_counter() - start
    evaluation_predictions = apply_prediction_policy(predictions, policy=validation.prediction_policy)
    return PipelineResult(
        pipeline, train.scenario, train.data_version, validation.prediction_policy,
        predictions, evaluation_predictions, evaluate_regression(validation.y, evaluation_predictions),
        names, training_seconds, prediction_seconds, optimization_seconds, best_cv_rmse,
        best_params, cv_results,
    )


def train_baseline_pipeline(
    train: LoadedSplit,
    validation: LoadedSplit,
    preprocessor,
    *,
    model_params: Mapping[str, int | float] | None = None,
) -> PipelineResult:
    """Pipeline'ı dış train üzerinde fit eder ve validation tahminlerini değerlendirir."""
    validate_split_pair(train, validation)
    pipeline = build_pipeline(preprocessor, model_params=model_params)
    start = perf_counter()
    pipeline.fit(train.X, train.y)
    training_seconds = perf_counter() - start
    return _evaluate_pipeline(pipeline, train, validation, training_seconds)


def tune_pipeline(
    train: LoadedSplit,
    validation: LoadedSplit,
    preprocessor,
    *,
    param_distributions: Mapping[str, object] | None = None,
    n_iter: int = 15,
    n_splits: int = 3,
    random_state: int = 42,
    n_jobs: int = 1,
    verbose: int = 0,
) -> PipelineResult:
    """Var olan saat bazlı aramayı dış train'e uygular, sonra validation'ı ölçer."""
    validate_split_pair(train, validation)
    result = optimize_hyperparameters(
        train.X, train.y, train.metadata, train.train_manifest,
        preprocessor=_clone_preprocessor(preprocessor),
        prediction_policy=train.prediction_policy,
        param_distributions=param_distributions, n_iter=n_iter, n_splits=n_splits,
        random_state=random_state, n_jobs=n_jobs, verbose=verbose,
    )
    search = result.search
    return _evaluate_pipeline(
        search.best_estimator_, train, validation, search.refit_time_,
        optimization_seconds=result.optimization_seconds, best_cv_rmse=result.best_cv_rmse,
        best_params=dict(search.best_params_), cv_results=search.cv_results_,
    )
