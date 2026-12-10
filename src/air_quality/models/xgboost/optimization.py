"""XGBoost hiperparametre aramasını saat bazlı CV ile yürütür."""

from collections.abc import Mapping
from time import perf_counter
from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_consistent_length

from .cv import build_time_series_cv
from .model import build_model
from .prediction_policy import PredictionPolicy, make_rmse_scorer


DEFAULT_PARAM_DISTRIBUTIONS = {
    "n_estimators": (100, 200, 300, 500, 800),
    "learning_rate": (0.01, 0.03, 0.05, 0.1, 0.2),
    "max_depth": (3, 4, 5, 6, 8),
    "min_child_weight": (1, 3, 5, 7),
    "subsample": (0.6, 0.8, 1.0),
    "colsample_bytree": (0.6, 0.8, 1.0),
    "reg_alpha": (0.0, 0.01, 0.1, 1.0),
    "reg_lambda": (0.1, 1.0, 5.0, 10.0),
}


class OptimizationResult(NamedTuple):
    """Tamamlanan arama, pozitif CV RMSE ve yeniden eğitim dahil arama süresi."""

    search: RandomizedSearchCV
    best_cv_rmse: float
    optimization_seconds: float


def _validate_parameter_names(space, model) -> None:
    if "n_jobs" in space:
        raise ValueError("XGBoost n_jobs arama uzayında değiştirilemez.")
    unknown = space.keys() - model.get_params().keys()
    if unknown:
        raise ValueError(f"Bilinmeyen XGBoost parametreleri: {', '.join(sorted(unknown))}")


def optimize_hyperparameters(
    X_train,
    y_train,
    metadata: pd.DataFrame,
    train_manifest: pd.DataFrame,
    *,
    param_distributions: Mapping[str, object] | None = None,
    preprocessor=None,
    n_iter: int = 15,
    n_splits: int = 3,
    random_state: int = 42,
    n_jobs: int = 1,
    verbose: int = 0,
    time_column: str = "datetime",
    prediction_policy: PredictionPolicy = "raw",
) -> OptimizationResult:
    """Dış eğitim bölümünde RMSE ile model seçer ve en iyi modeli yeniden eğitir.

    X_train, y_train ve metadata aynı dış eğitim satırlarını aynı konumlarda
    içermelidir. Metadata ve tam eğitim manifestosu `build_time_series_cv`
    sözleşmesini izlemelidir. Satır sayısı denetlenir, konumsal eşleşmenin
    doğruluğu çağıranın sorumluluğundadır.

    Ön işleyici verildiğinde klonlanabilir bir scikit-learn dönüştürücüsü
    olmalıdır. Pipeline her aday ve CV katı için dönüşümü katın eğitim
    satırlarıyla öğrenir. Ön işleyici verilmezse girdiler, herhangi bir
    veri kümesinden önceden öğrenilmiş dönüşüm içermemelidir.

    Arama uzayı öneksiz XGBRegressor parametre adlarını kullanır. `n_jobs`
    arama paralelliğini ayarlar, XGBoost tek iş parçacığı kullanır.
    Sonuçtaki `search` nesnesi `best_params_`, `cv_results_` ve dış eğitim
    verisinin tamamıyla fit edilmiş `best_estimator_` alanlarını sunar.
    Varsayılan skor ham RMSE'dir. Ortak gerçek veri sözleşmesi uygulanırken
    `prediction_policy="clip_zero"` açıkça seçilmelidir. Bu ayar yalnızca
    katların skorunu ve model seçimini etkiler; predict ham değer döndürür.
    """
    scoring = (
        "neg_root_mean_squared_error"
        if prediction_policy == "raw" else make_rmse_scorer(prediction_policy)
    )
    check_consistent_length(X_train, y_train, metadata)
    cv = build_time_series_cv(
        metadata, train_manifest, n_splits=n_splits, time_column=time_column
    )
    model = build_model(random_state=random_state, n_jobs=1)
    space = dict(
        DEFAULT_PARAM_DISTRIBUTIONS if param_distributions is None else param_distributions
    )
    _validate_parameter_names(space, model)

    estimator = model
    if preprocessor is not None:
        estimator = Pipeline([("preprocessor", preprocessor), ("model", model)])
        space = {f"model__{name}": values for name, values in space.items()}

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=space,
        scoring=scoring,
        n_iter=n_iter,
        n_jobs=n_jobs,
        cv=cv,
        refit=True,
        verbose=verbose,
        pre_dispatch="n_jobs",
        random_state=random_state,
        error_score="raise",
    )
    start = perf_counter()
    search.fit(X_train, y_train)
    return OptimizationResult(search, -float(search.best_score_), perf_counter() - start)
