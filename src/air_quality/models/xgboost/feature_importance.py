"""XGBoost gain ve doğrulama verisinde permütasyon önemi."""

from collections.abc import Mapping, Sequence, Set
from inspect import signature
from typing import NamedTuple

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .evaluation import _numeric_vector
from .exports import _check_estimator
from .prediction_policy import PredictionPolicy, make_rmse_scorer
from .visualization import _new_figure


_METADATA_COLUMNS = {
    "datetime", "timestamp", "split", "target_observed", "No", "row_idx",
    "time_group", "quality_flags", "PM2.5", "y_true", "y_pred",
}


class PermutationImportanceResult(NamedTuple):
    """Model girdilerinin önemi ve doğrulama örnekleminin bilgileri."""

    importance: pd.DataFrame
    baseline_rmse: float
    n_samples: int
    sampling_method: str
    random_state: int
    n_repeats: int
    split: str
    prediction_policy: PredictionPolicy = "raw"


def _feature_names(names, count: int, source: str) -> list[str]:
    if names is None or isinstance(names, (str, bytes, Mapping, Set)):
        raise ValueError(f"{source} özellik isimleri güvenilir biçimde belirlenemedi.")
    ordered = list(names)
    if len(ordered) != count:
        raise ValueError(f"{source} özellik sayısı model ile uyuşmuyor.")
    if not all(isinstance(name, str) and name.strip() for name in ordered):
        raise ValueError(f"{source} özellik isimleri boş olmayan metinler olmalı.")
    if len(set(ordered)) != count:
        raise ValueError(f"{source} özellik isimleri benzersiz olmalı.")
    return ordered


def _ordered_importance(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    return frame.sort_values(key, ascending=False, kind="stable", ignore_index=True)


def _raw_feature_names(estimator, width=None, supplied=None):
    """Eğitimdeki ham sütun kaydını doğrular ve açıklama girdisine uygular."""
    saved = getattr(estimator, "_raw_feature_names", None)
    fitted = getattr(estimator, "feature_names_in_", None)
    expected = saved if saved is not None else fitted
    count = getattr(estimator, "n_features_in_", len(expected) if expected is not None else width)
    if width is not None and count != width:
        raise ValueError("X özellik sayısı model ile uyuşmuyor.")
    names = _feature_names(expected, count, "Eğitim girdisi") if expected is not None else None
    if fitted is not None and _feature_names(fitted, count, "Estimator girdisi") != names:
        raise ValueError("Kayıtlı ham özellik sırası estimator ile uyuşmuyor.")
    if supplied is not None:
        supplied = _feature_names(supplied, count, "Verilen girdi")
        if names is not None and names != supplied:
            raise ValueError("Verilen özellik sırası eğitim sırasıyla uyuşmuyor.")
        names = supplied
    if names is not None and _METADATA_COLUMNS.intersection(names):
        raise ValueError("Metadata ve hedef sütunları model girdilerine dahil edilmemeli.")
    return names


def _validate_raw_input(estimator, matrix, supplied=None):
    names = _raw_feature_names(estimator, matrix.shape[1], supplied)
    if isinstance(matrix, pd.DataFrame):
        actual = _feature_names(matrix.columns, matrix.shape[1], "X")
        if _METADATA_COLUMNS.intersection(actual):
            raise ValueError("Metadata ve hedef sütunları model girdilerine dahil edilmemeli.")
        if names is not None and actual != names:
            raise ValueError("X sütun isimleri veya sırası eğitim girdisiyle uyuşmuyor.")
        return matrix, actual
    if supplied is None:
        raise ValueError("Dizi girdilerinde özellik sırası açıkça belirtilmeli.")
    if isinstance(estimator, Pipeline) and _raw_feature_names(estimator) is not None:
        matrix = pd.DataFrame(matrix, columns=names) if isinstance(matrix, np.ndarray) else matrix
    return matrix, names


def _feature_name_getter(preprocessor):
    getter = getattr(preprocessor, "get_feature_names_out", None)
    if not callable(getter):
        raise ValueError("Ön işleyici get_feature_names_out(input_features=None) sağlamalı.")
    try:
        method_signature = signature(getter)
        method_signature.bind()
        method_signature.bind(None)
    except (TypeError, ValueError) as error:
        raise TypeError(
            "Ön işleyici get_feature_names_out(input_features=None) çağrısını desteklemeli."
        ) from error
    return getter


def _booster_feature_names(estimator, model, feature_names, *, input_features=None) -> list[str]:
    booster = model.get_booster()
    count = booster.num_features()
    recorded = booster.feature_names
    candidates = []
    if recorded is not None:
        candidates.append(_feature_names(recorded, count, "Booster"))
    if isinstance(estimator, Pipeline) and tuple(estimator.named_steps) == ("preprocessor", "model"):
        getter = _feature_name_getter(estimator.named_steps["preprocessor"])
        input_features = _raw_feature_names(estimator, supplied=input_features,
                                          width=len(input_features) if input_features is not None else None)
        candidates.append(_feature_names(
            getter(tuple(input_features) if input_features is not None else None),
            count, "Dönüştürülmüş",
        ))
    elif (
        isinstance(estimator, Pipeline) and len(estimator.steps) > 1
        and getattr(estimator, "feature_names_in_", None) is not None
    ):
        try:
            transformed = estimator[:-1].get_feature_names_out()
        except AttributeError:
            # Adlandırma sunmayan dönüşümlerde Booster veya çağıran adları sağlayabilir.
            transformed = None
        if transformed is not None:
            candidates.append(_feature_names(transformed, count, "Dönüştürülmüş"))
    if feature_names is not None:
        candidates.append(_feature_names(feature_names, count, "Verilen"))
    if not candidates:
        raise ValueError("Booster özellik isimleri bilinmiyor. Eğitim sırasındaki adları verin.")
    names = candidates[0]
    if any(candidate != names for candidate in candidates[1:]):
        raise ValueError("Özellik isimleri veya sırası Booster girdi sırasıyla uyuşmuyor.")
    return names


def compute_gain_importance(
    estimator: XGBRegressor | Pipeline, *, feature_names: Sequence[str] | None = None
) -> pd.DataFrame:
    """Booster'ın gain değerlerini ve toplam içindeki paylarını sıralar.

    Pipeline için isimler dönüştürülmüş özelliklere aittir. Booster isimleri
    ve varsa ön işleyicinin get_feature_names_out() sırası karşılaştırılır.
    İsimleri kaydedilmemiş modellerde feature_names, eğitimde Booster'a
    ulaşan özelliklerin belgelenmiş sırasını vermelidir. Kullanılmayan
    özelliklerin gain değeri sıfırdır. Eşitlikler eğitim sırasını korur.
    Gain, nedensel etki veya fiziksel önem ölçüsü değildir.
    """
    _check_estimator(estimator)
    model = estimator.steps[-1][1] if isinstance(estimator, Pipeline) else estimator
    names = _booster_feature_names(estimator, model, feature_names)
    booster = model.get_booster()

    keys = booster.feature_names or [f"f{i}" for i in range(len(names))]
    scores = booster.get_score(importance_type="gain")
    if scores.keys() - set(keys):
        raise ValueError("Booster gain anahtarları model özellikleriyle eşleşmiyor.")
    gain = np.array([scores.get(key, 0.0) for key in keys], dtype=float)
    total = gain.sum()
    normalized = gain / total if total else np.zeros_like(gain)
    return _ordered_importance(pd.DataFrame({
        "feature": names, "gain": gain, "normalized_gain": normalized,
    }), "gain")


def compute_permutation_importance(
    estimator: XGBRegressor | Pipeline,
    X,
    y,
    *,
    feature_names: Sequence[str] | None = None,
    split: str = "validation",
    n_repeats: int = 5,
    random_state: int = 42,
    n_jobs: int = 1,
    sample_size: int | None = None,
    prediction_policy: PredictionPolicy = "raw",
) -> PermutationImportanceResult:
    """Fit edilmiş tahmin hattının giriş özellikleri için RMSE artışını hesaplar.

    X ve y aynı doğrulama satırlarını aynı sırada içermelidir. Metadata
    ayrı tutulmalıdır. İstasyon, eğitimde kullanılan belgelenmiş özellik
    listesinde yer alıyorsa model girdisi olarak kabul edilir.
    İsimsiz eğitim girdilerinde veya dizi girdilerinde feature_names,
    modelin giriş sırasını açıkça belirtir. Pipeline'da bu liste ham
    girdileri tanımlar, Booster'ın dönüştürülmüş özelliklerini tanımlamaz.

    sample_size verilirse sabit tohumla tekrarsız satır örneklemesi yapılır.
    Başlangıç RMSE ve permütasyon skorları aynı satırlarda ve aynı tahmin
    politikasıyla hesaplanır. Varsayılan politika ham tahminleri kullanır.
    Bağımsız satır karıştırma zaman bağımlılığını ve ilişkili özelliklerin
    yapısını bozabilir. Sonuçlar nedensel katkı ölçümü değildir.
    """
    if split != "validation":
        raise ValueError("Bu aşamada permütasyon önemi yalnızca validation için hesaplanır.")
    scorer = make_rmse_scorer(prediction_policy)
    _check_estimator(estimator)
    target = _numeric_vector(y, "y")
    features = X if isinstance(X, pd.DataFrame) else np.asarray(X)
    if features.ndim != 2 or len(features) != len(target):
        raise ValueError("X iki boyutlu olmalı ve X ile y satır sayıları eşleşmeli.")
    features, names = _validate_raw_input(estimator, features, feature_names)
    if not isinstance(features, pd.DataFrame) and getattr(estimator, "feature_names_in_", None) is not None:
        features = pd.DataFrame(features, columns=names)

    sampling = "all"
    if sample_size is not None:
        if (
            not isinstance(sample_size, (int, np.integer)) or isinstance(sample_size, bool)
            or not 1 <= sample_size <= len(target)
        ):
            raise ValueError("sample_size 1 ile doğrulama satır sayısı arasında bir tamsayı olmalı.")
        if sample_size < len(target):
            rng = np.random.default_rng(random_state)
            rows = np.sort(rng.choice(len(target), size=sample_size, replace=False))
            features = features.iloc[rows] if isinstance(features, pd.DataFrame) else features[rows]
            target = target[rows]
            sampling = "random_without_replacement"
    baseline_rmse = -float(scorer(estimator, features, target))
    result = permutation_importance(
        estimator, features, target, scoring=scorer,
        n_repeats=n_repeats, random_state=random_state, n_jobs=n_jobs,
    )
    importance = _ordered_importance(pd.DataFrame({
        "feature": names,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }), "importance_mean")
    return PermutationImportanceResult(
        importance, baseline_rmse, len(target), sampling, random_state, n_repeats, split,
        prediction_policy,
    )


def _importance_bars(
    importance: pd.DataFrame,
    column: str,
    *,
    top_n: int,
    title: str,
    xlabel: str,
    std_column: str | None = None,
) -> Figure:
    required = ["feature", column] + ([std_column] if std_column is not None else [])
    if not importance.columns.is_unique or not set(required) <= set(importance.columns):
        raise ValueError("Özellik önemi tablosu gerekli sütunları içermeli.")
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n pozitif bir tamsayı olmalı.")
    _feature_names(importance["feature"], len(importance), "Grafik")
    _numeric_vector(importance[column], column)
    if std_column is not None and (_numeric_vector(importance[std_column], std_column) < 0).any():
        raise ValueError("Standart sapma negatif olamaz.")
    rows = _ordered_importance(importance, column).head(top_n)
    figure = _new_figure()
    figure.set_size_inches(9, max(3.5, 1.5 + 0.42 * len(rows)))
    ax = figure.subplots()
    errors = rows[std_column] if std_column is not None else None
    ax.barh(rows["feature"], rows[column], xerr=errors, capsize=3)
    ax.axvline(0, color="0.4", linewidth=0.8)
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel)
    return figure


def plot_gain_importance(
    importance: pd.DataFrame, *, top_n: int = 15, normalized: bool = False
) -> Figure:
    """Booster özelliklerinin gain veya normalize edilmiş gain grafiğini üretir."""
    return _importance_bars(
        importance, "normalized_gain" if normalized else "gain", top_n=top_n,
        title="XGBoost · Gain özellik önemi",
        xlabel="Normalize edilmiş gain (pay)" if normalized else "Gain (ortalama kazanç)",
    )


def plot_permutation_importance(importance: pd.DataFrame, *, top_n: int = 15) -> Figure:
    """Model girdilerinin permütasyon önemini standart sapma çubuklarıyla gösterir."""
    return _importance_bars(
        importance, "importance_mean", top_n=top_n, std_column="importance_std",
        title="Permütasyon önemi · Model girdileri", xlabel="RMSE artışı (µg/m³)",
    )
