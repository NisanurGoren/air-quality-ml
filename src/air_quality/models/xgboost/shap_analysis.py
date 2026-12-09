"""Doğrulama tahminleri için Tree SHAP açıklamaları ve grafikleri."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import sparse
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .exports import _check_estimator
from .feature_importance import _booster_feature_names, _feature_names, _importance_bars, _ordered_importance
from .visualization import _new_figure


_ATOL = 1e-3
_RTOL = 1e-5


class ShapAnalysisResult(NamedTuple):
    """Örneklenmiş doğrulama satırlarının Booster özellik uzayındaki açıklaması."""

    shap_values: np.ndarray
    base_values: np.ndarray
    feature_values: np.ndarray
    feature_names: tuple[str, ...]
    importance: pd.DataFrame
    predictions: np.ndarray
    row_positions: np.ndarray
    n_samples: int
    sampling_method: str
    random_state: int
    split: str
    feature_perturbation: str
    background_n_samples: int
    additivity_passed: bool
    max_additivity_error: float


def _input_matrix(X, estimator, input_feature_names):
    matrix = X if isinstance(X, pd.DataFrame) or sparse.issparse(X) else np.asarray(X)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("X boş olmayan iki boyutlu bir özellik matrisi olmalı.")
    count = getattr(estimator, "n_features_in_", matrix.shape[1])
    if matrix.shape[1] != count:
        raise ValueError("X özellik sayısı modelin eğitim girdisiyle uyuşmuyor.")
    fitted = getattr(estimator, "feature_names_in_", None)
    expected = (
        _feature_names(input_feature_names, count, "Girdi")
        if input_feature_names is not None else None
    )
    if fitted is not None:
        if expected is not None and expected != list(fitted):
            raise ValueError("Verilen girdi özellik sırası eğitim sırasıyla uyuşmuyor.")
        if not isinstance(matrix, pd.DataFrame) and expected is None:
            raise ValueError("İsimli model için DataFrame veya açık girdi özellik sırası gerekli.")
        expected = list(fitted)
    if isinstance(matrix, pd.DataFrame):
        actual = _feature_names(matrix.columns, count, "X")
        if expected is not None and actual != expected:
            raise ValueError("X özellik isimleri veya sırası eğitim girdisiyle uyuşmuyor.")
    elif fitted is not None and isinstance(estimator, Pipeline) and not sparse.issparse(matrix):
        matrix = pd.DataFrame(matrix, columns=expected)
    return matrix


def _sample(matrix, limit: int, rng: np.random.Generator):
    n_rows = matrix.shape[0]
    positions = (
        np.sort(rng.choice(n_rows, size=limit, replace=False))
        if limit < n_rows else np.arange(n_rows)
    )
    if isinstance(matrix, pd.DataFrame):
        rows = matrix.iloc[positions]
    elif sparse.issparse(matrix):
        rows = matrix.tocsr()[positions]
    else:
        rows = matrix[positions]
    return rows, positions


def _booster_matrix(preprocessor, sample, names, missing):
    transformed = sample if preprocessor is None else preprocessor.transform(sample)
    if transformed.shape != (sample.shape[0], len(names)):
        raise ValueError("Dönüştürülmüş özellik matrisi Booster boyutlarıyla uyuşmuyor.")
    if isinstance(transformed, pd.DataFrame) and list(transformed.columns) != names:
        raise ValueError("Dönüştürülmüş özellik isimleri veya sırası Booster ile uyuşmuyor.")
    if np.iscomplexobj(transformed.data if sparse.issparse(transformed) else transformed):
        raise ValueError("Booster'a ulaşan özellikler gerçek sayılar olmalı.")
    try:
        if sparse.issparse(transformed):
            # XGBoost seyrek matriste örtük sıfırları eksik kabul eder.
            csr = transformed.tocsr(copy=True)
            csr.sum_duplicates()
            entries = csr.tocoo()
            values = np.full(csr.shape, np.nan)
            values[entries.row, entries.col] = entries.data.astype(float)
        elif isinstance(transformed, pd.DataFrame):
            values = transformed.to_numpy(dtype=float, na_value=np.nan, copy=True)
        else:
            values = np.array(transformed, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError("Booster'a ulaşan özellikler sayısal olmalı.") from error
    if np.isinf(values).any():
        raise ValueError("Açıklanan özellik değerleri sonsuz olamaz.")
    if missing is not None and np.isfinite(missing):
        values[values == missing] = np.nan
    return transformed, values


def _check_close(actual, expected, problem: str) -> float:
    if actual.shape != expected.shape or not (
        np.isfinite(actual).all() and np.isfinite(expected).all()
    ):
        raise ValueError(f"{problem} Boyutlar veya sonlu değer kontrolü başarısız.")
    max_error = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, atol=_ATOL, rtol=_RTOL):
        raise ValueError(f"{problem} En büyük mutlak fark: {max_error:.6g}.")
    return max_error


def compute_shap_analysis(
    estimator: XGBRegressor | Pipeline,
    X,
    *,
    feature_names=None,
    input_feature_names=None,
    split: str = "validation",
    sample_size: int = 500,
    random_state: int = 42,
    background=None,
    background_split: str | None = None,
) -> ShapAnalysisResult:
    """Fit edilmiş modelin ham PM2.5 tahminlerini TreeExplainer ile açıklar.

    Yalnızca doğrulama satırlarını kabul eder. Pipeline'ın fit edilmiş ön
    işlemesi transform ile uygulanır ve açıklamalar Booster özellik
    uzayındadır. İsimler kaydedilmemişse feature_names dönüştürülmüş eğitim
    sırasını, input_feature_names varsa ham girdi sırasını belirtir.
    row_positions, X ve aynı sıradaki metadata için sıfır tabanlıdır.

    Varsayılan tree_path_dependent, eğitimde ağaç yollarındaki gözlem
    ağırlıklarını referans alır. Harici background yalnızca çağıran eğitim
    kökenini background_split='train' ile beyan ederse kabul edilir.
    Bu durumda interventional kullanılır ve en fazla 100 referans satırı
    örneklenir. Kaynak beyanının doğruluğu çağıranın sorumluluğundadır.
    Bu yöntemler nedensel veya fiziksel etki ölçüsü değildir.

    Katkı, baz ve tahminler sonlu olmalıdır. Eksik model girdileri
    feature_values içinde NaN olarak temsil edilir. Additivity ve Pipeline
    eşleşmesi mutlak 0.001 µg/m³ ve göreli 1e-5 toleransıyla denetlenir.
    """
    if split != "validation":
        raise ValueError("SHAP analizi yalnızca validation için hesaplanır.")
    if not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size < 1:
        raise ValueError("sample_size pozitif bir tamsayı olmalı.")
    if (background is None and background_split is not None) or (
        background is not None and background_split != "train"
    ):
        raise ValueError("Background verisi yalnızca belgelenmiş 'train' kaynağından kabul edilir.")
    _check_estimator(estimator)
    is_pipeline = isinstance(estimator, Pipeline)
    model = estimator.steps[-1][1] if is_pipeline else estimator
    preprocessor = estimator[:-1] if is_pipeline and len(estimator.steps) > 1 else None
    names = _booster_feature_names(estimator, model, feature_names)
    matrix = _input_matrix(X, estimator, input_feature_names)
    rng = np.random.default_rng(random_state)
    sample, positions = _sample(matrix, sample_size, rng)
    transformed, values = _booster_matrix(preprocessor, sample, names, model.missing)
    predictions = np.asarray(estimator.predict(sample), dtype=float)
    if predictions.shape != (len(positions),) or not np.isfinite(predictions).all():
        raise ValueError("Açıklanan PM2.5 tahminleri sonlu ve tek boyutlu olmalı.")
    if is_pipeline:
        _check_close(
            np.asarray(model.predict(transformed), dtype=float), predictions,
            "Pipeline tahminleri açıklanan XGBoost tahminleriyle eşleşmiyor.",
        )

    background_values = None
    method = "tree_path_dependent"
    explanation_input = transformed
    if background is not None:
        input_names = list(matrix.columns) if isinstance(matrix, pd.DataFrame) else input_feature_names
        reference = _input_matrix(background, estimator, input_names)
        if reference.shape[1] != matrix.shape[1]:
            raise ValueError("Background özellik sayısı X ile eşleşmeli.")
        reference, _ = _sample(reference, 100, rng)
        _, background_values = _booster_matrix(preprocessor, reference, names, model.missing)
        method = "interventional"
        explanation_input = values

    try:
        import shap
    except ImportError as error:
        raise ImportError("SHAP analizi için requirements-dev.txt içindeki shap gerekli.") from error

    explainer = shap.TreeExplainer(
        model, data=background_values, feature_perturbation=method, model_output="raw"
    )
    contributions = np.asarray(
        explainer.shap_values(explanation_input, check_additivity=False), dtype=float
    )
    base = np.asarray(explainer.expected_value, dtype=float)
    if contributions.shape != values.shape or base.size != 1:
        raise ValueError("TreeExplainer tek çıktılı PM2.5 regresyon açıklaması döndürmedi.")
    if not np.isfinite(contributions).all():
        raise ValueError("SHAP katkıları sonlu sayılar olmalı.")
    base_values = np.full(len(positions), base.item())
    max_error = _check_close(
        base_values + contributions.sum(axis=1), predictions,
        "SHAP additivity kontrolü başarısız.",
    )
    importance = _ordered_importance(pd.DataFrame({
        "feature": names, "mean_abs_shap": np.abs(contributions).mean(axis=0),
    }), "mean_abs_shap")
    return ShapAnalysisResult(
        contributions, base_values, values, tuple(names), importance, predictions, positions,
        len(positions), "all" if len(positions) == matrix.shape[0] else "random_without_replacement",
        random_state, split, method, 0 if background_values is None else len(background_values),
        True, max_error,
    )


def _top_count(top_n: int, count: int) -> int:
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n pozitif bir tamsayı olmalı.")
    return min(top_n, count)


def plot_shap_summary(result: ShapAnalysisResult, *, top_n: int = 15) -> Figure:
    """İşaretli SHAP katkılarını ortalama mutlak önem sırasıyla gösterir."""
    names = result.importance["feature"].head(_top_count(top_n, len(result.feature_names)))
    figure = _new_figure()
    figure.set_size_inches(9, max(3.5, 1.5 + 0.42 * len(names)))
    ax = figure.subplots()
    for row, name in enumerate(names):
        values = result.shap_values[:, result.feature_names.index(name)]
        span = np.ptp(values)
        bins = (
            np.rint(30 * (values - values.min()) / span).astype(int)
            if span else np.zeros(len(values), dtype=int)
        )
        offsets = np.zeros(len(values))
        for bin_number in np.unique(bins):
            members = np.flatnonzero(bins == bin_number)
            if len(members) > 1:
                extent = min(0.34, 0.035 * (len(members) - 1))
                offsets[members] = np.linspace(-extent, extent, len(members))
        ax.scatter(values, row + offsets, s=14, alpha=0.65, color="#286B9E")
    ax.axvline(0, color="0.4", linewidth=0.8)
    ax.set(yticks=np.arange(len(names)), yticklabels=names, xlabel="SHAP katkısı (µg/m³)",
           title="SHAP özet grafiği")
    ax.invert_yaxis()
    return figure


def plot_shap_bar(result: ShapAnalysisResult, *, top_n: int = 15) -> Figure:
    """Ortalama mutlak SHAP değerlerini yatay çubuklarla gösterir."""
    return _importance_bars(
        result.importance, "mean_abs_shap", top_n=top_n,
        title="SHAP · Genel özellik önemi", xlabel="Ortalama mutlak SHAP (µg/m³)",
    )


def plot_shap_waterfall(
    result: ShapAnalysisResult, *, row_position: int, top_n: int = 10
) -> Figure:
    """Orijinal X satır konumu için baz değerden tahmine katkıları gösterir."""
    if not isinstance(row_position, (int, np.integer)) or isinstance(row_position, bool):
        raise ValueError("row_position açıklanan bir özgün satır konumu olmalı.")
    matches = np.flatnonzero(result.row_positions == row_position)
    if matches.size != 1:
        raise ValueError("row_position açıklanan örneklemde bulunamadı.")
    row = matches.item()
    values = result.shap_values[row]
    order = np.argsort(-np.abs(values), kind="stable")
    limit = _top_count(top_n, len(order))
    shown, remaining = order[:limit], order[limit:]
    labels = [result.feature_names[index] for index in shown]
    effects = values[shown]
    if len(remaining):
        labels.append(f"Diğer özellikler ({len(remaining)})")
        effects = np.r_[effects, values[remaining].sum()]
    base, prediction = result.base_values[row], result.predictions[row]
    starts = base + np.r_[0.0, np.cumsum(effects[:-1])]
    figure = _new_figure()
    figure.set_size_inches(9, max(3.5, 1.5 + 0.42 * len(labels)))
    ax = figure.subplots()
    rows = np.arange(len(labels))
    colors = np.where(effects >= 0, "#AF493E", "#286B9E")
    ax.barh(rows, effects, left=starts, color=colors, alpha=0.85)
    for index, (start, effect) in enumerate(zip(starts, effects, strict=True)):
        ax.annotate(f"{effect:+.2f}", (start + effect, index),
                    xytext=(3 if effect >= 0 else -3, 0), textcoords="offset points",
                    ha="left" if effect >= 0 else "right", va="center")
    ax.axvline(base, color="0.45", linestyle="--", label=f"Baz = {base:.3f}")
    ax.axvline(prediction, color="0.2", linestyle=":", label=f"Tahmin = {prediction:.3f}")
    ax.set(yticks=rows, yticklabels=labels, xlabel="PM2.5 tahmini (µg/m³)",
           title=f"SHAP waterfall · Satır {row_position}")
    ax.invert_yaxis()
    ax.legend(loc="best")
    return figure
