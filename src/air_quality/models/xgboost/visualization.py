"""Saatlik ve 24 saatlik XGBoost değerlendirme grafikleri."""

import re
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .evaluation import _LEVELS, _paired_values, _station_hours, evaluate_regression
from .exports import _ensure_new, _publish, _validate_run
from .rolling_evaluation import _evaluation_split


_PM25_UNIT = "PM2.5 (µg/m³)"
_GRAPH_TYPES = (
    "actual_vs_predicted", "timeseries", "residuals", "confusion_matrix",
    "feature_importance", "permutation_importance",
    "shap_summary", "shap_bar", "shap_waterfall",
)


def _new_figure() -> Figure:
    figure = Figure(figsize=(8, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def plot_actual_vs_predicted(y_true, y_pred, *, metric: str | None = None) -> Figure:
    """Ham değerleri çizer. İstenirse RMSE veya R² bilgisi ekler."""
    actual, predicted = _paired_values(y_true, y_pred)
    if metric not in (None, "rmse", "r2"):
        raise ValueError("metric 'rmse', 'r2' veya None olmalı.")
    figure = _new_figure()
    ax = figure.subplots()
    ax.scatter(actual, predicted, s=18, alpha=0.55)
    limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    if limits[0] == limits[1]:
        limits = [float(limits[0]) - 0.5, float(limits[1]) + 0.5]
    ax.plot(limits, limits, linestyle="--", color="0.35", label="y=x")
    ax.set(xlabel=f"Gerçek {_PM25_UNIT}", ylabel=f"Tahmin edilen {_PM25_UNIT}",
           title="Gerçek ve tahmin edilen PM2.5")
    ax.legend()
    if metric is not None:
        value = evaluate_regression(actual, predicted)[metric]
        label = "RMSE" if metric == "rmse" else "R²"
        text = "tanımsız" if value is None else f"{value:.3f}"
        unit = " µg/m³" if metric == "rmse" and value is not None else ""
        ax.text(0.03, 0.97, f"{label} = {text}{unit}", transform=ax.transAxes, va="top")
    return figure


def plot_residuals(y_true, y_pred, *, bins=30) -> Figure:
    """Ham tahmin hatalarının (y_pred - y_true) histogramını çizer."""
    actual, predicted = _paired_values(y_true, y_pred)
    errors = predicted.astype(float) - actual.astype(float)
    figure = _new_figure()
    ax = figure.subplots()
    ax.hist(errors, bins=bins, edgecolor="white")
    ax.axvline(0, color="0.35", linestyle="--")
    ax.set(xlabel="Tahmin hatası · y_pred - y_true (µg/m³)",
           ylabel="Gözlem sayısı", title="PM2.5 tahmin hatalarının dağılımı")
    return figure


def _period_bound(value, *, end: bool) -> pd.Timestamp | None:
    if value is None:
        return None
    date_only = (
        isinstance(value, date) and not isinstance(value, datetime)
        or isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
    )
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError) as error:
        raise ValueError("Dönem sınırı geçerli bir tarih veya zaman damgası olmalı.") from error
    if pd.isna(stamp) or stamp.tz is not None:
        raise ValueError("Dönem sınırı geçerli ve saat dilimsiz olmalı.")
    return stamp.replace(hour=23, minute=59, second=59) if end and date_only else stamp


def _station_series(
    metadata: pd.DataFrame, station: str, time_column: str, split: str | None, start, end
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    stations, hours = _station_hours(metadata, time_column)
    if split is not None or "split" in metadata:
        _evaluation_split(metadata, split)
    start = _period_bound(start, end=False)
    end = _period_bound(end, end=True)
    if start is not None and end is not None and start > end:
        raise ValueError("Başlangıç bitişten sonra olamaz.")
    selected = stations == station
    if start is not None:
        selected &= hours >= start
    if end is not None:
        selected &= hours <= end
    positions = np.flatnonzero(selected)
    if positions.size == 0:
        raise ValueError("Seçilen istasyon ve dönem için gözlem bulunamadı.")
    positions = positions[hours[positions].argsort()]
    return positions, hours[positions]


def _plot_timeseries(station: str, hours: pd.DatetimeIndex, actual, predicted, scale: str) -> Figure:
    series = pd.DataFrame({"Gerçek": actual, "Tahmin": predicted}, index=hours)
    # Her boşlukta tek bir eksik saat, uzun aralıklar için de çizgiyi keser.
    gaps = np.diff(hours.to_numpy()) > np.timedelta64(1, "h")
    gap_hours = hours[:-1][gaps].to_numpy() + np.timedelta64(1, "h")
    series = series.reindex(hours.union(pd.DatetimeIndex(gap_hours)))
    figure = _new_figure()
    ax = figure.subplots()
    for name in series:
        ax.plot(series.index, series[name], marker=".", markersize=3, label=name)
    ax.set(title=f"{station} · {scale} PM2.5", xlabel="Zaman", ylabel=_PM25_UNIT)
    ax.legend()
    figure.autofmt_xdate()
    return figure


def plot_station_timeseries(
    metadata: pd.DataFrame,
    y_true,
    y_pred,
    *,
    station: str,
    start=None,
    end=None,
    time_column: str = "datetime",
    split: str | None = None,
) -> Figure:
    """Tek istasyonun saatlik değerlerini kronolojik sırayla çizer.

    Metadata ve değerler konumsal olarak hizalı, tek bir bölüme ait olmalıdır.
    Varsa bölüm etiketi doğrulanır. Saat boşlukları çizgiyi keser. Tarih
    biçiminde verilen bitiş sınırında o günün bütün saatleri dahildir.
    """
    actual, predicted = _paired_values(y_true, y_pred)
    if len(metadata) != len(actual):
        raise ValueError("Metadata, y_true ve y_pred aynı sayıda satır içermeli.")
    positions, hours = _station_series(metadata, station, time_column, split, start, end)
    return _plot_timeseries(station, hours, actual[positions], predicted[positions], "Saatlik")


def plot_rolling_station_timeseries(
    windows: pd.DataFrame, *, station: str, start=None, end=None, split: str | None = None
) -> Figure:
    """Rolling değerlendirme tablosundaki geçerli 24 saatlik ortalamaları çizer."""
    required = {"is_valid", "y_true_24h", "y_pred_24h"}
    if not required <= set(windows):
        raise ValueError("24 saatlik değerlendirme tablosu gerekli.")
    positions, hours = _station_series(windows, station, "datetime", split, start, end)
    rows = windows.iloc[positions]
    flags = rows["is_valid"]
    if not pd.api.types.is_bool_dtype(flags) or flags.isna().any():
        raise ValueError("is_valid eksiksiz boolean değerler içermeli.")
    valid = flags.to_numpy(dtype=bool)
    if not valid.any():
        raise ValueError("Seçilen istasyon ve dönemde geçerli 24 saatlik pencere bulunamadı.")
    actual, predicted = _paired_values(rows["y_true_24h"][valid], rows["y_pred_24h"][valid])
    actual_line = np.full(len(rows), np.nan)
    predicted_line = np.full(len(rows), np.nan)
    actual_line[valid], predicted_line[valid] = actual, predicted
    return _plot_timeseries(station, hours, actual_line, predicted_line, "24 saatlik ortalama")


def plot_confusion_matrix(air_quality_metrics: Mapping | None, *, aggregation: str = "hourly") -> Figure:
    """Değerlendirme sonucundaki 0–5 sıralı gerçek/tahmin sayılarını çizer."""
    if aggregation not in ("hourly", "24h"):
        raise ValueError("aggregation 'hourly' veya '24h' olmalı.")
    if not isinstance(air_quality_metrics, Mapping) or "confusion_matrix" not in air_quality_metrics:
        raise ValueError("Çizilecek bir sınıflandırma sonucu bulunamadı.")
    matrix = np.asarray(air_quality_metrics["confusion_matrix"])
    if matrix.shape != (6, 6) or matrix.dtype.kind not in "iu" or (matrix < 0).any():
        raise ValueError("Karışıklık matrisi 6×6 boyutlu ve negatif olmayan tamsayılar içermeli.")
    figure = _new_figure()
    ax = figure.subplots()
    heatmap = ax.imshow(matrix, cmap="Blues")
    figure.colorbar(heatmap, ax=ax, label="Gözlem sayısı")
    threshold = matrix.max() / 2
    for actual in _LEVELS:
        for predicted in _LEVELS:
            count = matrix[actual, predicted]
            ax.text(predicted, actual, str(count), ha="center", va="center",
                    color="white" if count > threshold else "black")
    scale = "Saatlik" if aggregation == "hourly" else "24 saatlik"
    ax.set(title=f"{scale} PM2.5 seviye matrisi", xlabel="Tahmin edilen sınıf", ylabel="Gerçek sınıf",
           xticks=_LEVELS, yticks=_LEVELS)
    return figure


def save_figure(
    figure: Figure,
    *,
    run_id: str,
    scenario: str,
    split: str,
    plot_type: str,
    aggregation: str = "hourly",
    variant: str | None = None,
    output_dir: str | Path = "results/figures",
    dpi: int = 300,
) -> Path:
    """Grafiği PNG olarak kaydeder ve bu modülün ürettiği figürü temizler.

    24 saatlik grafikler için `aggregation="24h"` kullanılmalıdır. Aynı
    deneyde farklı istasyonlar veya dönemler için güvenli ve benzersiz bir
    `variant` (örneğin istasyon ve tarih) verilmelidir.
    """
    _validate_run(run_id, scenario)
    if split not in ("validation", "test"):
        raise ValueError("split 'validation' veya 'test' olmalı.")
    if plot_type not in _GRAPH_TYPES or aggregation not in ("hourly", "24h"):
        raise ValueError("Grafik türü veya zaman ölçeği geçersiz.")
    if variant is not None and (
        not isinstance(variant, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", variant)
    ):
        raise ValueError("variant harf, rakam, alt çizgi veya tire içermeli.")
    if not isinstance(dpi, int) or isinstance(dpi, bool) or dpi <= 0:
        raise ValueError("dpi pozitif bir tamsayı olmalı.")
    parts = [run_id, split, plot_type]
    if aggregation == "24h":
        parts.append("24h")
    filename = "_".join(parts)
    if variant is not None:
        filename += f"__{variant}"
    root = Path(output_dir)
    path = root / f"{filename}.png"
    _ensure_new(root, path)
    root.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=root) as directory:
            staged = Path(directory) / "figure.png"
            figure.savefig(staged, format="png", dpi=dpi)
            _publish(((staged, path),))
    finally:
        figure.clear()
    return path
