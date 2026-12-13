"""Kaydedilmiş XGBoost validation çıktılarından rapor grafikleri üretir."""

import argparse
import ast
import json
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from PIL import Image

from . import visualization as viz
from .evaluation import evaluate_air_quality, evaluate_by_station_and_hour, evaluate_regression
from .rolling_evaluation import evaluate_rolling_averages


DEFAULT_OUTPUT = Path("results/figures/xgboost_common_validation_v1")
METRICS = Path("results/metrics")
PREDICTIONS = Path("results/predictions")
RUNS = tuple(
    (scenario, variant, f"xgboost_{scenario}_common_{variant}_v1")
    for scenario in ("S1", "S2") for variant in ("baseline", "tuned")
)
LABELS = ("S1 Baseline", "S1 Tuned", "S2 Baseline", "S2 Tuned")
KEYS = ["station", "timestamp"]
PALETTE = {"S1": "#195881", "S2": "#147869", "actual": "#25354B", "accent": "#AD5808"}
DPI = 300
CLASS_POLICY = "shared_upper_inclusive"
FOOTER = "Validation  |  Sınıf politikası geçici (shared_upper_inclusive)"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlepad": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": "#25354B", "text.color": "#25354B",
    "xtick.color": "#25354B", "ytick.color": "#25354B", "figure.facecolor": "white",
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": DPI,
}


def _load_sources():
    sources = {}

    def content(path):
        data = path.read_bytes()
        sources[path.as_posix()] = sha256(data).hexdigest()
        return data

    def csv(path, **kwargs):
        return pd.read_csv(BytesIO(content(path)), float_precision="round_trip", **kwargs)

    comparison = csv(METRICS / "xgboost_validation_comparison.csv").set_index("run_id", verify_integrity=True)
    selection = json.loads(content(METRICS / "xgboost_model_selection.json"))
    if set(comparison.index) != {run_id for _, _, run_id in RUNS}:
        raise ValueError("Karşılaştırma CSV'si dört beklenen validation koşusunu içermeli.")
    frames, rolling, metrics, cv_tables = {}, {}, [], {}
    reference = None
    reference_windows = None
    for scenario, variant, run_id in RUNS:
        metrics_path = METRICS / f"{run_id}_validation.json"
        record = json.loads(content(metrics_path))
        row = comparison.loc[run_id]
        if (
            (record["run_id"], record["scenario"], record["split"]) != (run_id, scenario, "validation")
            or (row.scenario, row.model_variant) != (scenario, variant)
            or record["prediction_policy"] != "clip_zero"
            or record["policies"]["class_conversion"] != CLASS_POLICY
            or record["experiment"]["class_metrics_provisional"] is not True
            or record["rolling_24h"]["min_periods"] != 18
        ):
            raise ValueError(f"Validation kimliği veya değerlendirme politikası uyuşmuyor: {run_id}")
        frame = csv(PREDICTIONS / f"{run_id}_validation.csv", parse_dates=["timestamp"])
        raw = csv(PREDICTIONS / f"{run_id}_validation_raw.csv", parse_dates=["timestamp"])
        frame = frame.sort_values(KEYS, ignore_index=True)
        raw = raw.sort_values(KEYS, ignore_index=True)
        if frame.duplicated(KEYS).any() or len(frame) != record["n_samples"]:
            raise ValueError(f"Validation anahtarları yineleniyor veya satır sayısı farklı: {run_id}")
        pd.testing.assert_frame_equal(frame[KEYS], raw[KEYS], check_exact=True)
        np.testing.assert_array_equal(frame.y_pred, raw.y_pred_raw.clip(0))
        observed = frame[KEYS + ["y_true"]]
        if reference is None:
            reference = observed
        pd.testing.assert_frame_equal(observed, reference, check_exact=True)

        result = evaluate_rolling_averages(
            frame, frame.y_true, raw.y_pred_raw, time_column="timestamp", split="validation",
            min_periods=18, prediction_policy="clip_zero", class_policy=CLASS_POLICY,
        )
        windows = result.windows[["station", "datetime", "n_paired_hours", "is_valid", "y_true_24h"]]
        if reference_windows is None:
            reference_windows = windows
        pd.testing.assert_frame_equal(reference_windows, windows, check_exact=True)
        if (result.valid_windows, result.total_observations) != (row.rolling_valid_windows, row.validation_observations):
            raise ValueError(f"Rolling kapsamı uyuşmuyor: {run_id}")
        np.testing.assert_allclose(
            result.coverage_ratio, [row.rolling_coverage_ratio, record["rolling_24h"]["coverage_ratio"]],
            rtol=1e-10, atol=1e-12,
        )
        for scale, regression, quality, saved in (
            ("hourly", evaluate_regression(frame.y_true, frame.y_pred),
             evaluate_air_quality(frame.y_true, frame.y_pred, class_policy=CLASS_POLICY), record),
            ("rolling", result.regression_metrics, result.air_quality_metrics, record["rolling_24h"]),
        ):
            for key in ("rmse", "mae", "r2"):
                np.testing.assert_allclose(
                    regression[key], [saved["regression_metrics"][key], row[f"{scale}_{key}"]],
                    rtol=1e-10, atol=1e-12,
                )
            for key in ("accuracy", "macro_f1"):
                np.testing.assert_allclose(
                    quality[key], [saved["air_quality_metrics"][key], row[f"{scale}_{key}"]],
                    rtol=1e-10, atol=1e-12,
                )
            np.testing.assert_array_equal(quality["confusion_matrix"], saved["air_quality_metrics"]["confusion_matrix"])
        frames[(scenario, variant)] = frame
        rolling[(scenario, variant)] = result
        metrics.append(record)
        for key in ("training_seconds", "optimization_seconds", "prediction_seconds"):
            if record[key] is None:
                if not pd.isna(row[key]):
                    raise ValueError(f"Uygulanmayan süre dolu: {run_id}, {key}")
            else:
                np.testing.assert_allclose(record[key], row[key], rtol=1e-10)

        chosen = selection["scenarios"][scenario]
        if bool(row.selected) != (chosen["run_id"] == run_id) or bool(row.selected) != (variant == "tuned"):
            raise ValueError(f"Seçim kaydı beklenen tuned koşusuyla uyuşmuyor: {run_id}")
        if variant == "tuned":
            if chosen["validation_metrics"] != {"path": metrics_path.as_posix(), "sha256": sources[metrics_path.as_posix()]}:
                raise ValueError(f"Seçilen validation kaydının kimliği uyuşmuyor: {run_id}")
            np.testing.assert_allclose(chosen["validation_rmse"], row.hourly_rmse, rtol=1e-10)
            cv_path = Path(chosen["cv_results"]["path"])
            if cv_path != Path("artifacts") / run_id / "cv_results.csv":
                raise ValueError(f"CV yolu seçilen koşuya ait değil: {run_id}")
            cv = csv(cv_path)
            if sources[cv_path.as_posix()] != chosen["cv_results"]["sha256"] or len(cv) != 12:
                raise ValueError(f"CV dosyasının SHA256 değeri veya aday sayısı uyuşmuyor: {run_id}")
            folds = cv[[f"split{i}_test_score" for i in range(3)]].to_numpy()
            np.testing.assert_allclose(folds.mean(axis=1), cv.mean_test_score, atol=1e-12)
            np.testing.assert_allclose(folds.std(axis=1), cv.std_test_score, atol=1e-12)
            np.testing.assert_array_equal(cv.mean_test_score.rank(ascending=False, method="min"), cv.rank_test_score)
            best = cv.loc[cv["rank_test_score"].eq(1)]
            if len(best) != 1 or ast.literal_eval(best.iloc[0]["params"]) != chosen["cv_results"]["best_params"]:
                raise ValueError(f"En iyi CV adayı seçim kaydıyla uyuşmuyor: {run_id}")
            np.testing.assert_allclose(-best.iloc[0].mean_test_score, chosen["cv_results"]["best_cv_rmse"], atol=1e-12)
            cv_tables[scenario] = cv
    return comparison.loc[[run_id for _, _, run_id in RUNS]], frames, rolling, metrics, cv_tables, sources


def _figure(width, height):
    figure = viz._new_figure()
    figure.set_size_inches(width, height)
    return figure


def _save(figure, path, title, *, note=None):
    figure.suptitle(title, fontsize=15, fontweight="bold")
    figure.supxlabel(
        f"{FOOTER}\n{note}" if note else FOOTER, x=0.012, ha="left", fontsize=8.5,
    )
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    bounds = [ax.get_tightbbox(renderer) for ax in figure.axes]
    bounds.extend(item.get_window_extent(renderer) for item in figure.texts)
    if any(
        box.x0 < -1 or box.y0 < -1 or box.x1 > figure.bbox.width + 1 or box.y1 > figure.bbox.height + 1
        for box in bounds if box is not None
    ):
        raise ValueError(f"Grafik etiketi tuval sınırını aşıyor: {path.name}")
    figure.savefig(path, format="png", dpi=DPI)
    figure.clear()
    with Image.open(path) as png:
        if png.format != "PNG" or any(abs(value - DPI) > 0.1 for value in png.info["dpi"]):
            raise ValueError(f"PNG veya DPI kaydı geçersiz: {path.name}")
        png.verify()


def _grid(ax, *, axis="x"):
    ax.grid(axis=axis, color="#DDE5ED", linewidth=0.8)


def _bars(ax, values, title, unit, *, maximum, percent=False):
    ax.set(yticks=range(4), yticklabels=LABELS, xlim=(0, maximum), title=title, xlabel=unit)
    ax.set_ylim(3.5, -0.5)
    _grid(ax)
    if percent:
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for i, ((scenario, variant, _), value) in enumerate(zip(RUNS, values)):
        if pd.isna(value):
            ax.text(maximum * 0.025, i, "Uygulanmadı", va="center", fontsize=9, color="#526378")
            continue
        color = PALETTE[scenario]
        ax.barh(
            i, value, height=0.62, color=color if variant == "tuned" else "white",
            edgecolor=color, hatch=None if variant == "tuned" else "////", linewidth=1,
        )
        label = f"%{value * 100:.1f}" if percent else f"{value:.3f}" if unit != "µg/m³" else f"{value:.2f}"
        ax.text(value + maximum * 0.018, i, label.replace(".", ","), va="center", fontsize=9)


def _comparison_figures(output, summary):
    panels = (
        ("01_rmse.png", "PM2.5 tahmin hatası · RMSE",
         (("hourly_rmse", "Saatlik", "µg/m³"), ("rolling_rmse", "24 saatlik ortalama", "µg/m³")), True),
        ("02_mae_r2.png", "PM2.5 tahmin performansı · MAE ve R²",
         (("hourly_mae", "Saatlik MAE", "µg/m³"), ("rolling_mae", "24 saatlik MAE", "µg/m³"),
          ("hourly_r2", "Saatlik R²", "R²"), ("rolling_r2", "24 saatlik R²", "R²")), False),
        ("03_accuracy.png", "PM2.5 seviye doğruluğu",
         (("hourly_accuracy", "Saatlik", "Doğruluk"), ("rolling_accuracy", "24 saatlik ortalama", "Doğruluk")), True),
        ("04_macro_f1.png", "PM2.5 seviyeleri · Makro F1",
         (("hourly_macro_f1", "Saatlik", "Makro F1"), ("rolling_macro_f1", "24 saatlik ortalama", "Makro F1")), True),
        ("05_times.png", "Eğitim ve tahmin süreleri",
         (("training_seconds", "Eğitim / son refit", "Saniye"),
          ("optimization_seconds", "Optimizasyon", "Saniye"),
          ("prediction_seconds", "Validation tahmini", "Saniye")), False),
    )
    for filename, title, definitions, common_limit in panels:
        count = len(definitions)
        cols = 3 if count == 3 else 2
        figure = _figure(14.2 if count == 3 else 11.2, 7.3 if count == 4 else 4.35)
        axes = figure.subplots(2 if count == 4 else 1, cols).flat
        for axis, (column, heading, unit) in zip(axes, definitions):
            percent = unit == "Doğruluk"
            if percent or unit in ("Makro F1", "R²"):
                maximum = 1.15
            elif common_limit or count == 4:
                maximum = 1.22 * max(summary[c].max() for c, _, other_unit in definitions if other_unit == unit)
            else:
                maximum = 1.23 * summary[column].max()
            _bars(axis, summary[column], heading, unit, maximum=maximum, percent=percent)
            if percent or unit in ("Makro F1", "R²"):
                axis.set_xticks(np.linspace(0, 1, 6))
        note = "Taralı çubuk: Baseline   |   Dolu çubuk: Tuned"
        if count == 3:
            note += "   |   Optimizasyon süresi son refit süresini içerir."
        elif "24 saat" in " ".join(p[1] for p in definitions):
            note += "   |   24 saatlik geriye dönük pencere · en az 18 eşleşmiş saat."
        _save(figure, output / filename, title, note=note)


def _period(frames):
    # Ortak anahtarlar zaten doğrulandı. Seçimde yalnızca istasyon adı ve takvim kullanılır.
    reference = frames[("S1", "tuned")]
    station = sorted(reference.station.unique())[0]
    first = reference.timestamp.min()
    start = first.normalize() + timedelta(days=(-first.weekday()) % 7)
    if start < first:
        start += timedelta(days=7)
    end = start + timedelta(days=7, hours=-1)
    if end > reference.timestamp.max():
        raise ValueError("Validation döneminde ilk tam takvim haftası yok.")
    return station, start, end


def _style_series(figure, color, start, end, upper):
    ax = figure.axes[0]
    ax.set_title("", loc="center")
    for line, shade, pattern in zip(ax.lines, (PALETTE["actual"], color), ("-", "--")):
        line.set(color=shade, linestyle=pattern, linewidth=1.45, markersize=2.5)
    ax.set(xlim=(start, end), ylim=(0, upper), xlabel="Yerel takvim saati (gün.ay)")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.tick_params(axis="x", labelrotation=0)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("center")
    ax.legend(loc="upper right")
    _grid(ax, axis="both")


def _tuned_figures(output, chosen, windows, metrics, station, start, end, bins):
    maximum = max(frame[["y_true", "y_pred"]].max().max() for frame in chosen.values())
    histogram_top = max(np.histogram(frame.y_pred - frame.y_true, bins=bins)[0].max() for frame in chosen.values())
    detail_bins = np.arange(-100, 105, 5)
    detail_top = max(
        np.histogram(frame.y_pred - frame.y_true, bins=detail_bins)[0].max() for frame in chosen.values()
    )
    hourly_top = max(frame.loc[
        frame.station.eq(station) & frame.timestamp.between(start, end), ["y_true", "y_pred"]
    ].max().max() for frame in chosen.values())
    rolling_top = max(result.windows.loc[
        result.windows.station.eq(station) & result.windows.datetime.between(start, end) & result.windows.is_valid,
        ["y_true_24h", "y_pred_24h"]
    ].max().max() for result in windows.values())
    for scenario, frame in chosen.items():
        record = metrics[scenario]
        result = windows[scenario]
        color = PALETTE[scenario]
        prefix = f"{scenario.lower()}_tuned"
        fig = viz.plot_actual_vs_predicted(frame.y_true, frame.y_pred, metric="rmse")
        fig.set_size_inches(7.4, 6.4)
        ax = fig.axes[0]
        ax.set(title="", xlim=(0, maximum * 1.02), ylim=(0, maximum * 1.02), aspect="equal")
        ax.collections[0].set(color=color, alpha=0.16, sizes=[5], linewidth=0)
        ax.lines[0].set_data([0, maximum], [0, maximum])
        ax.lines[0].set_label("Birebir eşleşme")
        ax.legend(loc="lower right")
        _grid(ax, axis="both")
        _save(fig, output / f"{prefix}_01_scatter.png", f"{scenario} Tuned · Gerçek ve tahmin edilen PM2.5",
              note=f"{len(frame):,}".replace(",", ".") + " saatlik gözlem · tüm gözlemler gösteriliyor.")

        fig = viz.plot_residuals(frame.y_true, frame.y_pred, bins=bins)
        ax = fig.axes[0]
        fig.set_size_inches(11.2, 4.65)
        grid = fig.add_gridspec(1, 2)
        ax.set_subplotspec(grid[0])
        ax.set(title="Tam dağılım", ylim=(0, histogram_top * 1.07), xlim=(bins[0], bins[-1]))
        for bar in ax.patches:
            bar.set_facecolor(color)
        _grid(ax, axis="y")
        detail = fig.add_subplot(grid[1])
        errors = frame.y_pred - frame.y_true
        detail.hist(errors, bins=detail_bins, color=color, edgecolor="white")
        detail.axvline(0, color="0.35", linestyle="--")
        detail.set(title="Sıfır çevresi", xlabel="Tahmin hatası (µg/m³)", ylabel="Gözlem sayısı",
                   xlim=(detail_bins[0], detail_bins[-1]), ylim=(0, detail_top * 1.07))
        _grid(detail, axis="y")
        outside = int((~errors.between(detail_bins[0], detail_bins[-1])).sum())
        _save(fig, output / f"{prefix}_02_residuals.png", f"{scenario} Tuned · Saatlik tahmin hataları",
              note=f"Hata = kırpılmış tahmin − gerçek · yakın görünüm ±100 µg/m³ · bu aralığın dışında {outside} gözlem.")

        fig = viz.plot_station_timeseries(
            frame, frame.y_true, frame.y_pred, station=station, start=start, end=end,
            time_column="timestamp", split="validation",
        )
        fig.set_size_inches(11.3, 4.5)
        fig.axes[0].set_title(f"{station} · {start:%d.%m.%Y}–{end:%d.%m.%Y}", loc="left")
        _style_series(fig, color, start, end, hourly_top * 1.10)
        _save(fig, output / f"{prefix}_03_hourly.png", f"{scenario} Tuned · Saatlik PM2.5 zaman serisi",
              note="İlk alfabetik istasyon · ilk tam Pazartesi–Pazar haftası · eksik saatlerde çizgi kesilir.")

        fig = viz.plot_rolling_station_timeseries(result.windows, station=station, start=start, end=end, split="validation")
        fig.set_size_inches(11.3, 4.5)
        fig.axes[0].set_title(f"{station} · {start:%d.%m.%Y}–{end:%d.%m.%Y}", loc="left")
        _style_series(fig, color, start, end, rolling_top * 1.10)
        _save(fig, output / f"{prefix}_04_rolling.png", f"{scenario} Tuned · 24 saatlik hareketli ortalama",
              note="Geriye dönük 24 saat · en az 18 eşleşmiş saat · ortalamalar tüm validation üzerinde hesaplandı.")

        for index, scale, heading, quality in (
            (5, "hourly", "Saatlik", record["air_quality_metrics"]),
            (6, "24h", "24 saatlik ortalama", record["rolling_24h"]["air_quality_metrics"]),
        ):
            all_quality = [
                item["air_quality_metrics"] if scale == "hourly" else item["rolling_24h"]["air_quality_metrics"]
                for item in metrics.values()
            ]
            vmax = max(np.asarray(item["confusion_matrix"]).max() for item in all_quality)
            fig = viz.plot_confusion_matrix(quality, aggregation=scale)
            fig.set_size_inches(7.4, 6.0)
            ax = fig.axes[0]
            ax.set_title("")
            ax.images[0].set_clim(0, vmax)
            for annotation in ax.texts:
                annotation.set_color("white" if int(annotation.get_text()) > vmax / 2 else "#17293A")
            _save(fig, output / f"{prefix}_{index:02d}_confusion_{scale}.png",
                  f"{scenario} Tuned · {heading} seviye karışıklık matrisi",
                  note="Hücreler gözlem sayısıdır · aynı zaman ölçeğinde iki modelin renk aralığı ortaktır.")

        fig = _figure(10.8, 4.55)
        for ax, heading, quality in zip(
            fig.subplots(1, 2), ("Saatlik", "24 saatlik ortalama"),
            (record["air_quality_metrics"], record["rolling_24h"]["air_quality_metrics"]),
        ):
            for field, label, shade, marker in (
                ("precision", "Precision", PALETTE["S1"], "o"),
                ("recall", "Recall", PALETTE["accent"], "s"),
                ("f1", "F1", PALETTE["S2"], "D"),
            ):
                ax.plot(range(6), [quality["per_class"][str(i)][field] for i in range(6)],
                        color=shade, marker=marker, linewidth=1.7, markersize=5, label=label)
            ax.set(title=heading, xlabel="PM2.5 seviyesi", ylabel="Skor", xticks=range(6), ylim=(0, 1.04))
            _grid(ax, axis="y")
        fig.axes[0].legend(loc="lower right")
        _save(fig, output / f"{prefix}_07_class_scores.png", f"{scenario} Tuned · Sınıf bazlı performans",
              note="Precision, Recall ve F1 ayrı gösterilir · 24 saatlik kısım geçerli 18/24 pencereleri kapsar.")


def _station_figure(output, chosen):
    parts = []
    for scenario, frame in chosen.items():
        by_station, _ = evaluate_by_station_and_hour(frame, frame.y_true, frame.y_pred, time_column="timestamp")
        parts.append(by_station[["n_samples", "rmse", "mae"]].add_prefix(f"{scenario}_"))
    pd.testing.assert_series_equal(parts[0].S1_n_samples, parts[1].S2_n_samples, check_names=False)
    table = pd.concat(parts, axis=1).sort_index()
    table.index.name = "station"
    table.to_csv(output / "station_validation_metrics.csv", float_format="%.17g")
    fig = _figure(11.4, 7.0)
    for ax, metric in zip(fig.subplots(1, 2), ("rmse", "mae")):
        for i, scenario in enumerate(chosen):
            ax.barh(np.arange(len(table)) + (i - 0.5) * 0.32, table[f"{scenario}_{metric}"],
                    height=0.29, color=PALETTE[scenario], label=f"{scenario} Tuned")
        ax.set(title=metric.upper(), xlabel="µg/m³", yticks=range(len(table)), yticklabels=table.index)
        ax.invert_yaxis()
        _grid(ax)
    _save(fig, output / "06_station_errors.png", "İstasyon bazında saatlik PM2.5 hatası",
          note="Mavi: S1 Tuned   |   Yeşil: S2 Tuned   |   12 ortak istasyon · alfabetik sıra.")
    return table


def _cv_figures(output, cv_tables):
    upper = max((-cv.mean_test_score + cv.std_test_score).max() for cv in cv_tables.values()) * 1.08
    for scenario, cv in cv_tables.items():
        fig = _figure(10.0, 4.8)
        ax = fig.subplots()
        candidates = np.arange(1, len(cv) + 1)
        color = PALETTE[scenario]
        mean = -cv.mean_test_score
        best_index = int(cv.rank_test_score.idxmin())
        ax.errorbar(candidates, mean, yerr=cv.std_test_score, fmt="o", color=color,
                    capsize=4, label="Ortalama ± standart sapma")
        ax.scatter(best_index + 1, mean.iloc[best_index], marker="*", s=180, color=PALETTE["accent"],
                   zorder=4, label=f"En iyi aday · {best_index + 1}")
        ax.set(xlabel="CV aday numarası (CSV sırası)", ylabel="CV RMSE (µg/m³)", xlim=(0.5, 12.5),
               ylim=(0, upper), xticks=candidates)
        ax.legend(loc="upper right")
        _grid(ax, axis="y")
        _save(fig, output / f"{scenario.lower()}_cv.png", f"{scenario} Tuned · Üç kronolojik CV validation katı",
              note="Optimizasyon dış train içindeki katlarda yapıldı · sapma katlar arasındadır.")


def _publish_figures(stage, output):
    # Hedefi üst dizinin erişim izinleriyle oluştur, geçici dizinin izinlerini taşıma.
    output.mkdir()
    created = []
    try:
        for source in sorted(stage.iterdir()):
            target = output / source.name
            with source.open("rb") as original, target.open("xb") as destination:
                created.append(target)
                copyfileobj(original, destination)
    except BaseException:
        for target in created:
            target.unlink()
        output.rmdir()
        raise


def generate_figures(output: Path) -> None:
    """Özgün validation dosyalarını salt okunur kullanıp yeni bir çıktı dizini oluşturur."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Çıktı dizini zaten var: {output}")
    summary, frames, rolling, metrics, cv_tables, sources = _load_sources()
    station, start, end = _period(frames)
    chosen = {s: frame for (s, variant), frame in frames.items() if variant == "tuned"}
    windows = {s: rolling[(s, "tuned")] for s in chosen}
    selected_metrics = {item["scenario"]: item for item in metrics if item["experiment"]["mode"] == "tune"}
    bins = np.histogram_bin_edges(
        np.concatenate([(f.y_pred - f.y_true).to_numpy() for f in chosen.values()]), bins=64,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp, mpl.rc_context(STYLE):
        stage = Path(temp) / "figures"
        stage.mkdir()
        _comparison_figures(stage, summary)
        _tuned_figures(stage, chosen, windows, selected_metrics, station, start, end, bins)
        table = _station_figure(stage, chosen)
        _cv_figures(stage, cv_tables)
        pngs = sorted(stage.glob("*.png"))
        if len(pngs) != 22 or len(table) != 12:
            raise ValueError("Beklenen grafik veya istasyon sayısı uyuşmuyor.")
        manifest = {
            "split": "validation", "run_ids": list(summary.index), "source_sha256": sources,
            "csv_float_precision": "round_trip", "prediction_policy": "clip_zero",
            "class_policy": CLASS_POLICY, "class_metrics_provisional": True,
            "n_observations_per_run": int(summary.validation_observations.iloc[0]),
            "rolling": {"window": "(t-24h,t]", "min_paired_hours": 18,
                        "valid_windows": int(summary.rolling_valid_windows.iloc[0]),
                        "coverage_ratio": float(summary.rolling_coverage_ratio.iloc[0])},
            "series_selection": {
                "rule": "İlk alfabetik istasyon ve validation dönemine bütünüyle giren ilk Pazartesi–Pazar haftası",
                "station": station, "start": str(start), "end_inclusive": str(end),
            },
            "scatter_sampling": "all", "residual_bin_edges": bins.tolist(),
            "residual_detail": {"limits_ug_m3": [-100, 100], "bin_width_ug_m3": 5},
            "palette": PALETTE, "png_dpi": DPI, "matplotlib_version": mpl.__version__,
            "cv_best_candidate_one_based": {s: int(cv.rank_test_score.idxmin()) + 1 for s, cv in cv_tables.items()},
            "generator": {"module": __spec__.name if __spec__ else __name__,
                          "sha256": sha256(Path(__file__).read_bytes()).hexdigest()},
            "outputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(stage.iterdir())},
        }
        (stage / "figure_sources.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
        _publish_figures(stage, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    generate_figures(args.output_dir)
    print(f"22 grafik, istasyon CSV'si ve kaynak manifestosu yazıldı — {args.output_dir}")


if __name__ == "__main__":
    main()
