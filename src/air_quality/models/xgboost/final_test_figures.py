"""Doğrulanmış XGBoost validation ve nihai test kayıtlarından PNG üretir."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from PIL import Image

from .evaluation import evaluate_air_quality, evaluate_by_station_and_hour, evaluate_regression
from .validation_figures import (
    CLASS_POLICY, DPI, KEYS, METRICS, PALETTE, PREDICTIONS, STYLE, _figure, _grid, _publish_figures,
)


DEFAULT_OUTPUT = Path("results/figures/xgboost_final_test_v1")
SCENARIOS = ("S1", "S2")
SCALES = (("hourly", "Saatlik"), ("rolling_24h", "24 saatlik ortalama"))
FOOTER = "XGBoost değerlendirme kapsamı  |  Linear Regression ve ekip başarı durumu beklemede"
TEST_HASHES = {
    "S1": (
        "0803a6bfb0a6b683093177eef5ec1074b95bac3f109a644b56df78e9afa3fe4e",
        "d195927b70a5617e4e9091680de5acc0ba37dc791890f8aae3897f3b63dd705b",
        "68b82b6baccc54ac6eba65cf0d7ae88c9264aa467868f88c89897671867cd913",
    ),
    "S2": (
        "e096a4483cd5a33733bcdb47e0f21c7f552f7b5ae4c49371948541e648f09805",
        "c76641e23f344f112df35fb2780a7dc71d0775b221ec1d34fa01cfe94adb1e8a",
        "7eadee47093d7e5abc2bae4b022cc487ac76eb080e8731af784f3436ca591c6a",
    ),
}


def _number(value, decimals=0):
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def _scale(record, scale):
    return record if scale == "hourly" else record["rolling_24h"]


def _load_sources():
    hashes = {}

    def read(path, expected=None):
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f"Kaynak SHA256 değeri uyuşmuyor: {path}")
        hashes[path.as_posix()] = digest
        return data

    def csv(path, expected=None, **kwargs):
        return pd.read_csv(BytesIO(read(path, expected)), float_precision="round_trip", **kwargs)

    protocol_path = METRICS / "xgboost_final_test_protocol.json"
    protocol = json.loads(read(protocol_path))
    selection = json.loads(read(METRICS / "xgboost_model_selection.json", protocol["selection_sha256"]))
    comparison = csv(METRICS / "xgboost_final_test_comparison.csv").set_index(
        ["scenario", "scale"], verify_integrity=True,
    )
    target = protocol["success_criterion"]["min_level_accuracy"]
    if (
        protocol["class_policy"] != CLASS_POLICY or protocol["prediction_policy"] != "clip_zero"
        or protocol["rolling"]["min_paired_hours"] != 18
        or protocol["success_criterion"]["accuracy_scale"] != "hourly" or target != 0.8
        or len(comparison) != 4
    ):
        raise ValueError("Grafik girdileri onaylı saatlik başarı ve rolling protokolüyle uyuşmuyor.")
    records, frames = {}, {}
    for scenario in SCENARIOS:
        selected = selection["scenarios"][scenario]
        run = selected["run_id"]
        if run != f"xgboost_{scenario}_common_tuned_v1":
            raise ValueError(f"Beklenen tuned model seçilmemiş: {scenario}")
        metrics_hash, prediction_hash, raw_hash = TEST_HASHES[scenario]
        validation = json.loads(read(METRICS / f"{run}_validation.json", selected["validation_metrics"]["sha256"]))
        test = json.loads(read(METRICS / f"{run}_test.json", metrics_hash))
        experiment = test["experiment"]
        if (
            experiment["approved_protocol"] != protocol
            or experiment["protocol_sha256"] != hashes[protocol_path.as_posix()]
            or experiment["team_common_coverage_verified"] is not False
            or experiment["project_success"]["status"] != "pending"
        ):
            raise ValueError(f"Nihai test protokol veya kapsam kaydı uyuşmuyor: {run}")
        for split, record in (("validation", validation), ("test", test)):
            if (
                (record["run_id"], record["scenario"], record["split"]) != (run, scenario, split)
                or record["prediction_policy"] != "clip_zero"
                or record["policies"]["class_conversion"] != CLASS_POLICY
                or record["rolling_24h"]["min_periods"] != 18
            ):
                raise ValueError(f"Deney kimliği veya sınıf politikası uyuşmuyor: {run} {split}")
            for scale, _ in SCALES:
                row = comparison.loc[(scenario, scale)]
                if (
                    row.run_id != run or row.project_success_status != "pending"
                    or row.linear_regression_comparison_status != "pending" or row.team_common_coverage_verified
                ):
                    raise ValueError(f"Karşılaştırma kapsamı uyuşmuyor: {run}/{scale}")
                actual = _scale(record, scale)
                np.testing.assert_allclose(
                    [row[f"{split}_rmse"], row[f"{split}_accuracy"]],
                    [actual["regression_metrics"]["rmse"], actual["air_quality_metrics"]["accuracy"]],
                    rtol=1e-12, atol=1e-12,
                )
                scored = record["n_samples"] if scale == "hourly" else actual["valid_windows"]
                if (row[f"{split}_observations"], row[f"{split}_scored_count"]) != (record["n_samples"], scored):
                    raise ValueError(f"Grafik gözlem sayısı uyuşmuyor: {run}/{split}/{scale}")
                np.testing.assert_allclose(row[f"{split}_coverage_ratio"], scored / record["n_samples"])
        frame = csv(PREDICTIONS / f"{run}_test.csv", prediction_hash, parse_dates=["timestamp"])
        raw = csv(PREDICTIONS / f"{run}_test_raw.csv", raw_hash, parse_dates=["timestamp"])
        frame = frame.sort_values(KEYS, ignore_index=True)
        raw = raw.sort_values(KEYS, ignore_index=True)
        if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any() or len(frame) != test["n_samples"]:
            raise ValueError(f"Nihai test gözlem anahtarları veya sayısı uyuşmuyor: {run}")
        pd.testing.assert_frame_equal(frame[KEYS], raw[KEYS], check_exact=True)
        np.testing.assert_array_equal(frame.y_pred, raw.y_pred_raw.clip(0))
        np.testing.assert_allclose(
            evaluate_regression(frame.y_true, frame.y_pred)["rmse"], test["regression_metrics"]["rmse"],
            rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_array_equal(
            evaluate_air_quality(frame.y_true, frame.y_pred, class_policy=CLASS_POLICY)["confusion_matrix"],
            test["air_quality_metrics"]["confusion_matrix"],
        )
        records[scenario] = {"validation": validation, "test": test}
        frames[scenario] = frame
    columns = KEYS + ["y_true"]
    pd.testing.assert_frame_equal(frames["S1"][columns], frames["S2"][columns], check_exact=True)
    return records, frames, hashes, target


def _save(figure, path, title, note):
    figure.suptitle(title, fontsize=15, fontweight="bold")
    figure.supxlabel(f"{FOOTER}\n{note}", x=0.014, ha="left", fontsize=8.5)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    bounds = [axis.get_tightbbox(renderer) for axis in figure.axes]
    bounds.extend(item.get_window_extent(renderer) for item in [*figure.texts, *figure.legends])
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


def _split_comparison(stage, records, target=None):
    accuracy = target is not None
    group = "air_quality_metrics" if accuracy else "regression_metrics"
    field = "accuracy" if accuracy else "rmse"
    maximum = 1.13 if accuracy else max(
        _scale(record, scale)[group][field]
        for splits in records.values() for record in splits.values() for scale, _ in SCALES
    ) * 1.16
    fig = _figure(11.4, 4.55)
    for ax, (scale, label) in zip(fig.subplots(1, 2), SCALES, strict=True):
        for i, scenario in enumerate(SCENARIOS):
            color = PALETTE[scenario]
            for j, split in enumerate(("validation", "test")):
                value = _scale(records[scenario][split], scale)[group][field]
                y = i + (j - 0.5) * 0.3
                ax.barh(y, value, height=0.25, color="white" if j == 0 else color,
                        edgecolor=color, hatch="////" if j == 0 else None)
                label_value = f"%{_number(value * 100, 1)}" if accuracy else _number(value, 2)
                ax.text(value + maximum * 0.014, y, label_value, va="center", fontsize=9,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15} if accuracy else None)
        ax.set(title=label, xlim=(0, maximum), ylim=(1.42, -0.42), yticks=(0, 1),
               yticklabels=("S1 Tuned", "S2 Tuned"), xlabel="Doğruluk" if accuracy else "RMSE (µg/m³)")
        _grid(ax)
        if accuracy:
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if accuracy and scale == "hourly":
            ax.axvline(target, color=PALETTE["accent"], linestyle="--", linewidth=1.5, zorder=1)
            ax.text(target, 1.34, f"%{_number(target * 100)} saatlik hedef", color=PALETTE["accent"],
                    fontsize=8.5, ha="center", va="center", backgroundcolor="white")
    filename = "02_validation_test_accuracy.png" if accuracy else "01_validation_test_rmse.png"
    title = "Validation ve test PM2.5 seviye doğruluğu" if accuracy else "Validation ve test PM2.5 tahmin hatası"
    _save(fig, stage / filename, title, "Taralı çubuk Validation · dolu çubuk Test · 24 saatlik pencere geriye dönüktür.")


def _confusion(stage, records, scale, label, filename):
    matrices = [
        np.asarray(_scale(records[s]["test"], scale)["air_quality_metrics"]["confusion_matrix"])
        for s in SCENARIOS
    ]
    if any(matrix.shape != (6, 6) or matrix.dtype.kind not in "iu" or (matrix < 0).any() for matrix in matrices):
        raise ValueError(f"Karışıklık matrisi 6 × 6 negatif olmayan gözlem sayıları içermeli: {scale}")
    maximum = max(matrix.max() for matrix in matrices)
    fig = _figure(11.3, 5.85)
    axes = fig.subplots(1, 2)
    for ax, scenario, matrix in zip(axes, SCENARIOS, matrices, strict=True):
        heatmap = ax.imshow(matrix, vmin=0, vmax=maximum, cmap="Blues")
        for (row, column), count in np.ndenumerate(matrix):
            ax.text(column, row, _number(count), ha="center", va="center", fontsize=10,
                    color="white" if count > maximum * 0.54 else PALETTE["actual"])
        ax.set(title=f"{scenario} Tuned", xlabel="Tahmin edilen seviye", ylabel="Gerçek seviye",
               xticks=range(6), yticks=range(6))
    unit = "Gözlem sayısı" if scale == "hourly" else "Pencere sayısı"
    fig.colorbar(heatmap, ax=axes, shrink=0.85, label=unit)
    _save(fig, stage / filename, f"Nihai test · {label} karışıklık matrisleri",
          "Aynı ölçekte iki panel ortak renk aralığı kullanır · sınıf kuralı shared_upper_inclusive.")


def _class_scores(stage, records):
    fig = _figure(12.8, 7.0)
    for axes, (scale, label) in zip(fig.subplots(2, 3, sharex=True, sharey=True), SCALES, strict=True):
        for ax, (field, heading) in zip(axes, (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")), strict=True):
            for scenario, marker in zip(SCENARIOS, ("o", "s"), strict=True):
                values = _scale(records[scenario]["test"], scale)["air_quality_metrics"]["per_class"]
                ax.plot(range(6), [values[str(i)][field] for i in range(6)], marker=marker,
                        markersize=5, color=PALETTE[scenario], linewidth=1.75, label=f"{scenario} Tuned")
            ax.set(title=f"{label} · {heading}", xticks=range(6), ylim=(0, 1.04))
            _grid(ax, axis="y")
        axes[0].set_ylabel("Skor")
        for ax in axes:
            ax.tick_params(labelbottom=True)
    for ax in fig.axes[3:]:
        ax.set_xlabel("PM2.5 seviyesi")
    fig.axes[1].legend(loc="lower right")
    _save(fig, stage / "05_class_scores.png", "Nihai test · Seviye bazında sınıflandırma performansı",
          "Üst sıra saatlik, alt sıra 24 saatlik ortalamalara aittir.")


def _station_errors(stage, frames):
    tables = []
    for scenario, frame in frames.items():
        stations, _ = evaluate_by_station_and_hour(frame, frame.y_true, frame.y_pred, time_column="timestamp")
        tables.append(stations[["n_samples", "rmse", "mae"]].add_prefix(f"{scenario}_"))
    pd.testing.assert_series_equal(tables[0].S1_n_samples, tables[1].S2_n_samples, check_names=False)
    table = pd.concat(tables, axis=1).sort_index()
    fig = _figure(11.7, 7.1)
    for ax, field in zip(fig.subplots(1, 2), ("rmse", "mae"), strict=True):
        for i, scenario in enumerate(SCENARIOS):
            ax.barh(np.arange(len(table)) + (i - 0.5) * 0.32, table[f"{scenario}_{field}"],
                    height=0.28, color=PALETTE[scenario], label=f"{scenario} Tuned")
        ax.set(title=field.upper(), xlabel="µg/m³", yticks=range(len(table)), yticklabels=table.index)
        ax.invert_yaxis()
        _grid(ax)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=2)
    _save(fig, stage / "06_station_errors.png", "Nihai test · İstasyon bazında saatlik PM2.5 hatası",
          f"{len(table)} ortak istasyon · alfabetik sıra · çubuklar kırpılmış saatlik tahminlere dayanır.")
    return table.reset_index().to_dict("records")


def _scatter(stage, frames, records):
    maximum = max(frame[["y_true", "y_pred"]].max().max() for frame in frames.values()) * 1.025
    fig = _figure(11.4, 6.3)
    for ax, (scenario, frame) in zip(fig.subplots(1, 2), frames.items(), strict=True):
        rmse = records[scenario]["test"]["regression_metrics"]["rmse"]
        ax.scatter(frame.y_true, frame.y_pred, s=4.5, alpha=0.16, linewidth=0, color=PALETTE[scenario])
        ax.plot([0, maximum], [0, maximum], "--", color=PALETTE["actual"], alpha=0.8, label="Birebir eşleşme")
        ax.set(title=f"{scenario} Tuned · RMSE {_number(rmse, 2)} µg/m³",
               xlabel="Gerçek PM2.5 (µg/m³)", ylabel="Tahmin edilen PM2.5 (µg/m³)",
               xlim=(0, maximum), ylim=(0, maximum), aspect="equal")
        ax.legend(loc="lower right")
        _grid(ax, axis="both")
    _save(fig, stage / "07_actual_vs_predicted.png", "Nihai test · Gerçek ve tahmin edilen saatlik PM2.5",
          f"Model başına {_number(len(frames['S1']))} gözlemin tamamı · ortak eksenler · clip_zero.")
    return float(maximum)


def _residuals(stage, frames):
    errors = {s: (frame.y_pred - frame.y_true).to_numpy() for s, frame in frames.items()}
    full_bins = np.histogram_bin_edges(np.concatenate(list(errors.values())), bins=64)
    detail_bins = np.arange(-100, 105, 5)
    fig = _figure(11.7, 4.8)
    for ax, label, bins in zip(fig.subplots(1, 2), ("Tam dağılım", "Sıfır çevresi"), (full_bins, detail_bins), strict=True):
        for scenario, values in errors.items():
            counts, _ = np.histogram(values, bins=bins)
            ax.stairs(counts, bins, color=PALETTE[scenario], linewidth=1.65, label=f"{scenario} Tuned")
        ax.axvline(0, color="0.4", linestyle="--", linewidth=0.9)
        ax.set(title=label, xlabel="Tahmin − gerçek PM2.5 (µg/m³)", ylabel="Gözlem sayısı")
        _grid(ax, axis="y")
    fig.axes[0].legend(loc="upper right")
    _save(fig, stage / "08_residual_distribution.png", "Nihai test · Saatlik PM2.5 hata dağılımı",
          "İki model aynı panelde ortak kutu sınırları kullanır · sağ panel −100 ile +100 µg/m³ aralığını gösterir.")
    return {
        "full_bin_edges": full_bins.tolist(), "detail_bin_edges": detail_bins.tolist(),
        "quantiles_05_50_95": {s: np.quantile(values, (0.05, 0.5, 0.95)).tolist() for s, values in errors.items()},
    }


def generate_figures(output: Path):
    """Kayıtlı metrik ve tahminlerden sekiz yeni PNG ve SHA256 manifestosu üretir."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Çıktı dizini zaten var: {output}")
    records, frames, sources, target = _load_sources()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary, mpl.rc_context(STYLE):
        stage = Path(temporary)
        _split_comparison(stage, records)
        _split_comparison(stage, records, target=target)
        _confusion(stage, records, "hourly", "Saatlik", "03_hourly_confusion_matrices.png")
        _confusion(stage, records, "rolling_24h", "24 saatlik", "04_rolling_confusion_matrices.png")
        _class_scores(stage, records)
        stations = _station_errors(stage, frames)
        scatter_limit = _scatter(stage, frames, records)
        residuals = _residuals(stage, frames)
        manifest = {
            "source_sha256": sources,
            "outputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(stage.glob("*.png"))},
            "run_ids": [records[s]["test"]["run_id"] for s in SCENARIOS],
            "scope": "xgboost_model_evaluation",
            "team_common_coverage_verified": False,
            "linear_regression_comparison_status": "pending",
            "project_success_status": "pending",
            "csv_float_precision": "round_trip",
            "prediction_policy": "clip_zero",
            "class_policy": CLASS_POLICY,
            "accuracy_target": {"value": target, "scale": "hourly"},
            "rolling": {"window": "(t-24h,t]", "min_paired_hours": 18},
            "station_metrics": stations,
            "scatter": {"sampling": "all", "axis_range": [0, scatter_limit]},
            "residuals": residuals,
            "png_dpi": DPI,
            "palette": PALETTE,
            "versions": {name: version(name) for name in ("matplotlib", "numpy", "pandas", "pillow", "scikit-learn")},
            "generator": {"module": "air_quality.models.xgboost.final_test_figures",
                          "sha256": sha256(Path(__file__).read_bytes()).hexdigest()},
        }
        if len(manifest["outputs_sha256"]) != 8:
            raise ValueError("Beklenen sekiz grafik tamamlanamadı.")
        (stage / "figure_sources.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8", newline="\n",
        )
        _publish_figures(stage, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    generate_figures(args.output_dir)
    print(f"Sekiz nihai test grafiği ve kaynak manifestosu yazıldı · {args.output_dir}")


if __name__ == "__main__":
    main()
