"""Seçilmiş XGBoost Booster'larının kayıtlı bölünmelerinden Gain raporu üretir."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
from matplotlib.ticker import PercentFormatter
from PIL import Image

from .feature_importance import compute_gain_importance, plot_gain_importance
from .run_final_test import DEFAULT_SELECTION, _read_selected_model
from .validation_figures import DPI, PALETTE, STYLE, _publish_figures


DEFAULT_OUTPUT = Path("results/figures/xgboost_gain_importance_v1")
EXPECTED_FEATURES = {"S1": 62, "S2": 100}
TOP_N = 15


def _importance(model, expected_names, expected_count):
    booster = model.named_steps["model"].get_booster()
    if booster.feature_names != expected_names or booster.num_features() != expected_count:
        raise ValueError("Booster ve metadata dönüştürülmüş özellik sırası uyuşmuyor.")
    scores = booster.get_score(importance_type="gain")
    table = compute_gain_importance(model, feature_names=expected_names)
    original = table.set_index("feature", verify_integrity=True).reindex(expected_names)
    np.testing.assert_array_equal(original.gain, [scores.get(name, 0.0) for name in expected_names])
    total = float(original.gain.sum())
    if not np.isfinite(total) or total <= 0 or (original.gain < 0).any():
        raise ValueError("Modelin Gain değerleri normalizasyona uygun değil.")
    np.testing.assert_allclose(original.normalized_gain, original.gain / total, rtol=1e-13, atol=0)
    np.testing.assert_allclose(table.normalized_gain.sum(), 1, rtol=0, atol=1e-12)
    positions = {name: index for index, name in enumerate(expected_names)}
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table.insert(2, "booster_index", table.feature.map(positions))
    return table, total, len(scores)


def _save_plot(table, scenario, path):
    fig = plot_gain_importance(table, top_n=TOP_N, normalized=True)
    fig.set_size_inches(10.6, 8.1)
    fig.suptitle(f"{scenario} Tuned · Gain özellik önemi", fontsize=16, fontweight="bold")
    fig.supxlabel(
        "Eğitilmiş Booster bölünmeleri  |  Dönüştürülmüş özellikler  |  Model içi pay",
        x=0.012, ha="left", fontsize=9,
    )
    ax = fig.axes[0]
    ax.set(title="", xlabel="Normalize edilmiş Gain (% toplam özellik Gain’i)")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color="#DDE5ED", linewidth=0.8)
    maximum = float(table.normalized_gain.iloc[0])
    ax.set_xlim(0, maximum * 1.20)
    for bar in ax.patches:
        bar.set_facecolor(PALETTE[scenario])
        value = bar.get_width()
        label = f"%{100 * value:.2f}".replace(".", ",")
        ax.text(value + maximum * 0.012, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=9)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in [ax, *fig.texts]:
        bounds = item.get_tightbbox(renderer)
        if bounds.x0 < -1 or bounds.y0 < -1 or bounds.x1 > fig.bbox.width + 1 or bounds.y1 > fig.bbox.height + 1:
            raise ValueError(f"Grafik etiketi tuval dışına taşıyor: {path.name}")
    fig.savefig(path, format="png", dpi=DPI)
    fig.clear()
    with Image.open(path) as png:
        if png.format != "PNG" or any(abs(value - DPI) > 0.1 for value in png.info["dpi"]):
            raise ValueError(f"PNG çözünürlüğü doğrulanamadı: {path.name}")
        png.verify()


def generate_gain_report(output: Path) -> None:
    """Yalnızca seçilmiş Pipeline artifact'lerini analiz eder, veri tablosu yüklemez."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Çıktı dizini zaten var: {output}")
    root = Path.cwd()
    selection_bytes = (root / DEFAULT_SELECTION).read_bytes()
    selection = json.loads(selection_bytes)
    entries = selection["scenarios"]
    if selection["model_family"] != "XGBoost" or entries.keys() != EXPECTED_FEATURES.keys():
        raise ValueError("S1 ve S2 XGBoost model seçim kaydı gerekli.")
    manifests = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging, mpl.rc_context(STYLE):
        stage = Path(staging)
        for scenario, count in EXPECTED_FEATURES.items():
            entry = entries[scenario]
            if entry["run_id"] != f"xgboost_{scenario}_common_tuned_v1":
                raise ValueError(f"Beklenen tuned koşusu seçim kaydında bulunamadı: {scenario}")
            model, metadata, identities = _read_selected_model(root, scenario, selection, entry)
            experiment = metadata["experiment"]
            names = experiment["transformed_feature_names"]
            table, total, used = _importance(model, names, count)
            stem = f"{scenario.lower()}_tuned_gain"
            table.to_csv(stage / f"{stem}_importance.csv", index=False, float_format="%.17g", lineterminator="\n")
            _save_plot(table, scenario, stage / f"{stem}_top15.png")
            manifests[scenario] = {
                "run_id": entry["run_id"], "sources": identities,
                "model_code_commit": experiment["git"]["xgboost_code_commit"],
                "transformer": experiment["preprocessor"],
                "raw_feature_order": metadata["feature_names"], "transformed_feature_order": names,
                "feature_count": count, "used_feature_count": used, "unused_feature_count": count - used,
                "zero_gain_count": int(table.gain.eq(0).sum()), "sum_feature_gain": total,
                "sum_normalized_gain": float(table.normalized_gain.sum()),
            }
        manifest = {
            "method": {
                "importance_type": "gain", "source": "fitted_booster_splits",
                "gain": "mean_loss_reduction_for_splits_using_each_feature",
                "normalized_gain": "gain / sum_of_feature_gains",
                "validation_or_test_features_read": False,
            },
            "selection": {"path": DEFAULT_SELECTION.as_posix(), "sha256": sha256(selection_bytes).hexdigest()},
            "scenarios": manifests, "plot": {"top_n": TOP_N, "dpi": DPI, "palette": PALETTE},
            "versions": {name: version(name) for name in ("xgboost", "scikit-learn", "pandas", "matplotlib")},
            "reproduction": {
                "module": "air_quality.models.xgboost.gain_figures",
                "working_directory": "repository_root", "pythonpath": "src",
                "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "csv_order": "gain_descending_stable_ties_in_booster_order",
                "booster_index_base": 0, "rank_base": 1, "csv_encoding": "utf-8", "csv_line_endings": "LF",
            },
            "outputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(stage.iterdir())},
        }
        (stage / "gain_sources.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
        _publish_figures(stage, output)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    generate_gain_report(args.output_dir)
    print(f"İki Gain CSV'si, iki 300 DPI PNG ve kaynak manifestosu yazıldı — {args.output_dir}")


if __name__ == "__main__":
    main()
