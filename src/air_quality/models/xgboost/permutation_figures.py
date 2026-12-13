"""Seçilmiş XGBoost modelleri için ortak validation örnekleminde permütasyon raporu."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib as mpl
import numpy as np
import pandas as pd
from PIL import Image

from .data_integration import DEFAULT_DATA_DIR, load_split
from .feature_importance import compute_permutation_importance, plot_permutation_importance
from .prediction_policy import compute_rmse
from .run_final_test import DEFAULT_SELECTION, _read_selected_model
from .validation_figures import DPI, PALETTE, STYLE, _publish_figures


DEFAULT_OUTPUT = Path("results/figures/xgboost_permutation_importance_v1")
GB_OUTPUT = Path("results/figures/gradient_boosting_common_permutation_v1")
SCENARIOS = {"S1": 35, "S2": 73}
KEYS = ["station", "datetime"]
SAMPLE_SIZE = 2000
TOP_N = 15
PARAMETERS = {
    "split": "validation", "n_repeats": 5, "random_state": 42, "n_jobs": 1,
    "prediction_policy": "clip_zero", "sample_size": None,
}


def _keys(frame):
    keys = frame[KEYS].copy()
    keys["datetime"] = pd.to_datetime(keys["datetime"], format="ISO8601").astype("datetime64[ns]")
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("İstasyon–saat anahtarları eksik veya yineleniyor.")
    return pd.MultiIndex.from_frame(keys)


def _sample(root, validation):
    key_index = _keys(validation["S1"].metadata)
    if len(key_index) < SAMPLE_SIZE:
        raise ValueError("Validation kümesinde 2.000 ortak satır bulunamadı.")
    random_positions = np.sort(
        np.random.default_rng(PARAMETERS["random_state"]).choice(len(key_index), SAMPLE_SIZE, replace=False)
    )
    source_refs = {}

    def read(name):
        path = GB_OUTPUT / name
        contents = (root / path).read_bytes()
        source_refs[name] = {"path": path.as_posix(), "sha256": sha256(contents).hexdigest()}
        return contents

    try:
        metadata = json.loads(read("permutation_sources.json"))
        published = pd.read_csv(BytesIO(read("sample_keys.csv")), float_precision="round_trip")
        if metadata["split"] != "validation" or metadata["sample_size"] != SAMPLE_SIZE or len(published) != SAMPLE_SIZE:
            raise ValueError("GB örnekleminin bölümü veya büyüklüğü uyuşmuyor.")
        for scenario, split in validation.items():
            source = metadata["sources"][scenario]
            expected_names = {
                "tuning_contract_manifest.json", "split_manifest.csv", "keys_val.parquet",
                "y_val.parquet", f"{scenario}_X_val_raw_pretransform.parquet",
            }
            hashes = source["validation_input_sha256"]
            if (
                source["data_version"] != split.data_version
                or not expected_names <= hashes.keys()
                or any(split.source_sha256.get(name) != hashes[name] for name in expected_names)
            ):
                raise ValueError(f"{scenario} GB veri sürümü veya validation SHA256 kayıtları uyuşmuyor.")
        positions = key_index.get_indexer(_keys(published))
        if (positions < 0).any():
            raise ValueError("GB örnekleminde ortak validation dışında anahtar bulunuyor.")
        provenance = {
            "policy": "reuse_published_gradient_boosting_keys", "gb_sources": source_refs,
            "gb_random_state": metadata["random_state"],
            "gb_validation_positions_match": np.array_equal(positions, published.validation_position),
            "seed_42_draw_reproduced": np.array_equal(positions, random_positions),
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        positions = random_positions
        provenance = {
            "policy": "random_without_replacement", "random_state": PARAMETERS["random_state"],
            "gb_sources": source_refs, "fallback_reason": str(error),
        }
    keys = validation["S1"].metadata.iloc[positions][KEYS].copy()
    keys.insert(0, "validation_position", positions)
    return positions, keys, provenance


def _saved_scores(root, run_id, validation, positions):
    path = Path("results/predictions") / f"{run_id}_validation.csv"
    contents = (root / path).read_bytes()
    saved = pd.read_csv(BytesIO(contents), float_precision="round_trip").rename(columns={"timestamp": "datetime"})
    saved_keys = _keys(saved)
    keys = _keys(validation.metadata)
    order = saved_keys.get_indexer(keys)
    if len(saved) != len(keys) or (order < 0).any():
        raise ValueError(f"Kaydedilen validation anahtarları uyuşmuyor: {run_id}")
    saved = saved.iloc[order]
    np.testing.assert_array_equal(saved.y_true.to_numpy(), validation.y)
    saved_sample = saved.y_pred.to_numpy()[positions]
    if not np.isfinite(saved_sample).all() or (saved_sample < 0).any():
        raise ValueError(f"Kaydedilen clip_zero tahmini geçersiz: {run_id}")
    reference = compute_rmse(validation.y[positions], saved_sample, policy="clip_zero")
    return reference, {"path": path.as_posix(), "sha256": sha256(contents).hexdigest()}


def _save_plot(frame, scenario, baseline, path):
    fig = plot_permutation_importance(frame, top_n=TOP_N)
    fig.set_size_inches(10.6, 8.1)
    fig.suptitle(f"{scenario} Tuned · Permütasyon özellik önemi", fontsize=16, fontweight="bold")
    baseline_label = f"{baseline:.3f}".replace(".", ",")
    fig.supxlabel(
        f"Validation · 2.000 ortak gözlem · başlangıç RMSE {baseline_label} µg/m³\n"
        "Ham girdiler · clip_zero · 5 tekrarın ortalaması ± standart sapma",
        fontsize=9, x=0.012, ha="left",
    )
    ax = fig.axes[0]
    ax.set(title="", xlabel="Karıştırma sonrası RMSE farkı (µg/m³)")
    ax.grid(axis="x", color="#DDE5ED", linewidth=0.8)
    for bar in ax.patches:
        bar.set_facecolor(PALETTE[scenario])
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


def generate_permutation_report(output: Path) -> None:
    """Güvenilen kayıtlı Pipeline'ları aynı validation satırlarında açıklar."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Çıktı dizini zaten var: {output}")
    root = Path.cwd()
    selection_bytes = (root / DEFAULT_SELECTION).read_bytes()
    selection = json.loads(selection_bytes)
    entries = selection["scenarios"]
    if selection["model_family"] != "XGBoost" or entries.keys() != SCENARIOS.keys():
        raise ValueError("S1 ve S2 XGBoost model seçim kaydı gerekli.")

    models, validation = {}, {}
    for scenario, count in SCENARIOS.items():
        entry = entries[scenario]
        if entry["run_id"] != f"xgboost_{scenario}_common_tuned_v1":
            raise ValueError(f"Beklenen tuned koşusu seçim kaydında bulunamadı: {scenario}")
        model, metadata, identities = _read_selected_model(root, scenario, selection, entry)
        split = load_split(scenario, "validation", directory=root / DEFAULT_DATA_DIR)
        experiment = metadata["experiment"]
        if (
            list(split.X.columns) != metadata["feature_names"] or len(split.feature_names) != count
            or list(split.contract_id) != experiment["contract_id"]
            or split.source_sha256 != experiment["input_sha256"]["validation"]
            or split.prediction_policy != PARAMETERS["prediction_policy"]
        ):
            raise ValueError(f"Validation girdi kimliği veya ham özellik sırası uyuşmuyor: {scenario}")
        models[scenario] = (model, metadata, identities)
        validation[scenario] = split
    if not _keys(validation["S1"].metadata).equals(_keys(validation["S2"].metadata)):
        raise ValueError("S1 ve S2 ortak validation anahtar sırası uyuşmuyor.")
    np.testing.assert_array_equal(validation["S1"].y, validation["S2"].y)
    positions, sample_keys, sample = _sample(root, validation)
    print(f"{len(positions)} ortak validation satırı — {sample['policy']}", flush=True)

    provenance = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging, mpl.rc_context(STYLE):
        stage = Path(staging)
        sample_keys.to_csv(stage / "sample_keys.csv", index=False, lineterminator="\n")
        for scenario, count in SCENARIOS.items():
            model, metadata, identities = models[scenario]
            split = validation[scenario]
            run_id = metadata["run_id"]
            reference, saved_source = _saved_scores(root, run_id, split, positions)
            print(f"{scenario} — {count} ham sütun × {PARAMETERS['n_repeats']} tekrar", flush=True)
            started = perf_counter()
            result = compute_permutation_importance(
                model, split.X.iloc[positions], split.y[positions], feature_names=split.feature_names, **PARAMETERS,
            )
            duration = perf_counter() - started
            if result.n_samples != SAMPLE_SIZE or result.sampling_method != "all":
                raise ValueError("Önceden seçilen örneklem ikinci kez örneklendi.")
            np.testing.assert_allclose(result.baseline_rmse, reference, rtol=0, atol=1e-10)
            table = result.importance
            if len(table) != count or set(table.feature) != set(split.feature_names):
                raise ValueError(f"Permütasyon tablosunun ham sütunları uyuşmuyor: {scenario}")
            if not np.isfinite(table[["importance_mean", "importance_std"]]).all().all() or (table.importance_std < 0).any():
                raise ValueError(f"Permütasyon tablosunda geçersiz sonuç var: {scenario}")
            table.insert(0, "rank", np.arange(1, count + 1))
            table.to_csv(
                stage / f"{scenario.lower()}_tuned_permutation_importance.csv",
                index=False, float_format="%.17g", lineterminator="\n",
            )
            _save_plot(table, scenario, result.baseline_rmse, stage / f"{scenario.lower()}_tuned_permutation_top15.png")
            provenance[scenario] = {
                "run_id": run_id, "sources": identities, "transformer": metadata["experiment"]["preprocessor"],
                "validation_input_sha256": split.source_sha256, "validation_prediction_csv": saved_source,
                "raw_feature_order": list(split.feature_names), "feature_count": count,
                "baseline_rmse": result.baseline_rmse, "saved_prediction_sample_rmse": reference,
                "analysis_seconds": duration, "negative_importance_count": int(table.importance_mean.lt(0).sum()),
                "zero_importance_count": int(table.importance_mean.eq(0).sum()),
            }
            print(f"{scenario} — RMSE {result.baseline_rmse:.12f}, {duration:.3f} s", flush=True)
        manifest = {
            "method": "independent_single_raw_column_permutation_through_fitted_pipeline",
            "importance": "permuted_clip_zero_rmse_minus_sample_baseline_clip_zero_rmse",
            "repeat_std": "population_standard_deviation_across_repeats",
            "selection": {"path": DEFAULT_SELECTION.as_posix(), "sha256": sha256(selection_bytes).hexdigest()},
            "sample": {**sample, "size": len(positions), "validation_rows": len(validation["S1"].y),
                       "join_keys": KEYS, "validation_position_base": 0},
            "parameters": PARAMETERS, "scenarios": provenance,
            "plot": {"top_n": TOP_N, "dpi": DPI, "palette": PALETTE},
            "versions": {name: version(name) for name in ("xgboost", "scikit-learn", "numpy", "pandas", "matplotlib")},
            "reproduction": {
                "module": "air_quality.models.xgboost.permutation_figures", "pythonpath": "src",
                "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "csv_float_precision": "round_trip",
            },
            "outputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(stage.iterdir())},
        }
        (stage / "permutation_sources.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
        _publish_figures(stage, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    generate_permutation_report(args.output_dir)
    print(f"Permütasyon tabloları, grafikler ve kaynak manifestosu yazıldı — {args.output_dir}")


if __name__ == "__main__":
    main()
