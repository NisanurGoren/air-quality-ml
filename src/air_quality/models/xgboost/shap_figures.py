"""Seçilmiş XGBoost Pipeline'ları için ortak validation örnekleminde Tree SHAP raporu."""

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
import shap
from PIL import Image

from .data_integration import DEFAULT_DATA_DIR, load_split
from .gain_figures import DEFAULT_OUTPUT as GAIN_OUTPUT, EXPECTED_FEATURES
from .permutation_figures import DEFAULT_OUTPUT as PERMUTATION_OUTPUT, KEYS, _keys
from .prediction_policy import apply_prediction_policy
from .run_final_test import DEFAULT_SELECTION, _checked_bytes, _read_selected_model
from .shap_analysis import _ATOL, _RTOL, _check_close, compute_shap_analysis, plot_shap_bar, plot_shap_waterfall
from .validation_figures import DEFAULT_OUTPUT as VALIDATION_OUTPUT, DPI, PALETTE, STYLE, _publish_figures
from .visualization import _new_figure


DEFAULT_OUTPUT = Path("results/figures/xgboost_shap_v1")
PARAMETERS = {"split": "validation", "sample_size": 500, "random_state": 42, "background": None}
TOP_N = 15
LOCAL_TOP_N = 10


def _manifest(path):
    data = path.read_bytes()
    return json.loads(data), {"path": path.as_posix(), "sha256": sha256(data).hexdigest()}


def _sample(permutation, validation):
    spec = permutation["sample"]
    key_index = _keys(validation.metadata)
    if (
        permutation["parameters"]["split"] != PARAMETERS["split"]
        or spec["size"] != 2000 or spec["validation_rows"] != len(key_index)
        or spec["join_keys"] != KEYS or spec["validation_position_base"] != 0
    ):
        raise ValueError("Permutation örneklem sözleşmesi validation ile uyuşmuyor.")
    path = PERMUTATION_OUTPUT / "sample_keys.csv"
    expected = permutation["outputs_sha256"][path.name]
    data = _checked_bytes(path, expected, "Permutation örneklem anahtarları")
    parent = pd.read_csv(BytesIO(data), float_precision="round_trip")
    positions = parent["validation_position"].to_numpy()
    if (
        len(parent) != spec["size"] or not np.issubdtype(positions.dtype, np.integer)
        or positions[0] < 0 or positions[-1] >= len(key_index) or (np.diff(positions) <= 0).any()
        or not key_index.take(positions).equals(_keys(parent))
    ):
        raise ValueError("Permutation anahtarları özgün validation konumlarıyla uyuşmuyor.")
    rng = np.random.default_rng(PARAMETERS["random_state"])
    sampled = np.sort(rng.choice(len(parent), PARAMETERS["sample_size"], replace=False))
    keys = parent.iloc[sampled].reset_index(drop=True)
    local_row = int(keys.sort_values(["datetime", "validation_position"]).index[0])
    return keys, local_row, {
        "parent_keys": {"path": path.as_posix(), "sha256": expected},
        "policy": "sorted_default_rng_choice_without_replacement_from_permutation_keys",
        "parent_rows": len(parent), "validation_rows": len(key_index), "rows": len(keys),
        "random_state": PARAMETERS["random_state"], "join_keys": KEYS, "validation_position_base": 0,
        "local_rule": "earliest_datetime_ties_by_validation_position",
        "local_sample_position": local_row,
    }


def _saved_raw(run_id, input_hashes, validation, positions):
    path = Path("results/predictions") / f"{run_id}_validation_raw.csv"
    expected = input_hashes[path.as_posix()]
    data = _checked_bytes(path, expected, "Kayıtlı ham validation tahminleri")
    saved = pd.read_csv(BytesIO(data), float_precision="round_trip").rename(columns={"timestamp": "datetime"})
    saved_keys = _keys(saved)
    keys = _keys(validation.metadata)
    order = saved_keys.get_indexer(keys)
    if len(saved_keys) != len(keys) or (order < 0).any():
        raise ValueError(f"Ham tahmin anahtarları validation ile uyuşmuyor: {run_id}")
    return saved.y_pred_raw.to_numpy()[order[positions]], {"path": path.as_posix(), "sha256": expected}


def _save_plot(fig, title, footer, path):
    try:
        fig.suptitle(title, fontsize=16, fontweight="bold")
        fig.supxlabel(footer, x=0.012, ha="left", fontsize=9)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for item in [*fig.axes, *fig.texts]:
            box = item.get_tightbbox(renderer)
            if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
                raise ValueError(f"Grafik etiketi tuval dışına taşıyor: {path.name}")
        fig.savefig(path, format="png", dpi=DPI)
    finally:
        fig.clear()
    with Image.open(path) as png:
        if png.format != "PNG" or any(abs(value - DPI) > 0.1 for value in png.info["dpi"]):
            raise ValueError(f"PNG çözünürlüğü doğrulanamadı: {path.name}")
        png.verify()


def _plot_summary(result, top_features):
    indices = [result.feature_names.index(feature) for feature in top_features]
    explanation = shap.Explanation(
        values=result.shap_values[:, indices], data=result.feature_values[:, indices],
        base_values=result.base_values, feature_names=list(top_features),
    )
    fig = _new_figure()
    fig.set_size_inches(11.6, 8.1)
    axis = fig.subplots()
    rng_state = np.random.get_state()
    try:
        np.random.seed(PARAMETERS["random_state"])
        shap.plots.beeswarm(
            explanation, max_display=TOP_N, order=np.arange(len(indices)), ax=axis,
            plot_size=None, show=False, color_bar_label="Dönüştürülmüş özellik değeri",
        )
    finally:
        np.random.set_state(rng_state)
    axis.set_xlabel("İşaretli SHAP katkısı (µg/m³)")
    fig.axes[1].set_yticks([0, 1], ["Düşük", "Yüksek"])
    return fig


def _local_details(scenario, result, keys, targets, clipped, row):
    values = result.shap_values[row]
    order = np.argsort(-np.abs(values), kind="stable")
    shown, remaining = order[:LOCAL_TOP_N], order[LOCAL_TOP_N:]
    effects = np.r_[values[shown], values[remaining].sum()]
    base, raw = result.base_values[row], result.predictions[row]
    reconstructed = float(base + effects.sum())
    local_error = _check_close(
        np.array([reconstructed]), np.array([raw]), "Gruplu lokal açıklama ham tahminle uyuşmuyor.",
    )
    key = keys.iloc[row]
    context = {
        "scenario": scenario, "validation_position": int(key.validation_position),
        "station": key.station, "datetime": key.datetime, "y_true": float(targets[row]),
        "base_value": float(base), "y_pred_raw": float(raw), "y_pred_clip_zero": float(clipped[row]),
        "reconstructed_raw": reconstructed, "absolute_additivity_error": local_error,
    }
    local_table = pd.DataFrame({
        **context, "display_order": np.arange(1, len(effects) + 1),
        "feature": [result.feature_names[index] for index in shown] + ["Diğer özellikler"],
        "feature_value": np.r_[result.feature_values[row, shown], np.nan],
        "feature_count": [1] * len(shown) + [len(remaining)],
        "shap_contribution": effects,
    })
    return context, local_table


def _save_scenario_plots(stage, stem, scenario, result, local, row):
    footnote = "Validation  |  500 ortak gözlem  |  Dönüştürülmüş özellikler  |  Ham PM2.5 tahmini"
    fig = plot_shap_bar(result, top_n=TOP_N)
    fig.set_size_inches(10.6, 8.1)
    ax = fig.axes[0]
    ax.set_title("")
    ax.grid(axis="x", color="#DDE5ED", linewidth=0.8)
    for bar in ax.patches:
        bar.set_facecolor(PALETTE[scenario])
    _save_plot(fig, f"{scenario} Tuned · Global SHAP önemi", footnote, stage / f"{stem}_bar.png")

    fig = _plot_summary(result, result.importance.feature.head(TOP_N))
    _save_plot(fig, f"{scenario} Tuned · SHAP katkılarının dağılımı", footnote, stage / f"{stem}_summary.png")

    fig = plot_shap_waterfall(result, row_position=row, top_n=LOCAL_TOP_N)
    fig.set_size_inches(11.6, 7.4)
    ax = fig.axes[0]
    ax.set_title("")
    ax.margins(x=0.13)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin - 0.035 * (xmax - xmin), xmax)
    ax.grid(axis="x", color="#DDE5ED", linewidth=0.8)
    ax.lines[-1].set_label(f"Ham tahmin = {local['y_pred_raw']:.3f}")
    ax.legend(loc="lower left")
    details = (
        f"Validation  |  {local['station']} · {local['datetime']}  |  Validation konumu {local['validation_position']}\n"
        f"Gerçek: {local['y_true']:.3f}  ·  Ham tahmin: {local['y_pred_raw']:.3f}  ·  "
        f"clip_zero tahmini: {local['y_pred_clip_zero']:.3f} µg/m³"
    )
    _save_plot(fig, f"{scenario} Tuned · Tek gözlemin SHAP açıklaması", details, stage / f"{stem}_waterfall.png")


def _write_csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")


def _analyze(stage, scenario, model, metadata, validation, keys, local_row, input_hashes):
    positions = keys.validation_position.to_numpy()
    names = metadata["experiment"]["transformed_feature_names"]
    preprocessor = model.named_steps["preprocessor"]
    booster = model.named_steps["model"].get_booster()
    if (
        len(names) != EXPECTED_FEATURES[scenario] or names != booster.feature_names
        or names != preprocessor.get_feature_names_out().tolist()
    ):
        raise ValueError(f"Transformer, Booster ve metadata özellik sırası uyuşmuyor: {scenario}")
    saved_raw, saved_source = _saved_raw(metadata["run_id"], input_hashes, validation, positions)
    started = perf_counter()
    result = compute_shap_analysis(
        model, validation.X.iloc[positions], feature_names=names,
        input_feature_names=validation.feature_names, **PARAMETERS,
    )
    duration = perf_counter() - started
    shape = (len(positions), len(names))
    if (
        result.sampling_method != "all" or result.n_samples != len(positions)
        or not np.array_equal(result.row_positions, np.arange(len(positions)))
        or list(result.feature_names) != names or result.shap_values.shape != shape
        or result.feature_values.shape != shape or result.base_values.shape != (shape[0],)
        or result.predictions.shape != (shape[0],) or not result.additivity_passed
        or result.feature_perturbation != "tree_path_dependent" or result.background_n_samples != 0
    ):
        raise ValueError(f"SHAP örneklem, şema veya yöntem kontrolü başarısız: {scenario}")
    reconstructed = result.base_values + result.shap_values.sum(axis=1)
    error = _check_close(reconstructed, result.predictions, "SHAP additivity kontrolü başarısız.")
    saved_error = _check_close(result.predictions, saved_raw, "Kayıtlı ham tahminler SHAP ile uyuşmuyor.")
    clipped = apply_prediction_policy(result.predictions, policy="clip_zero")

    stem = f"{scenario.lower()}_tuned_shap"
    table = result.importance.copy()
    used = booster.get_score(importance_type="weight")
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table["mean_signed_shap"] = table.feature.map(dict(zip(names, result.shap_values.mean(axis=0), strict=True)))
    table["used_in_booster_splits"] = table.feature.isin(used)
    if table.loc[~table.used_in_booster_splits, "mean_abs_shap"].ne(0).any():
        raise ValueError(f"Booster bölünmelerinde kullanılmayan özellikte SHAP katkısı var: {scenario}")
    _write_csv(table, stage / f"{stem}_importance.csv")
    values = keys.assign(base_value=result.base_values, y_pred_raw=result.predictions, y_pred_clip_zero=clipped)
    values = pd.concat([values, pd.DataFrame(result.shap_values, columns=names)], axis=1, verify_integrity=True)
    _write_csv(values, stage / f"{stem}_values.csv")
    local, local_table = _local_details(scenario, result, keys, validation.y[positions], clipped, local_row)
    _save_scenario_plots(stage, stem, scenario, result, local, local_row)

    return local_table, {
        "run_id": metadata["run_id"], "raw_feature_order": list(validation.feature_names),
        "transformed_feature_order": names, "explained_shape": list(shape),
        "validation_input_sha256": validation.source_sha256, "validation_raw_csv": saved_source,
        "transformer": metadata["experiment"]["preprocessor"], "analysis_seconds": duration,
        "base_values": np.unique(result.base_values).tolist(),
        "unused_feature_count": int((~table.used_in_booster_splits).sum()),
        "zero_mean_abs_shap_count": int(table.mean_abs_shap.eq(0).sum()),
        "additivity": {"max_absolute_error": error,
                       "mean_absolute_error": float(np.abs(reconstructed - result.predictions).mean())},
        "saved_raw_predictions_max_absolute_error": saved_error,
        "raw_minimum": float(result.predictions.min()),
        "negative_raw_prediction_count": int(np.count_nonzero(result.predictions < 0)),
        "max_clip_zero_increase": float((clipped - result.predictions).max()),
        "local": local,
    }


def generate_shap_report(output: Path) -> None:
    """Sabit örneklemde açıklamaları hesaplar ve yeni bir çıktı dizinine yazar."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Çıktı dizini zaten var: {output}")
    root = Path.cwd()
    selection, selection_ref = _manifest(DEFAULT_SELECTION)
    permutation, permutation_ref = _manifest(PERMUTATION_OUTPUT / "permutation_sources.json")
    gain, gain_ref = _manifest(GAIN_OUTPUT / "gain_sources.json")
    figures, figures_ref = _manifest(VALIDATION_OUTPUT / "figure_sources.json")
    if (
        selection["model_family"] != "XGBoost" or selection["scenarios"].keys() != EXPECTED_FEATURES.keys()
        or permutation["selection"] != selection_ref or gain["selection"] != selection_ref
        or figures["split"] != "validation"
        or figures["source_sha256"][DEFAULT_SELECTION.as_posix()] != selection_ref["sha256"]
    ):
        raise ValueError("Model seçimi ve önceki analizlerin kaynakları uyuşmuyor.")

    models, validation, references = {}, {}, {}
    for scenario, entry in selection["scenarios"].items():
        if entry["run_id"] != f"xgboost_{scenario}_common_tuned_v1":
            raise ValueError(f"Beklenen tuned koşusu seçim kaydında bulunamadı: {scenario}")
        model, metadata, identities = _read_selected_model(root, scenario, selection, entry)
        split = load_split(scenario, PARAMETERS["split"], directory=root / DEFAULT_DATA_DIR)
        experiment = metadata["experiment"]
        source = permutation["scenarios"][scenario]
        if (
            list(split.feature_names) != metadata["feature_names"]
            or list(split.contract_id) != experiment["contract_id"] or len(split.y) != selection["validation_observations"]
            or split.source_sha256 != experiment["input_sha256"]["validation"]
            or source["validation_input_sha256"] != split.source_sha256
            or source["sources"] != identities or gain["scenarios"][scenario]["sources"] != identities
        ):
            raise ValueError(f"Validation kaynak kimliği veya özellik sırası uyuşmuyor: {scenario}")
        references[scenario] = {}
        for method, directory, manifest in (
            ("gain", GAIN_OUTPUT, gain), ("permutation", PERMUTATION_OUTPUT, permutation),
        ):
            table = directory / f"{scenario.lower()}_tuned_{method}_importance.csv"
            digest = manifest["outputs_sha256"][table.name]
            _checked_bytes(table, digest, f"{scenario} {method} sıralaması")
            references[scenario][method] = {"path": table.as_posix(), "sha256": digest}
        models[scenario] = (model, metadata, identities)
        validation[scenario] = split
    if not _keys(validation["S1"].metadata).equals(_keys(validation["S2"].metadata)):
        raise ValueError("S1 ve S2 validation anahtar sırası uyuşmuyor.")
    np.testing.assert_array_equal(validation["S1"].y, validation["S2"].y)
    keys, local_row, sample = _sample(permutation, validation["S1"])
    print(f"{len(keys)} ortak validation gözlemi ve önceki kaynaklar doğrulandı.", flush=True)

    scenarios, local_tables = {}, []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary, mpl.rc_context(STYLE):
        stage = Path(temporary)
        _write_csv(keys, stage / "sample_keys.csv")
        for scenario, (model, metadata, identities) in models.items():
            local, record = _analyze(
                stage, scenario, model, metadata, validation[scenario], keys, local_row, figures["source_sha256"],
            )
            local_tables.append(local)
            scenarios[scenario] = {**record, "sources": identities, "comparison_tables": references[scenario]}
            print(f"{scenario}: {record['analysis_seconds']:.3f} s · additivity {record['additivity']}", flush=True)
        _write_csv(pd.concat(local_tables, ignore_index=True), stage / "local_explanations.csv")
        manifest = {
            "method": "Tree SHAP", "parameters": {
                **PARAMETERS, "feature_perturbation": "tree_path_dependent", "model_output": "raw",
            },
            "additivity_tolerance": {"atol": _ATOL, "rtol": _RTOL},
            "saved_raw_prediction_tolerance": {"atol": _ATOL, "rtol": _RTOL},
            "selection": selection_ref, "permutation_manifest": permutation_ref, "gain_manifest": gain_ref,
            "validation_figures_manifest": figures_ref, "sample": sample, "scenarios": scenarios,
            "plot": {"global_top_n": TOP_N, "local_top_n": LOCAL_TOP_N, "dpi": DPI, "palette": PALETTE,
                     "beeswarm_random_state": PARAMETERS["random_state"]},
            "versions": {name: version(name) for name in (
                "shap", "xgboost", "scikit-learn", "numpy", "pandas", "matplotlib", "pillow",
            )},
            "reproduction": {
                "module": "air_quality.models.xgboost.shap_figures", "pythonpath": "src", "mplbackend": "Agg",
                "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "csv_float_precision": "round_trip", "csv_encoding": "utf-8", "csv_line_endings": "LF",
            },
            "outputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(stage.iterdir())},
        }
        (stage / "shap_sources.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8", newline="\n",
        )
        _publish_figures(stage, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    generate_shap_report(args.output_dir)
    print(f"SHAP tabloları, altı grafik ve kaynak manifestosu yazıldı · {args.output_dir}")


if __name__ == "__main__":
    main()
