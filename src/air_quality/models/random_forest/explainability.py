"""Validation-only MDI, grouped permutation and Tree SHAP for selected RF models."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from air_quality.models.random_forest.data_integration import (
    DATA_VERSION,
    feature_order_hash,
    load_random_forest_data,
)
from air_quality.models.random_forest.inference import (
    _FOLD_PREPROCESSOR_SHA256,
    _TRUSTED_MODELS,
    check_validation,
    load_predictor,
)


_SCENARIOS = ("S1", "S2")
_VALIDATION_ROWS = 61823
_PERMUTATION_SIZE = 2000
_PERMUTATION_REPEATS = 5
_RANDOM_STATE = 42
_DEFAULT_OUTPUTS = {
    "mdi": "random_forest_mdi_importance_v1",
    "permutation": "random_forest_permutation_importance_v1",
    "shap": "random_forest_shap_v1",
}
_GB_SAMPLE = "results/figures/gradient_boosting_common_permutation_v1/sample_keys.csv"
_LIMITATIONS = {
    "mdi": [
        "Training-derived impurity reduction; not validation performance or causal effect.",
        "Impurity importance may favor continuous/high-cardinality features.",
        "Correlated features can share or mask importance.",
    ],
    "permutation": [
        "Marginal permutation in transformed feature space; not causality or a physical intervention.",
        "TEMP permutations do not recompute RH; lag/rolling relationships may be broken.",
        "Station/time relationships can be disrupted; correlated features can share importance.",
        "Not numerically equivalent to raw-feature XGBoost permutation.",
        "Error bars are repeat variability, not confidence intervals; sample RMSE is not full-validation RMSE.",
    ],
    "shap": [
        "Tree-path-dependent transformed-space attribution of raw, unclipped predictions.",
        "Correlated features can share attribution; SHAP is not causality or a physical-effect estimate.",
        "S2 relies on the operational availability of genuine historical measurements.",
    ],
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _groups_for_preprocessor(preprocessor, feature_order: list[str] | tuple[str, ...]) -> dict[str, list[int]]:
    """Map every transformed feature once using fitted numeric/category state."""
    raw = list(feature_order)
    if len(raw) != len(set(raw)) or list(preprocessor.feature_list) != raw:
        raise ValueError("Ham özellik sırası benzersiz olmalı ve fitted preprocessor ile eşleşmeli.")
    transformed = [str(name) for name in preprocessor.get_feature_names_out()]
    if not transformed or len(transformed) != len(set(transformed)):
        raise ValueError("Dönüştürülmüş özellik adları boş veya yinelenmiş.")
    numeric = list(preprocessor.num_cols_)
    categorical = list(preprocessor.cat_cols_)
    if set(numeric).intersection(categorical) or set(numeric).union(categorical) != set(raw):
        raise ValueError("Fitted num_cols_ ve cat_cols_ ham özellikleri tam olarak bölmelidir.")
    if any(name not in raw for name in numeric + categorical):
        raise ValueError("Fitted preprocessor bilinmeyen ham özellik içeriyor.")

    source_by_transformed: dict[str, str] = {}
    for name in numeric:
        source_by_transformed[name] = name
    if categorical:
        encoder = getattr(preprocessor, "ohe_", None)
        if encoder is None or list(encoder.feature_names_in_) != categorical:
            raise ValueError("Fitted categorical columns ile OneHotEncoder uyuşmuyor.")
        expected_cat_names = [str(name) for name in encoder.get_feature_names_out(categorical)]
        if len(encoder.categories_) != len(categorical):
            raise ValueError("OneHotEncoder categories_ boyutu uyuşmuyor.")
        # get_feature_names_out orders encoded columns by fitted input and category order.
        cursor = 0
        expected_by_source: dict[str, list[str]] = {}
        for source, categories in zip(categorical, encoder.categories_):
            count = len(categories)
            expected_by_source[source] = expected_cat_names[cursor:cursor + count]
            cursor += count
        if cursor != len(expected_cat_names):
            raise ValueError("OneHotEncoder category/name dimensions disagree.")
        for source, names in expected_by_source.items():
            for name in names:
                if name in source_by_transformed:
                    raise ValueError("Dönüştürülmüş özellik birden fazla kaynağa eşleniyor.")
                source_by_transformed[name] = source
    elif getattr(preprocessor, "ohe_", None) is not None:
        raise ValueError("Kategorik özellik olmamasına rağmen OneHotEncoder fitted.")
    if set(source_by_transformed) != set(transformed):
        missing = sorted(set(transformed) - set(source_by_transformed))
        extra = sorted(set(source_by_transformed) - set(transformed))
        raise ValueError(f"Dönüştürülmüş özellik eşlemesi eksik/fazla: missing={missing}, extra={extra}.")

    groups = {name: [] for name in raw}
    for index, name in enumerate(transformed):
        source = source_by_transformed[name]
        if source not in groups:
            raise ValueError(f"Bilinmeyen kaynak özellik: {source}")
        groups[source].append(index)
    flattened = [index for indices in groups.values() for index in indices]
    if sorted(flattened) != list(range(len(transformed))):
        raise ValueError("Her dönüştürülmüş özellik tam olarak bir grupta bulunmalı.")
    if any(not groups[name] for name in raw):
        raise ValueError("Kaynak özelliği dönüştürülmüş bir sütuna eşlenemedi.")
    return groups


def grouped_feature_map(preprocessor, feature_order: list[str] | tuple[str, ...]) -> pd.DataFrame:
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    groups = _groups_for_preprocessor(preprocessor, feature_order)
    return pd.DataFrame({
        "transformed_feature": names,
        "source_feature": [
            next(source for source, indices in groups.items() if index in indices)
            for index in range(len(names))
        ],
        "transformed_index": np.arange(len(names), dtype=np.int64),
    })


def mdi_importance(model, preprocessor, feature_order) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    values = np.asarray(model.feature_importances_, dtype=np.float64)
    if values.shape != (len(names),) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("MDI önemleri model özellikleriyle uyuşmuyor veya geçersiz.")
    if not np.isclose(values.sum(), 1.0, atol=1e-10, rtol=1e-12):
        raise ValueError("Gerçek model MDI önemlerinin toplamı 1 olmalı.")
    mapping = grouped_feature_map(preprocessor, feature_order)
    transformed = pd.DataFrame({
        "feature": names,
        "source_feature": mapping["source_feature"],
        "importance": values,
    }).sort_values(["importance", "feature"], ascending=[False, True], kind="stable").reset_index(drop=True)
    grouped = (
        transformed.groupby("source_feature", sort=False)["importance"]
        .sum()
        .reindex(list(feature_order), fill_value=0.0)
        .rename_axis("feature")
        .reset_index()
        .sort_values(["importance", "feature"], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )
    if not np.isclose(transformed["importance"].sum(), grouped["importance"].sum(), atol=1e-12, rtol=1e-12):
        raise ValueError("Gruplandırma MDI toplam önemini değiştirdi.")
    return transformed, grouped


def _validate_groups(groups: dict[str, list[int]], n_columns: int) -> None:
    indices = [index for group in groups.values() for index in group]
    if (
        not groups
        or any(not isinstance(index, (int, np.integer)) or isinstance(index, bool) for index in indices)
        or sorted(indices) != list(range(n_columns))
    ):
        raise ValueError("Gruplar her dönüştürülmüş sütunu tam bir kez içermeli.")


def grouped_permutation_importance(
    model,
    matrix: pd.DataFrame | np.ndarray,
    y,
    names: list[str] | tuple[str, ...],
    groups: dict[str, list[int]],
    permutations: np.ndarray,
    progress_label: str | None = None,
) -> tuple[float, pd.DataFrame]:
    values = np.asarray(matrix, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    names = list(names)
    if (
        values.ndim != 2 or target.ndim != 1 or len(values) != len(target) or len(target) < 2
        or values.shape[1] != len(names) or len(names) != len(set(names))
        or not np.isfinite(values).all() or not np.isfinite(target).all()
    ):
        raise ValueError("Permutation girdileri sonlu olmalı ve boyutları eşleşmeli.")
    _validate_groups(groups, values.shape[1])
    permutation_values = np.asarray(permutations)
    if (
        permutation_values.ndim != 2 or permutation_values.shape[1] != len(target)
        or any(not np.array_equal(np.sort(row), np.arange(len(target))) for row in permutation_values)
    ):
        raise ValueError("Permütasyonlar her satırın bijeksiyonunu içermeli.")

    def clipped_rmse(data: np.ndarray) -> float:
        prediction = np.asarray(model.predict(pd.DataFrame(data, columns=names)), dtype=np.float64)
        if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise ValueError("Model permutation tahmini geçersiz.")
        return float(np.sqrt(mean_squared_error(target, np.clip(prediction, 0.0, None))))

    baseline = clipped_rmse(values)
    records = []
    for completed, (feature, columns) in enumerate(groups.items(), start=1):
        deltas = []
        for permutation in permutation_values:
            changed = values.copy()
            changed[:, columns] = values[permutation][:, columns]
            deltas.append(clipped_rmse(changed) - baseline)
        records.append({
            "feature": feature,
            "n_columns": len(columns),
            "importance_mean_rmse_increase": float(np.mean(deltas)),
            "importance_std": float(np.std(deltas, ddof=0)),
            **{f"repeat_{index + 1}": float(value) for index, value in enumerate(deltas)},
        })
        if progress_label:
            print(f"{progress_label}: grouped permutation {completed}/{len(groups)} groups.", flush=True)
    table = pd.DataFrame(records).sort_values(
        ["importance_mean_rmse_increase", "feature"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    table.insert(1, "rank", np.arange(1, len(table) + 1))
    return baseline, table


def common_permutation_sample(n_rows: int = _VALIDATION_ROWS, sample_size: int = _PERMUTATION_SIZE,
                              random_state: int = _RANDOM_STATE) -> np.ndarray:
    if sample_size < 2 or sample_size > n_rows:
        raise ValueError("Permutation sample size 2 ile validation satır sayısı arasında olmalı.")
    return np.sort(np.random.default_rng(random_state).choice(n_rows, sample_size, replace=False))


def _sample_keys(keys: pd.DataFrame, positions: np.ndarray) -> pd.DataFrame:
    selected = keys.iloc[positions][["station", "datetime"]].reset_index(drop=True).copy()
    selected["datetime"] = pd.to_datetime(selected["datetime"], errors="raise")
    selected.insert(0, "validation_position", positions.astype(np.int64))
    return selected


def _select_local_index(sample_keys: pd.DataFrame) -> int:
    if sample_keys.empty or not {"datetime", "validation_position"}.issubset(sample_keys.columns):
        raise ValueError("Local SHAP selection requires sample datetime and validation_position.")
    times = pd.to_datetime(sample_keys["datetime"], errors="raise")
    if times.isna().any():
        raise ValueError("SHAP sample keys include missing timestamps.")
    return min(
        range(len(sample_keys)),
        key=lambda index: (times.iloc[index], int(sample_keys.iloc[index]["validation_position"])),
    )


def _verify_common_validation(contexts: dict[str, dict]) -> None:
    first = contexts["S1"]["bundle"]
    second = contexts["S2"]["bundle"]
    if first.manifest.get("data_version") != DATA_VERSION or second.manifest.get("data_version") != DATA_VERSION:
        raise ValueError("Validation data_version beklenen v5 sözleşmesiyle uyuşmuyor.")
    if len(first.X) != _VALIDATION_ROWS or len(second.X) != _VALIDATION_ROWS:
        raise ValueError("S1/S2 validation satır sayısı beklenen 61823 değil.")
    _verify_paired_validation(first, second)
    for scenario, context in contexts.items():
        predictor, bundle = context["predictor"], context["bundle"]
        preprocessor = predictor._pipeline.named_steps["preprocessor"]
        model = predictor._pipeline.named_steps["model"]
        if bundle.manifest.get("data_version") != context["metadata"]["data_version"]:
            raise ValueError(f"{scenario}: validation data_version metadata ile uyuşmuyor.")
        if bundle.X.columns.tolist() != list(predictor.required_features):
            raise ValueError(f"{scenario}: ham validation feature order uyuşmuyor.")
        if feature_order_hash(bundle.X.columns) != context["metadata"]["feature_order_sha256"]:
            raise ValueError(f"{scenario}: ham feature hash uyuşmuyor.")
        if list(preprocessor.feature_list) != list(predictor.required_features):
            raise ValueError(f"{scenario}: fitted preprocessor feature order uyuşmuyor.")
        if preprocessor.scale is not False:
            raise ValueError(f"{scenario}: fitted preprocessor scale=False olmalı.")
        if model.get_params() != context["metadata"]["model_params"]:
            raise ValueError(f"{scenario}: model params metadata ile uyuşmuyor.")
        names = [str(name) for name in preprocessor.get_feature_names_out()]
        if names != context["metadata"]["transformed_feature_names"]:
            raise ValueError(f"{scenario}: transformed feature names metadata ile uyuşmuyor.")
        if len(names) != (62 if scenario == "S1" else 100):
            raise ValueError(f"{scenario}: transformed feature count beklenmeyen.")


def _verify_paired_validation(first, second) -> None:
    for bundle in (first, second):
        keys = bundle.keys[["station", "datetime"]].copy()
        keys["datetime"] = pd.to_datetime(keys["datetime"], errors="raise")
        if keys.isna().any().any() or keys.duplicated(["station", "datetime"]).any():
            raise ValueError("Validation station/datetime anahtarları eksik veya yinelenmiş.")
    pd.testing.assert_frame_equal(
        first.keys[["station", "datetime"]].reset_index(drop=True),
        second.keys[["station", "datetime"]].reset_index(drop=True),
        check_dtype=False,
    )
    np.testing.assert_array_equal(first.y, second.y)


def _prepare_contexts(root: Path, data_dir: Path, predictions_dir: Path) -> dict[str, dict]:
    contexts = {}
    for scenario in _SCENARIOS:
        predictor = load_predictor(scenario, repository_root=root)
        verification = check_validation(
            predictor,
            repository_root=root,
            data_dir=data_dir,
            predictions_dir=predictions_dir,
        )
        bundle = load_random_forest_data(data_dir, scenario, "validation")
        metadata_path = root / "artifacts" / predictor.run_id / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        csv_path = predictions_dir / f"{predictor.run_id}_validation.csv"
        trusted = _TRUSTED_MODELS[scenario]
        if _sha256(csv_path) != trusted["validation_csv_sha256"]:
            raise ValueError(f"{scenario}: validation prediction CSV hash değişmiş.")
        predictions = pd.read_csv(csv_path, float_precision="round_trip")
        sample_prediction = predictor.predict_batch(bundle.X)
        if not np.allclose(
            sample_prediction["pm25_clip_zero"].to_numpy(dtype=np.float64),
            predictions["y_pred"].to_numpy(dtype=np.float64),
            atol=1e-10,
            rtol=1e-12,
            equal_nan=False,
        ):
            raise ValueError(f"{scenario}: inference ve kayıtlı validation tahminleri uyuşmuyor.")
        contexts[scenario] = {
            "predictor": predictor,
            "bundle": bundle,
            "metadata": metadata,
            "predictions": predictions,
            "verification": verification,
            "model_path": root / "artifacts" / predictor.run_id / "pipeline.joblib",
            "metadata_path": metadata_path,
            "prediction_path": csv_path,
            "groups": _groups_for_preprocessor(
                predictor._pipeline.named_steps["preprocessor"], predictor.required_features
            ),
        }
    _verify_common_validation(contexts)
    return contexts


def _model_provenance(context: dict) -> dict:
    scenario = context["predictor"].scenario
    return {
        "run_id": context["predictor"].run_id,
        "model_sha256": _sha256(context["model_path"]),
        "metadata_sha256": _sha256(context["metadata_path"]),
        "validation_prediction_sha256": _sha256(context["prediction_path"]),
        "fold_preprocessor_sha256": _FOLD_PREPROCESSOR_SHA256,
        "feature_order_sha256": context["metadata"]["feature_order_sha256"],
        "validation_input_sha256": context["bundle"].source_sha256,
        "model_params": context["metadata"]["model_params"],
        "validation_rows": len(context["bundle"].X),
        "validation_metrics": context["verification"]["metrics"],
        "transformed_feature_count": len(
            context["predictor"]._pipeline.named_steps["preprocessor"].get_feature_names_out()
        ),
    }


def _environment() -> dict:
    import shap

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "shap": shap.__version__,
    }


def _publish_analysis(final_dir: Path, writer) -> Path:
    if final_dir.exists():
        raise FileExistsError(f"Analysis output already exists: {final_dir}")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{final_dir.name}.", dir=final_dir.parent))
    try:
        writer(staging)
        if final_dir.exists():
            raise FileExistsError(f"Analysis output appeared during run: {final_dir}")
        staging.replace(final_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final_dir


def _output_hashes(directory: Path, manifest_name: str) -> dict[str, dict]:
    return {
        path.name: {"sha256": _sha256(path), "size_bytes": path.stat().st_size}
        for path in sorted(directory.iterdir())
        if path.is_file() and path.name != manifest_name
    }


def _write_mdi(contexts: dict[str, dict], output: Path, root: Path) -> Path:
    started = time.perf_counter()
    results = {}
    for scenario, context in contexts.items():
        model = context["predictor"]._pipeline.named_steps["model"]
        prep = context["predictor"]._pipeline.named_steps["preprocessor"]
        results[scenario] = mdi_importance(model, prep, context["predictor"].required_features)

    def writer(staging: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for scenario, (transformed, grouped) in results.items():
            transformed.to_csv(staging / f"{scenario}_transformed_importance.csv", index=False, float_format="%.17g")
            grouped.to_csv(staging / f"{scenario}_grouped_importance.csv", index=False, float_format="%.17g")
        with plt.rc_context({"font.size": 9, "axes.grid": True, "grid.alpha": 0.2}):
            figure, axes = plt.subplots(1, 2, figsize=(14, 8))
            for axis, scenario in zip(axes, _SCENARIOS):
                top = results[scenario][1].head(15).iloc[::-1]
                axis.barh(top["feature"], top["importance"], color="#537895" if scenario == "S1" else "#dd8452")
                axis.set_title(f"{scenario}: Top 15 source features")
                axis.set_xlabel("Mean Decrease in Impurity (dimensionless)")
                axis.set_ylabel("Source feature")
            figure.suptitle("Random Forest MDI; training-derived, not causal or validation importance")
            figure.tight_layout()
            figure.savefig(staging / "01_grouped_mdi_importance.png", dpi=300, bbox_inches="tight")
            plt.close(figure)
        sources = {
            "method": "RandomForestRegressor.feature_importances_ (MDI)",
            "split": "validation used only for integrity checks; importance is training-derived",
            "environment": _environment(),
            "models": {scenario: _model_provenance(context) for scenario, context in contexts.items()},
            "feature_grouping": "Fitted FoldPreprocessor num_cols_, cat_cols_, OneHotEncoder categories_ and transformed names.",
            "analysis_seconds": time.perf_counter() - started,
            "test_data_used": False,
            "model_refitted": False,
            "limitations": _LIMITATIONS["mdi"],
        }
        sources["outputs"] = _output_hashes(staging, "mdi_sources.json")
        _write_json(staging / "mdi_sources.json", sources)

    return _publish_analysis(output, writer)


def _sample_compatibility(root: Path, keys: pd.DataFrame) -> dict:
    path = root / _GB_SAMPLE
    if not path.is_file():
        return {"available": False, "compatible": False, "reason": "tracked GB sample_keys.csv unavailable"}
    gb = pd.read_csv(path, float_precision="round_trip")
    expected_positions = common_permutation_sample()
    required = {"validation_position", "station", "datetime"}
    if not required.issubset(gb.columns):
        return {"available": True, "compatible": False, "reason": "GB sample has unexpected columns",
                "sample_sha256": _sha256(path)}
    ours = _sample_keys(keys, expected_positions)
    actual = gb[["validation_position", "station", "datetime"]].copy()
    actual["datetime"] = pd.to_datetime(actual["datetime"], errors="raise")
    matches = (
        actual["validation_position"].to_numpy().tolist() == ours["validation_position"].to_numpy().tolist()
        and actual["station"].tolist() == ours["station"].tolist()
        and np.array_equal(actual["datetime"].to_numpy(), ours["datetime"].to_numpy())
    )
    return {
        "available": True,
        "compatible": bool(matches),
        "sample_sha256": _sha256(path),
        "matched_rows": int(matches) * len(ours) if matches else 0,
        "row_count": len(actual),
        "reason": None if matches else "positions or station/datetime keys differ; reported without substitution",
    }


def _shared_permutations(sample_size: int, n_repeats: int, seed: int) -> np.ndarray:
    if n_repeats < 1:
        raise ValueError("n_repeats positive integer olmalı.")
    rng = np.random.default_rng(seed)
    return np.asarray([rng.permutation(sample_size) for _ in range(n_repeats)], dtype=np.int64)


def _write_permutation(
    contexts: dict[str, dict],
    output: Path,
    root: Path,
    sample_size: int,
    n_repeats: int,
) -> Path:
    started = time.perf_counter()
    if sample_size != _PERMUTATION_SIZE:
        raise ValueError("Ortak sample_keys karşılaştırması için sample_size tam 2000 olmalı.")
    positions = common_permutation_sample(sample_size=sample_size)
    permutations = _shared_permutations(sample_size, n_repeats, _RANDOM_STATE)
    sample_keys_by_scenario = {}
    matrices, baselines, tables = {}, {}, {}
    for scenario, context in contexts.items():
        bundle = context["bundle"]
        predictor = context["predictor"]
        transformed = predictor._pipeline.named_steps["preprocessor"].transform(bundle.X.iloc[positions])
        names = [str(name) for name in predictor._pipeline.named_steps["preprocessor"].get_feature_names_out()]
        if list(transformed.columns) != names or transformed.shape != (sample_size, len(names)):
            raise ValueError(f"{scenario}: transformed permutation matrix shape/order mismatch.")
        matrix = transformed.to_numpy(dtype=np.float64, copy=True)
        if not np.isfinite(matrix).all():
            raise ValueError(f"{scenario}: non-finite transformed permutation matrix.")
        keys = _sample_keys(bundle.keys, positions)
        sample_keys_by_scenario[scenario] = keys
        recorded = context["predictions"].iloc[positions]["y_pred"].to_numpy(dtype=np.float64)
        independent = np.clip(
            np.asarray(predictor._pipeline.named_steps["model"].predict(transformed), dtype=np.float64),
            0.0, None,
        )
        if not np.allclose(independent, recorded, atol=1e-10, rtol=1e-12, equal_nan=False):
            raise ValueError(f"{scenario}: sample predictions disagree with saved validation CSV.")
        matrices[scenario] = (transformed, matrix, names, bundle.y[positions])
        print(f"{scenario}: transformed {sample_size} validation rows once.", flush=True)

    pd.testing.assert_frame_equal(sample_keys_by_scenario["S1"], sample_keys_by_scenario["S2"])
    for scenario, context in contexts.items():
        _, matrix, names, target = matrices[scenario]
        model = context["predictor"]._pipeline.named_steps["model"]
        baselines[scenario], tables[scenario] = grouped_permutation_importance(
            model, matrix, target, names, context["groups"], permutations,
            progress_label=scenario,
        )

    compatibility = _sample_compatibility(root, contexts["S1"]["bundle"].keys)

    def writer(staging: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for scenario in _SCENARIOS:
            tables[scenario].to_csv(
                staging / f"{scenario}_grouped_permutation.csv", index=False, float_format="%.17g"
            )
        sample_keys_by_scenario["S1"].to_csv(staging / "sample_keys.csv", index=False)
        with plt.rc_context({"font.size": 9, "axes.grid": True, "grid.alpha": 0.2}):
            figure, axes = plt.subplots(1, 2, figsize=(14, 8))
            for axis, scenario in zip(axes, _SCENARIOS):
                top = tables[scenario].head(15).iloc[::-1]
                axis.barh(
                    top["feature"], top["importance_mean_rmse_increase"],
                    xerr=top["importance_std"], capsize=2,
                    color="#537895" if scenario == "S1" else "#dd8452",
                )
                axis.axvline(0.0, color="#333333", linewidth=0.8)
                axis.set_title(f"{scenario}: Top 15 grouped permutation")
                axis.set_xlabel("Sample clipped RMSE increase (µg/m³); mean ± repeat SD")
                axis.set_ylabel("Source feature")
            figure.suptitle("Error bars show repeat variability, not confidence intervals")
            figure.tight_layout()
            figure.savefig(staging / "01_grouped_permutation_importance.png", dpi=300, bbox_inches="tight")
            plt.close(figure)
        source = {
            "method": "Grouped transformed-space marginal permutation",
            "split": "validation",
            "environment": _environment(),
            "sample_size": sample_size,
            "sample_random_state": _RANDOM_STATE,
            "sample_positions": positions.tolist(),
            "n_repeats": n_repeats,
            "permutation_random_state": _RANDOM_STATE,
            "permutations_reused_across_groups_and_scenarios": True,
            "metric": "clipped RMSE",
            "sample_baseline_rmse": baselines,
            "sample_keys_compatibility": compatibility,
            "models": {scenario: _model_provenance(context) for scenario, context in contexts.items()},
            "analysis_seconds": time.perf_counter() - started,
            "test_data_used": False,
            "model_refitted": False,
            "limitations": _LIMITATIONS["permutation"],
        }
        source["outputs"] = _output_hashes(staging, "permutation_sources.json")
        _write_json(staging / "permutation_sources.json", source)

    return _publish_analysis(output, writer)


def shap_grouped_tables(values: np.ndarray, names: list[str], groups: dict[str, list[int]]) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(names) or not np.isfinite(matrix).all():
        raise ValueError("SHAP values finite ve transformed özellik boyutlarıyla uyumlu olmalı.")
    _validate_groups(groups, matrix.shape[1])
    transformed = pd.DataFrame({
        "feature": names,
        "mean_abs_shap": np.abs(matrix).mean(axis=0),
        "mean_signed_shap": matrix.mean(axis=0),
    }).sort_values(["mean_abs_shap", "feature"], ascending=[False, True], kind="stable").reset_index(drop=True)
    transformed.insert(1, "rank", np.arange(1, len(transformed) + 1))
    grouped_values = np.column_stack([matrix[:, indices].sum(axis=1) for indices in groups.values()])
    grouped = pd.DataFrame({
        "feature": list(groups),
        "mean_abs_shap": np.abs(grouped_values).mean(axis=0),
        "mean_signed_shap": grouped_values.mean(axis=0),
    }).sort_values(["mean_abs_shap", "feature"], ascending=[False, True], kind="stable").reset_index(drop=True)
    grouped.insert(1, "rank", np.arange(1, len(grouped) + 1))
    if not np.allclose(grouped_values.sum(axis=1), matrix.sum(axis=1), atol=1e-10, rtol=1e-12):
        raise ValueError("Gruplanmış işaretli SHAP katkıları toplamı korunmadı.")
    return transformed, grouped, grouped_values


def _shap_array(explainer, matrix: pd.DataFrame, *, check_additivity: bool) -> np.ndarray:
    result = explainer.shap_values(matrix, check_additivity=check_additivity)
    values = np.asarray(result, dtype=np.float64)
    if values.shape != matrix.shape or not np.isfinite(values).all():
        raise ValueError(f"SHAP matrix shape/finite check failed: {values.shape} != {matrix.shape}")
    return values


def _shap_scenario_provenance(metadata_by_scenario: dict[str, dict]) -> dict[str, dict]:
    fields = (
        "matrix_shape",
        "pilot_seconds",
        "analysis_seconds",
        "max_additivity_error",
        "mean_absolute_additivity_error",
        "pilot_max_additivity_error",
    )
    return {
        scenario: {field: metadata[field] for field in fields}
        for scenario, metadata in metadata_by_scenario.items()
    }


def _write_shap(
    contexts: dict[str, dict],
    output: Path,
    sample_size: int,
    batch_size: int = 25,
) -> Path:
    import shap

    started = time.perf_counter()
    permutation_positions = common_permutation_sample()
    if sample_size < 1 or sample_size > len(permutation_positions):
        raise ValueError("SHAP sample size must be within the common 2000-row sample.")
    relative = np.sort(
        np.random.default_rng(_RANDOM_STATE).choice(
            len(permutation_positions), sample_size, replace=False
        )
    )
    positions = permutation_positions[relative]
    values_by_scenario = {}
    metadata_by_scenario = {}
    samples = {}
    for scenario, context in contexts.items():
        predictor, bundle = context["predictor"], context["bundle"]
        prep = predictor._pipeline.named_steps["preprocessor"]
        model = predictor._pipeline.named_steps["model"]
        raw_sample = bundle.X.iloc[positions]
        matrix = prep.transform(raw_sample)
        names = [str(name) for name in prep.get_feature_names_out()]
        if list(matrix.columns) != names:
            raise ValueError(f"{scenario}: SHAP transformed feature order mismatch.")
        matrix_values = matrix.to_numpy(dtype=np.float64, copy=True)
        if matrix_values.shape != (sample_size, len(names)) or not np.isfinite(matrix_values).all():
            raise ValueError(f"{scenario}: SHAP transformed sample shape/finite check failed.")
        groups = context["groups"]
        _validate_groups(groups, len(names))
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
        expected = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
        if expected.size != 1 or not np.isfinite(expected).all():
            raise ValueError(f"{scenario}: SHAP expected value is invalid.")

        pilot_start = time.perf_counter()
        pilot = _shap_array(explainer, matrix.iloc[:min(5, sample_size)], check_additivity=True)
        pilot_elapsed = time.perf_counter() - pilot_start
        pilot_prediction = np.asarray(model.predict(matrix.iloc[:len(pilot)]), dtype=np.float64)
        pilot_reconstruction = float(expected[0]) + pilot.sum(axis=1)
        pilot_errors = np.abs(pilot_prediction - pilot_reconstruction)
        if not np.allclose(pilot_prediction, pilot_reconstruction, atol=1e-3, rtol=1e-5):
            raise ValueError(f"{scenario}: SHAP pilot additivity check failed.")
        print(
            f"{scenario}: SHAP pilot {len(pilot)}x{len(names)} completed in {pilot_elapsed:.3f}s "
            f"(max additivity {pilot_errors.max():.6g}).",
            flush=True,
        )

        started_full = time.perf_counter()
        chunks = []
        for begin in range(0, sample_size, batch_size):
            end = min(begin + batch_size, sample_size)
            chunks.append(_shap_array(explainer, matrix.iloc[begin:end], check_additivity=False))
            print(f"{scenario}: SHAP {end}/{sample_size} rows.", flush=True)
        shap_values = np.concatenate(chunks, axis=0)
        raw_predictions = np.asarray(model.predict(matrix), dtype=np.float64)
        clipped_predictions = np.clip(raw_predictions, 0.0, None)
        reconstructed = float(expected[0]) + shap_values.sum(axis=1)
        errors = np.abs(raw_predictions - reconstructed)
        if (
            shap_values.shape != (sample_size, len(names))
            or raw_predictions.shape != (sample_size,)
            or not np.isfinite(raw_predictions).all()
            or not np.isfinite(clipped_predictions).all()
            or not np.allclose(raw_predictions, reconstructed, atol=1e-3, rtol=1e-5)
        ):
            raise ValueError(f"{scenario}: full SHAP additivity or prediction check failed.")
        saved_predictions = context["predictions"].iloc[positions]["y_pred"].to_numpy(dtype=np.float64)
        if not np.allclose(clipped_predictions, saved_predictions, atol=1e-10, rtol=1e-12, equal_nan=False):
            raise ValueError(f"{scenario}: SHAP sample predictions differ from saved validation CSV.")
        samples[scenario] = _sample_keys(bundle.keys, positions)
        values_by_scenario[scenario] = (shap_values, matrix, names, raw_predictions, clipped_predictions, reconstructed)
        metadata_by_scenario[scenario] = {
            "expected_value": float(expected[0]),
            "max_additivity_error": float(errors.max()),
            "mean_absolute_additivity_error": float(errors.mean()),
            "pilot_max_additivity_error": float(pilot_errors.max()),
            "pilot_seconds": pilot_elapsed,
            "analysis_seconds": time.perf_counter() - started_full,
            "matrix_shape": [int(matrix_values.shape[0]), int(matrix_values.shape[1])],
        }

    pd.testing.assert_frame_equal(samples["S1"], samples["S2"])
    local_index = _select_local_index(samples["S1"])
    result_tables = {}
    for scenario in _SCENARIOS:
        shap_values, matrix, names, raw_pred, clipped_pred, reconstructed = values_by_scenario[scenario]
        transformed_table, grouped_table, grouped_values = shap_grouped_tables(
            shap_values, names, contexts[scenario]["groups"]
        )
        result_tables[scenario] = (transformed_table, grouped_table, grouped_values)

    def writer(staging: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        local_rows = []
        for scenario in _SCENARIOS:
            values, matrix, names, raw_pred, clipped_pred, reconstructed = values_by_scenario[scenario]
            transformed_table, grouped_table, grouped_values = result_tables[scenario]
            transformed_table.to_csv(staging / f"{scenario}_shap_transformed.csv", index=False, float_format="%.17g")
            grouped_table.to_csv(staging / f"{scenario}_shap_grouped.csv", index=False, float_format="%.17g")
            keys = samples[scenario].copy()
            keys["y_true"] = contexts[scenario]["bundle"].y[positions]
            values_frame = pd.DataFrame(values, columns=[f"shap__{name}" for name in names])
            sample_values = keys.drop(columns=["y_true"]).reset_index(drop=True)
            for name in ("station", "datetime"):
                sample_values[name] = keys[name].to_numpy()
            values_frame = pd.concat([sample_values, values_frame], axis=1)
            values_frame["y_true"] = contexts[scenario]["bundle"].y[positions]
            values_frame["expected_value"] = metadata_by_scenario[scenario]["expected_value"]
            values_frame["raw_prediction"] = raw_pred
            values_frame["clipped_prediction"] = clipped_pred
            values_frame["reconstructed_prediction"] = reconstructed
            values_frame.to_csv(
                staging / f"{scenario}_shap_values.csv",
                index=False,
                float_format="%.17g",
            )
            sample_matrix = matrix
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                values, sample_matrix, feature_names=names, max_display=min(20, len(names)),
                show=False, plot_size=None,
            )
            plt.title(f"{scenario}: Tree SHAP for raw PM2.5 prediction")
            plt.tight_layout()
            plt.savefig(staging / f"{scenario}_shap_beeswarm.png", dpi=300, bbox_inches="tight")
            plt.close()

            model = contexts[scenario]["predictor"]._pipeline.named_steps["model"]
            explanation = shap.Explanation(
                values=values[local_index],
                base_values=metadata_by_scenario[scenario]["expected_value"],
                data=matrix.iloc[local_index].to_numpy(dtype=np.float64),
                feature_names=names,
            )
            plt.figure(figsize=(10, 8))
            shap.plots.waterfall(explanation, max_display=15, show=False)
            plt.title(f"{scenario}: local raw PM2.5 explanation")
            plt.tight_layout()
            plt.savefig(staging / f"{scenario}_shap_waterfall.png", dpi=300, bbox_inches="tight")
            plt.close()

            position = int(samples[scenario].iloc[local_index]["validation_position"])
            key_row = contexts[scenario]["bundle"].keys.iloc[position]
            local_rows.append({
                "scenario": scenario,
                "station": key_row["station"],
                "datetime": pd.Timestamp(key_row["datetime"]),
                "validation_position": position,
                "y_true": float(contexts[scenario]["bundle"].y[position]),
                "expected_value": metadata_by_scenario[scenario]["expected_value"],
                "raw_prediction": float(raw_pred[local_index]),
                "clipped_prediction": float(clipped_pred[local_index]),
                "reconstructed_prediction": float(reconstructed[local_index]),
                "additivity_error": float(raw_pred[local_index] - reconstructed[local_index]),
            })

        samples["S1"].to_csv(staging / "sample_keys.csv", index=False)
        local_frame = pd.DataFrame(local_rows)
        local_frame.to_csv(staging / "local_explanations.csv", index=False, float_format="%.17g")
        with plt.rc_context({"font.size": 9, "axes.grid": True, "grid.alpha": 0.2}):
            figure, axes = plt.subplots(1, 2, figsize=(14, 8))
            for axis, scenario in zip(axes, _SCENARIOS):
                grouped = result_tables[scenario][1].head(15).iloc[::-1]
                axis.barh(grouped["feature"], grouped["mean_abs_shap"],
                          color="#537895" if scenario == "S1" else "#dd8452")
                axis.set_title(f"{scenario}: Top 15 grouped SHAP")
                axis.set_xlabel("Mean absolute grouped contribution (µg/m³)")
                axis.set_ylabel("Source feature")
            figure.tight_layout()
            figure.savefig(staging / "01_grouped_shap_importance.png", dpi=300, bbox_inches="tight")
            plt.close(figure)

        sources = {
            "method": "TreeExplainer(tree_path_dependent, model_output=raw)",
            "shap_version": shap.__version__,
            "environment": _environment(),
            "split": "validation",
            "sample_size": sample_size,
            "sample_seed": _RANDOM_STATE,
            "sample_positions": positions.tolist(),
            "common_permutation_sample_size": len(permutation_positions),
            "sample_selection": "uniform without replacement from common 2000-row validation sample; sorted positions",
            "local_validation_position": int(samples["S1"].iloc[local_index]["validation_position"]),
            "expected_value": {scenario: metadata_by_scenario[scenario]["expected_value"] for scenario in _SCENARIOS},
            "additivity": {
                scenario: {
                    key: value for key, value in metadata_by_scenario[scenario].items()
                    if "additivity" in key or key == "expected_value"
                }
                for scenario in _SCENARIOS
            },
            "scenario_analysis": _shap_scenario_provenance(metadata_by_scenario),
            "models": {scenario: _model_provenance(context) for scenario, context in contexts.items()},
            "analysis_seconds": time.perf_counter() - started,
            "test_data_used": False,
            "model_refitted": False,
            "limitations": _LIMITATIONS["shap"],
        }
        sources["outputs"] = _output_hashes(staging, "shap_sources.json")
        _write_json(staging / "shap_sources.json", sources)

    return _publish_analysis(output, writer)


def _analysis_destination(root: Path, mode: str, output_dir: str | Path | None, output_root: str | Path | None) -> Path:
    if output_dir is not None:
        if mode == "all":
            raise ValueError("--output-dir applies to one analysis; use --output-root with --mode all.")
        destination = Path(output_dir)
        return destination if destination.is_absolute() else root / destination
    base = Path(output_root) if output_root is not None else root / "results" / "figures"
    if not base.is_absolute():
        base = root / base
    return base / _DEFAULT_OUTPUTS[mode]


def run_analysis(
    mode: str,
    *,
    repository_root: str | Path = ".",
    data_dir: str | Path | None = None,
    predictions_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    sample_size: int = _PERMUTATION_SIZE,
    n_repeats: int = _PERMUTATION_REPEATS,
    shap_sample_size: int = 300,
) -> dict[str, Path]:
    if mode not in ("mdi", "permutation", "shap", "all"):
        raise ValueError("mode must be mdi, permutation, shap, or all.")
    root = Path(repository_root).resolve()
    data_path = Path(data_dir) if data_dir is not None else Path("artifacts/s1_s2_modeling/02_preprocessed_data")
    predictions_path = Path(predictions_dir) if predictions_dir is not None else Path("results/predictions")
    data_path = data_path if data_path.is_absolute() else root / data_path
    predictions_path = predictions_path if predictions_path.is_absolute() else root / predictions_path
    modes = ("mdi", "permutation", "shap") if mode == "all" else (mode,)
    destinations = {
        item: _analysis_destination(root, item, output_dir, output_root)
        for item in modes
    }
    if mode != "all" and destinations[mode].exists():
        raise FileExistsError(f"Analysis output already exists: {destinations[mode]}")
    contexts = _prepare_contexts(root, data_path, predictions_path)
    results = {}
    for item in modes:
        destination = destinations[item]
        if destination.exists():
            print(f"{item}: existing completed directory skipped: {destination}", flush=True)
            continue
        if item == "mdi":
            results[item] = _write_mdi(contexts, destination, root)
        elif item == "permutation":
            results[item] = _write_permutation(contexts, destination, root, sample_size, n_repeats)
        else:
            results[item] = _write_shap(contexts, destination, shap_sample_size)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mdi", "permutation", "shap", "all"), required=True)
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--data-dir")
    parser.add_argument("--predictions-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--output-root")
    parser.add_argument("--sample-size", type=int, default=_PERMUTATION_SIZE)
    parser.add_argument("--n-repeats", type=int, default=_PERMUTATION_REPEATS)
    parser.add_argument("--shap-sample-size", type=int, default=300)
    args = parser.parse_args()
    outputs = run_analysis(**vars(args))
    for name, path in outputs.items():
        print(f"{name}: {path}", flush=True)


if __name__ == "__main__":
    main()
