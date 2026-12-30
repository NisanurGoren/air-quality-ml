"""Seçilmiş XGBoost Pipeline'ını yalnızca onaylı protokolle testte değerlendirir.

Protokol JSON'u schema_version=1, approved=true, approval_reference,
selection_sha256, train_validation_refit_decision="keep_outer_train",
prediction_policy="clip_zero", class_policy, rolling, success_criterion ve
test_parquet_sha256 içerir. SHA256 eşlemesi iki senaryonun ham test girdilerini
ve ortak hedef, anahtar ve bağlam Parquet dosyalarını kapsar.
Rolling için window="(t-24h,t]", group_key="station", same_split=true ve
min_paired_hours gereklidir. Başarı ölçütü comparison_model="linear_regression",
min_relative_rmse_reduction=0.10 ve min_level_accuracy=0.80 içerir.
accuracy_scale açıkça "hourly" veya "rolling_24h" olmalıdır.
Onaylı protokolün SHA256 değeri JSON'dan bağımsız olarak CLI'ya verilir.
"""

import argparse
import ast
import json
import re
from hashlib import sha256
from inspect import getfile
from io import BytesIO
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from ...features.fold_preprocessor import FoldPreprocessor
from .data_integration import (
    DATA_VERSION, DEFAULT_DATA_DIR, _CONTRACT_FILE, _FEATURES, _HOURS_FILE,
    _read_split_manifest, _read_split_tables, _require_pyarrow, _split_table_names, _validate_rows,
)
from .evaluation import _validate_class_policy, evaluate_air_quality, evaluate_regression
from .exports import (
    _check_estimator, _ensure_new, _evaluation_paths, _json_value, _validate_run,
    save_evaluation_outputs,
)
from .feature_importance import _booster_feature_names, _raw_feature_names
from .prediction_policy import apply_prediction_policy
from .rolling_evaluation import _validate_min_periods, evaluate_rolling_averages
from .run_real_data import _dependency_versions, _parameter_values


DEFAULT_SELECTION = Path("results/metrics/xgboost_model_selection.json")


def _object(value, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} bir JSON nesnesi olmalı.")
    return value


def _decode_json(contents: bytes, label: str) -> dict:
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"{label} yinelenen JSON anahtarı içeriyor.")
        return result

    return _object(json.loads(contents.decode("utf-8-sig"), object_pairs_hook=unique_keys), label)


def _checked_bytes(path: Path, expected, label: str) -> bytes:
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"{label} SHA256 kaydı geçersiz.")
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != expected:
        raise ValueError(f"{label} SHA256 değeri uyuşmuyor.")
    return contents


def _read_approval(protocol_path: Path, protocol_sha256: str, selection_sha256: str) -> dict:
    protocol = _decode_json(_checked_bytes(protocol_path, protocol_sha256, "Protokol"), "Protokol")
    reference = protocol.get("approval_reference")
    if (
        type(protocol.get("schema_version")) is not int or protocol["schema_version"] != 1
        or protocol.get("approved") is not True or not isinstance(reference, str) or not reference.strip()
        or protocol.get("selection_sha256") != selection_sha256
    ):
        raise ValueError("Model seçimine bağlı, kaynak referansı içeren sabitlenmiş onay gerekli.")
    if protocol.get("train_validation_refit_decision") != "keep_outer_train":
        raise ValueError("Refit kararı bekliyor veya desteklenmiyor. Mevcut outer-train modeli onaylanmalı.")
    if protocol.get("prediction_policy") != "clip_zero":
        raise ValueError("Final protokolü clip_zero tahmin politikasını belirtmeli.")
    _validate_class_policy(protocol.get("class_policy"))
    rolling = _object(protocol.get("rolling"), "Rolling protokolü")
    if (
        rolling.get("window") != "(t-24h,t]" or rolling.get("group_key") != "station"
        or rolling.get("same_split") is not True
    ):
        raise ValueError("Rolling protokolü aynı bölümde istasyon bazında (t-24h,t] penceresi kullanmalı.")
    _validate_min_periods(rolling.get("min_paired_hours"))
    criterion = _object(protocol.get("success_criterion"), "Başarı ölçütü")
    if (
        criterion.get("comparison_model") != "linear_regression"
        or criterion.get("min_relative_rmse_reduction") != 0.10
        or criterion.get("min_level_accuracy") != 0.80
        or criterion.get("accuracy_scale") not in ("hourly", "rolling_24h")
    ):
        raise ValueError("Başarı ölçütü Linear Regression'a göre %10 RMSE azalması, "
                         "%80 seviye doğruluğu ve açık accuracy_scale gerektirir.")
    expected = _object(protocol.get("test_parquet_sha256"), "Test Parquet SHA256 referansları")
    files = {name for scenario in _FEATURES for name in _split_table_names(scenario, "test")}
    if expected.keys() != files or any(
        not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in expected.values()
    ):
        raise ValueError("Test Parquet SHA256 referansları iki senaryonun beş dosyasını eksiksiz kapsamalı.")
    return protocol


def _read_selected_model(root: Path, scenario: str, selection: dict, entry: dict):
    run_id = entry.get("run_id")
    _validate_run(run_id, scenario)
    relative_paths = {
        "model": f"artifacts/{run_id}/model.joblib",
        "metadata": f"artifacts/{run_id}/metadata.json",
        "validation_metrics": f"results/metrics/{run_id}_validation.json",
        "cv_results": f"artifacts/{run_id}/cv_results.csv",
    }
    contents, identities = {}, {}
    for name, relative in relative_paths.items():
        record = _object(entry.get(name), name)
        path = (root / relative).resolve()
        if record.get("path") != relative or not path.is_relative_to(root):
            raise ValueError(f"{name} yolu seçilen model kimliğiyle uyuşmuyor.")
        contents[name] = _checked_bytes(path, record.get("sha256"), name)
        identities[name] = {"path": relative, "sha256": record["sha256"]}

    metadata = _decode_json(contents["metadata"], "Model metadata")
    validation = _decode_json(contents["validation_metrics"], "Validation metrikleri")
    experiment = _object(metadata.get("experiment"), "Model deneyi")
    contract = _object(selection.get("evaluation_protocol"), "Seçim veri sözleşmesi")
    identity = entry["metadata"]
    if (
        any(payload.get("run_id") != run_id or payload.get("scenario") != scenario or payload.get("model") != "XGBoost"
            or payload.get("data_version") != DATA_VERSION for payload in (metadata, validation))
        or identity.get("run_id") != run_id or identity.get("scenario") != scenario
        or _object(experiment.get("git"), "Model Git kimliği").get("xgboost_code_commit") != identity.get("code_commit")
        or experiment.get("split") != "validation" or validation.get("split") != "validation"
        or experiment.get("mode") != "tune" or experiment.get("optimization_includes_refit") is not True
        or validation.get("n_samples") != selection.get("validation_observations")
        or experiment.get("contract_id") != contract.get("contract_id")
        or contract.get("data_version") != DATA_VERSION
        or _object(contract.get("search"), "Seçim arama protokolü").get("refit_scope") != "outer_train"
        or metadata.get("model_parameters") != entry.get("model_parameters")
        or validation.get("model_parameters") != entry.get("model_parameters")
        or _object(validation.get("regression_metrics"), "Validation regresyon metrikleri").get("rmse")
        != entry.get("validation_rmse")
    ):
        raise ValueError("Seçim, model kimliği, senaryo veya veri sözleşmesi uyuşmuyor.")

    names = list(_FEATURES[scenario])
    feature_hash = sha256(json.dumps(names, ensure_ascii=False).encode("utf-8")).hexdigest()
    preprocessor = _object(experiment.get("preprocessor"), "Ortak Transformer")
    if (
        any(record != names for record in (metadata.get("feature_names"), validation.get("feature_names"),
                                           experiment.get("raw_feature_names")))
        or experiment.get("raw_feature_order_sha256") != feature_hash
        or identity.get("raw_feature_order_sha256") != feature_hash
        or preprocessor.get("params") != {"feature_list": names, "scale": False}
    ):
        raise ValueError("Kaydedilmiş ham özellik sırası veya Transformer parametreleri uyuşmuyor.")
    source_hash = sha256(Path(getfile(FoldPreprocessor)).read_bytes()).hexdigest()
    if (
        preprocessor.get("class") != FoldPreprocessor.__name__
        or preprocessor.get("module") != FoldPreprocessor.__module__
        or preprocessor.get("local_source_sha256") != source_hash
        or identity.get("preprocessor_source_sha256") != source_hash
        or identity.get("preprocessor_source_commit") != preprocessor.get("source_commit")
    ):
        raise ValueError("Ortak Transformer kaynak kimliği veya SHA256 değeri uyuşmuyor.")

    cv = pd.read_csv(BytesIO(contents["cv_results"]), float_precision="round_trip")
    search = contract["search"]
    best = cv.loc[cv["rank_test_score"].eq(1)]
    cv_record = entry["cv_results"]
    if (
        len(cv) != search.get("candidates") or len(best) != 1
        or experiment.get("cv_n_splits") != search.get("cv_folds")
        or ast.literal_eval(best.iloc[0]["params"]) != cv_record.get("best_params")
        or experiment.get("best_params") != cv_record.get("best_params")
        or -best.iloc[0]["mean_test_score"] != cv_record.get("best_cv_rmse")
        or validation.get("best_cv_rmse") != cv_record.get("best_cv_rmse")
    ):
        raise ValueError("Seçilen CV adayı ve metadata uyuşmuyor.")

    # Yalnızca onayın bağladığı SHA256 ile doğrulanmış güvenilen artifact'i aç.
    model = joblib.load(BytesIO(contents["model"]))
    _check_estimator(model)
    if not isinstance(model, Pipeline) or tuple(model.named_steps) != ("preprocessor", "model"):
        raise ValueError("Kaydedilmiş XGBoost Pipeline şeması uyuşmuyor.")
    pre = model.named_steps["preprocessor"]
    xgb = model.named_steps["model"]
    if (
        type(pre) is not FoldPreprocessor or pre.scale is not False or pre.scaler_ is not None
        or list(pre.feature_list) != names or _raw_feature_names(model) != names
        or _booster_feature_names(model, xgb, None) != experiment.get("transformed_feature_names")
        or _json_value(_parameter_values(xgb.get_params())) != metadata["model_parameters"]
    ):
        raise ValueError("Pipeline özellik sırası, dönüştürülmüş şema veya model parametreleri uyuşmuyor.")
    return model, metadata, identities


def _load_test(scenario: str, directory: Path, contract_id: list, validation_rows: int,
               *, expected_sha256: dict[str, str], strict_dimensions: bool = True):
    """Ortak doğrulamaları kullanır. Yalnızca onaylı final akışı çağırır."""
    _require_pyarrow()
    contract, counts, manifest, hashes = _read_split_manifest(directory, strict_dimensions=strict_dimensions)
    if [contract["data_version"], hashes[_CONTRACT_FILE], hashes[_HOURS_FILE]] != contract_id:
        raise ValueError("Yerel test paketinin veri sözleşmesi veya manifesto SHA256 değeri uyuşmuyor.")
    if counts["validation"] != validation_rows:
        raise ValueError("Model seçiminin validation satır sayısı sözleşmeyle uyuşmuyor.")
    tables = _read_split_tables(directory, scenario, "test", hashes, expected_sha256=expected_sha256)
    X, y, keys = _validate_rows(*tables, manifest, scenario, "test", counts["test"])
    if manifest.loc[manifest["split"].ne("test"), "datetime"].max() >= keys["datetime"].min():
        raise ValueError("Test, train ve validation saatlerinden sonra başlamalı.")
    return X, y, keys, hashes


def run_final_test(
    scenario: str,
    *,
    protocol_path: Path | str,
    protocol_sha256: str,
    approve_final_test: bool = False,
    selection_path: Path | str = DEFAULT_SELECTION,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    output_dir: Path | str = "results",
    root: Path | str = ".",
) -> tuple[Path, Path, Path]:
    """Onay ve kaynak denetimlerinden sonra bir seçilmiş modeli yalnızca predict ile değerlendirir."""
    if approve_final_test is not True:
        raise ValueError("Nihai test için açık --approve-final-test onayı gerekli.")
    if scenario not in _FEATURES:
        raise ValueError("Final senaryosu S1 veya S2 olmalı.")
    root = Path(root).resolve()
    selection_bytes = (root / selection_path).read_bytes()
    selection_sha256 = sha256(selection_bytes).hexdigest()
    protocol = _read_approval(root / protocol_path, protocol_sha256, selection_sha256)
    selection = _decode_json(selection_bytes, "Model seçimi")
    entries = _object(selection.get("scenarios"), "Seçilen senaryolar")
    if (
        type(selection.get("schema_version")) is not int or selection["schema_version"] != 1
        or selection.get("model_family") != "XGBoost" or selection.get("selection_split") != "validation"
        or selection.get("selection_metric") != "hourly_rmse" or selection.get("direction") != "minimize"
        or selection.get("selection_scope") != "within_scenario"
        or type(selection.get("validation_observations")) is not int or selection["validation_observations"] < 1
        or selection.get("training_state") != "existing_outer_train_fit"
        or selection.get("train_validation_refit_decision") not in ("pending", "keep_outer_train")
        or selection.get("final_test_evaluated") is not False or entries.keys() != _FEATURES.keys()
    ):
        raise ValueError("Dış train üzerinde fit edilmiş, test öncesi sabit XGBoost seçim kaydı gerekli.")
    entry = _object(entries[scenario], scenario)
    run_id = entry.get("run_id")
    _validate_run(run_id, scenario)
    output = root / output_dir
    paths = _evaluation_paths(output, run_id, "test")
    _ensure_new(output, *paths)
    model, metadata, identities = _read_selected_model(root, scenario, selection, entry)

    contract_id = selection["evaluation_protocol"]["contract_id"]
    X, y, keys, hashes = _load_test(
        scenario, root / data_dir, contract_id, selection["validation_observations"],
        expected_sha256=protocol["test_parquet_sha256"],
    )
    start = perf_counter()
    raw = model.predict(X)
    prediction_seconds = perf_counter() - start
    prediction_policy = protocol["prediction_policy"]
    class_policy = protocol["class_policy"]
    predictions = apply_prediction_policy(raw, policy=prediction_policy)
    regression = evaluate_regression(y, predictions)
    quality = evaluate_air_quality(y, predictions, class_policy=class_policy)
    rolling = evaluate_rolling_averages(
        keys, y, raw, split="test", min_periods=protocol["rolling"]["min_paired_hours"],
        prediction_policy=prediction_policy, class_policy=class_policy,
    )
    experiment = {
        "mode": "final_test", "selection_sha256": selection_sha256, "protocol_sha256": protocol_sha256,
        "approved_protocol": protocol, "model_sources": identities, "code_commit": entry["metadata"]["code_commit"],
        "preprocessor_source_sha256": entry["metadata"]["preprocessor_source_sha256"],
        "contract_id": contract_id, "test_input_sha256": hashes,
        "training_state": "existing_outer_train_fit", "team_common_coverage_verified": False,
        "project_success": {
            "status": "pending",
            "reason": "linear_regression_reference_and_team_common_coverage_unverified",
        },
    }
    save_evaluation_outputs(
        run_id=run_id, scenario=scenario, split="test", metadata=keys, y_true=y,
        y_pred=predictions, raw_predictions=raw, prediction_seconds=prediction_seconds,
        prediction_policy=prediction_policy, class_policy=class_policy, rolling=rolling,
        regression_metrics=regression, air_quality_metrics=quality, data_version=DATA_VERSION,
        feature_names=metadata["feature_names"], model_parameters=metadata["model_parameters"],
        dependency_versions=_dependency_versions(), experiment_metadata=experiment, output_dir=output,
    )
    return paths


def main(argv=None) -> None:
    """Nihai test için ayrı CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=tuple(_FEATURES), required=True)
    parser.add_argument("--protocol", type=Path, required=True, help="Ekipçe onaylanmış final protokolü JSON'u")
    parser.add_argument("--protocol-sha256", required=True, help="Bağımsız olarak sabitlenmiş protokol SHA256 değeri")
    parser.add_argument("--approve-final-test", action="store_true", help="Bu çağrıda test okumasını açıkça onayla")
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    try:
        paths = run_final_test(
            args.scenario, protocol_path=args.protocol, protocol_sha256=args.protocol_sha256,
            approve_final_test=args.approve_final_test, selection_path=args.selection,
            data_dir=args.data_dir, output_dir=args.output_dir,
        )
    except (ImportError, OSError, ValueError, TypeError, KeyError, SyntaxError) as error:
        parser.error(str(error))
    print(*(str(path) for path in paths), sep="\n")


if __name__ == "__main__":
    main()
