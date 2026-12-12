"""XGBoost değerlendirme sonuçlarını ve eğitilmiş modelleri kaydeder."""

import json
import os
import re
from collections.abc import Mapping, Set
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor

from .evaluation import DEFAULT_CLASS_POLICY, ClassPolicy, _paired_values, _station_hours, pm25_to_levels
from .model import save_model
from .prediction_policy import PredictionPolicy, apply_prediction_policy
from .rolling_evaluation import RollingEvaluation, _coverage_policy, _validate_min_periods


_RUN_ID = re.compile(r"xgboost_(S1|S2)_[A-Za-z0-9][A-Za-z0-9_-]*")


def _run_scenario(run_id: str) -> str:
    match = _RUN_ID.fullmatch(run_id) if isinstance(run_id, str) else None
    if match is None:
        raise ValueError("run_id xgboost_S1_v1 veya xgboost_S2_v1 biçiminde olmalı.")
    return match[1]


def _validate_run(run_id: str, scenario: str) -> None:
    if _run_scenario(run_id) != scenario:
        raise ValueError("scenario S1 veya S2 olmalı ve run_id ile eşleşmeli.")


def _json_value(value):
    if isinstance(value, Mapping):
        return {
            key.item() if isinstance(key, np.integer) else key: _json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, np.ndarray) and value.ndim > 0:
        return [_json_value(item) for item in value]
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (np.generic, np.ndarray)):
        return _json_value(value.item())
    return value


def _json_text(payload: dict) -> str:
    return json.dumps(_json_value(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _number(value, name: str, *, minimum: float | None = None) -> None:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(float(value))
        or (minimum is not None and value < minimum)
    ):
        raise ValueError(f"{name} geçerli, sonlu sayısal bir değer olmalı.")


def _regression_payload(metrics: Mapping | None) -> Mapping | None:
    if metrics is None:
        return None
    if not isinstance(metrics, Mapping):
        raise ValueError("Regresyon metrikleri bir sözlük olmalı.")
    for key, value in metrics.items():
        if key not in {"rmse", "mae", "mse", "r2"}:
            raise ValueError(f"Geçersiz regresyon metriği: {key}")
        if key == "r2" and value is None:
            continue
        _number(value, key, minimum=None if key == "r2" else 0)
    return metrics


def _quality_payload(metrics: Mapping | None) -> Mapping | None:
    if metrics is None:
        return None
    if not isinstance(metrics, Mapping):
        raise ValueError("Hava kalitesi metrikleri bir sözlük olmalı.")
    for key in ("accuracy", "macro_f1", "weighted_f1", "within_one_level_accuracy"):
        _number(metrics.get(key), key, minimum=0)
        if metrics[key] > 1:
            raise ValueError(f"{key} 0 ile 1 arasında olmalı.")
    matrix = np.asarray(metrics.get("confusion_matrix"))
    if matrix.shape != (6, 6) or matrix.dtype.kind not in "iu" or (matrix < 0).any():
        raise ValueError("confusion_matrix 6×6 boyutlu, negatif olmayan tamsayılar içermeli.")
    classes = metrics.get("per_class")
    if not isinstance(classes, Mapping) or set(classes) != set(range(6)):
        raise ValueError("per_class, 0–5 arasındaki altı sınıfı içermeli.")
    for level, scores in classes.items():
        if not isinstance(scores, Mapping):
            raise ValueError(f"{level}. sınıfın metrikleri bir sözlük olmalı.")
        for key in ("precision", "recall", "f1"):
            _number(scores.get(key), key, minimum=0)
            if scores[key] > 1:
                raise ValueError(f"{key} 0 ile 1 arasında olmalı.")
        support = scores.get("support")
        _number(support, "support", minimum=0)
        if not isinstance(support, (int, np.integer)):
            raise ValueError("support tamsayı olmalı.")
    return metrics


def _provenance(data_version, feature_names, model_parameters, dependency_versions) -> dict:
    if data_version is not None and (not isinstance(data_version, str) or not data_version.strip()):
        raise ValueError("data_version boş olmayan bir metin olmalı.")
    if feature_names is not None:
        if isinstance(feature_names, (str, bytes, Mapping, Set)):
            raise ValueError("feature_names sıralı bir özellik adı dizisi olmalı.")
        feature_names = list(feature_names)
        if not all(isinstance(name, str) and name.strip() for name in feature_names):
            raise ValueError("Özellik adları boş olmayan metinlerden oluşmalı.")
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("Özellik adları benzersiz olmalı.")
    for name, value in (
        ("model_parameters", model_parameters), ("dependency_versions", dependency_versions),
    ):
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(f"{name} bir sözlük olmalı.")
    return {
        "data_version": data_version,
        "feature_names": feature_names,
        "model_parameters": model_parameters,
        "dependency_versions": dependency_versions,
    }


def _rolling_payload(
    rolling: RollingEvaluation | None, split: str, frame: pd.DataFrame
) -> dict | None:
    if rolling is None:
        return None
    _validate_min_periods(rolling.min_periods)
    if (
        rolling.total_observations != len(frame)
        or len(rolling.windows) != len(frame)
        or not rolling.windows["split"].eq(split).all()
        or rolling.valid_windows != int(rolling.windows["is_valid"].sum())
        or not rolling.windows["is_valid"].eq(
            rolling.windows["n_paired_hours"].ge(rolling.min_periods)
        ).all()
    ):
        raise ValueError("24 saatlik sonuçlar dışa aktarılan bölüm ve gözlem sayısıyla eşleşmeli.")
    hourly_keys = pd.MultiIndex.from_frame(frame[["station", "timestamp"]])
    rolling_keys = pd.MultiIndex.from_frame(rolling.windows[["station", "datetime"]])
    if not rolling_keys.is_unique or not hourly_keys.isin(rolling_keys).all():
        raise ValueError("24 saatlik sonuçların istasyon-saat anahtarları eşleşmeli.")
    return {
        "total_observations": rolling.total_observations,
        "valid_windows": rolling.valid_windows,
        "coverage_ratio": rolling.coverage_ratio,
        "min_periods": rolling.min_periods,
        "regression_metrics": _regression_payload(rolling.regression_metrics),
        "air_quality_metrics": _quality_payload(rolling.air_quality_metrics),
        "air_quality_error": rolling.air_quality_error,
    }


def _ensure_new(root: Path, *paths: Path) -> None:
    resolved_root = root.resolve()
    for path in paths:
        if not path.parent.resolve().is_relative_to(resolved_root):
            raise ValueError(f"Çıktı yolu seçilen dizinin dışında: {path}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Çıktı zaten mevcut: {path}")


def _publish(files: tuple[tuple[Path, Path], ...]) -> None:
    """Hazır dosyaları var olan hedeflerin üzerine yazmadan yayımlar."""
    published = []
    try:
        for staged, target in files:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(staged, target)
            published.append(target)
    except BaseException:
        for target in reversed(published):
            target.unlink(missing_ok=True)
        raise


def _evaluation_paths(root: Path, run_id: str, split: str) -> tuple[Path, Path, Path]:
    stem = f"{run_id}_{split}"
    return (
        root / "metrics" / f"{stem}.json",
        root / "predictions" / f"{stem}.csv",
        root / "predictions" / f"{stem}_raw.csv",
    )


def save_evaluation_outputs(
    *,
    run_id: str,
    scenario: str,
    split: str,
    metadata: pd.DataFrame,
    y_true,
    y_pred,
    regression_metrics: Mapping | None = None,
    air_quality_metrics: Mapping | None = None,
    rolling: RollingEvaluation | None = None,
    data_version: str | None = None,
    feature_names=None,
    model_parameters: Mapping | None = None,
    dependency_versions: Mapping | None = None,
    training_seconds: float | None = None,
    prediction_seconds: float | None = None,
    optimization_seconds: float | None = None,
    best_cv_rmse: float | None = None,
    prediction_policy: PredictionPolicy = "raw",
    class_policy: ClassPolicy = DEFAULT_CLASS_POLICY,
    raw_predictions=None,
    experiment_metadata: Mapping | None = None,
    time_column: str | None = None,
    output_dir: str | Path = "results",
) -> tuple[Path, Path]:
    """Önceden hesaplanmış metrikleri ve saatlik tahminleri JSON ve CSV olarak yazar.

    Dönüş sırası metrik ve tahmin dosyasıdır. Metadata ile değer dizileri
    konumsal eşleşmelidir. Varsayılan zaman sütunu `timestamp`, yoksa
    `datetime` kullanılır. Metrikler yeniden hesaplanmaz ve sağlanmayan
    opsiyonel alanlar null yazılır. Tanımsız R² için `None` verilmelidir.
    Sınıf metriklerinin karışıklık matrisi seçilen politika ve CSV seviyeleriyle
    eşleşmelidir. Rolling sonucu aynı sınıf ve tahmin politikasını kullanmalıdır.
    Çıktı dizini sabit bağlantıları destekleyen bir dosya
    sisteminde olmalıdır.

    y_pred değerlendirme serisidir. raw_predictions verilirse politika ile
    eşleşme denetlenir ve <run_id>_<split>_raw.csv dosyasına station,
    timestamp, y_pred_raw sütunlarıyla yazılır. Dönüşteki iki yol değişmez.
    """
    _validate_run(run_id, scenario)
    if split not in ("validation", "test"):
        raise ValueError("split 'validation' veya 'test' olmalı.")
    column = time_column if time_column is not None else (
        "timestamp" if "timestamp" in metadata else "datetime"
    )
    stations, hours = _station_hours(metadata, column)
    actual, predicted = _paired_values(y_true, y_pred)
    if prediction_policy == "clip_zero" and (predicted < 0).any():
        raise ValueError("clip_zero değerlendirme tahminleri negatif olamaz.")
    comparison = predicted if raw_predictions is None else raw_predictions
    if not np.array_equal(apply_prediction_policy(comparison, policy=prediction_policy), predicted):
        raise ValueError("Değerlendirme tahminleri belirtilen tahmin politikasıyla eşleşmiyor.")
    if len(metadata) != len(actual):
        raise ValueError("Metadata, y_true ve y_pred aynı sayıda satır içermeli.")
    if "split" in metadata and not metadata["split"].isin([split]).all():
        raise ValueError("Metadata split değerleri dışa aktarılan bölümle eşleşmeli.")
    if (actual < 0).any():
        raise ValueError("Negatif gerçek PM2.5 geçersiz bir ölçümdür.")
    if (predicted < 0).any():
        raise ValueError("Negatif tahmin için seviye üretilemez. Ekip politikası kesinleşmedi.")
    true_levels = pm25_to_levels(actual, class_policy=class_policy)
    predicted_levels = pm25_to_levels(predicted, class_policy=class_policy)
    quality = _quality_payload(air_quality_metrics)
    if quality is not None:
        counts = np.bincount(6 * true_levels + predicted_levels, minlength=36).reshape(6, 6)
        if not np.array_equal(counts, quality["confusion_matrix"]):
            raise ValueError("Sınıf metrikleri belirtilen sınıf politikasıyla eşleşmiyor.")
    if rolling is not None and (
        rolling.class_policy != class_policy or rolling.prediction_policy != prediction_policy
    ):
        raise ValueError("24 saatlik sonuçların sınıf ve tahmin politikaları saatlik sonuçlarla eşleşmeli.")
    frame = pd.DataFrame({
        "station": stations,
        "timestamp": hours,
        "y_true": actual,
        "y_pred": predicted,
        "level_true": true_levels,
        "level_pred": predicted_levels,
    })
    min_periods = rolling.min_periods if rolling is not None else None
    coverage = _coverage_policy(min_periods) if min_periods is not None else None
    policies = {
        "class_conversion": class_policy,
        "negative_predictions": (
            "clip_zero_before_evaluation" if prediction_policy == "clip_zero"
            else "preserve_for_regression_reject_for_levels"
        ),
        "rolling_24h_coverage": coverage,
        "rolling_min_periods": min_periods,
    }
    for name, expected in (
        ("class_conversion_policy", class_policy), ("rolling_24h_policy", coverage),
        ("rolling_min_periods", min_periods), ("prediction_policy", prediction_policy),
    ):
        if experiment_metadata is not None and name in experiment_metadata and experiment_metadata[name] != expected:
            raise ValueError(f"Deney metadata alanı seçilen değerlendirme politikasıyla eşleşmiyor: {name}")
    timings = {
        "training_seconds": training_seconds,
        "prediction_seconds": prediction_seconds,
        "optimization_seconds": optimization_seconds,
        "best_cv_rmse": best_cv_rmse,
    }
    for key, value in timings.items():
        if value is not None:
            _number(value, key, minimum=0)
    metrics_text = _json_text({
        "run_id": run_id,
        "model": "XGBoost",
        "scenario": scenario,
        "split": split,
        "n_samples": len(frame),
        **_provenance(data_version, feature_names, model_parameters, dependency_versions),
        "regression_metrics": _regression_payload(regression_metrics),
        "air_quality_metrics": quality,
        **timings,
        "rolling_24h": _rolling_payload(rolling, split, frame),
        "prediction_policy": prediction_policy,
        "policies": policies,
        **({"experiment": experiment_metadata} if experiment_metadata is not None else {}),
    })

    root = Path(output_dir)
    metrics_path, predictions_path, raw_path = _evaluation_paths(root, run_id, split)
    targets = (metrics_path, predictions_path)
    if raw_predictions is not None:
        targets += (raw_path,)
    _ensure_new(root, *targets)
    root.mkdir(parents=True, exist_ok=True)
    # Ortak eşikler için float32'nin temsil ettiği sayıyı CSV'de koru.
    csv_precision = {"float_format": "%.17g"} if class_policy == "shared_upper_inclusive" else {}
    with TemporaryDirectory(dir=root) as staging:
        metrics_stage = Path(staging) / "metrics.json"
        predictions_stage = Path(staging) / "predictions.csv"
        metrics_stage.write_text(metrics_text, encoding="utf-8")
        frame.to_csv(
            predictions_stage, index=False, encoding="utf-8", date_format="%Y-%m-%d %H:%M:%S",
            **csv_precision,
        )
        files = ((metrics_stage, metrics_path), (predictions_stage, predictions_path))
        if raw_predictions is not None:
            raw_stage = Path(staging) / "raw.csv"
            frame[["station", "timestamp"]].assign(y_pred_raw=np.asarray(raw_predictions)).to_csv(
                raw_stage, index=False, encoding="utf-8", date_format="%Y-%m-%d %H:%M:%S",
                **csv_precision,
            )
            files += ((raw_stage, raw_path),)
        _publish(files)
    return metrics_path, predictions_path


def _check_estimator(estimator) -> None:
    if isinstance(estimator, XGBRegressor):
        check_is_fitted(estimator)
        return
    if not (
        isinstance(estimator, Pipeline) and estimator.steps
        and isinstance(estimator.steps[-1][1], XGBRegressor)
    ):
        raise TypeError("XGBRegressor veya XGBRegressor ile biten Pipeline gerekli.")
    for _, step in estimator.steps:
        if step is not None and not (isinstance(step, str) and step == "passthrough"):
            check_is_fitted(step)


def save_model_artifact(
    estimator,
    *,
    run_id: str,
    scenario: str,
    data_version: str | None = None,
    feature_names=None,
    model_parameters: Mapping | None = None,
    dependency_versions: Mapping | None = None,
    experiment_metadata: Mapping | None = None,
    artifacts_dir: str | Path = "artifacts",
) -> tuple[Path, Path]:
    """Eğitilmiş XGBoost modelini veya tüm Pipeline'ı metadata ile kaydeder.

    Dönüş sırası model ve metadata dosyasıdır. Özellikler Pipeline girdisinin
    sırasını, parametreler ise çağıranın kaydetmek istediği deney ayarlarını
    yansıtmalıdır. Sağlanmayan metadata alanları null olarak yazılır.
    """
    _validate_run(run_id, scenario)
    _check_estimator(estimator)
    metadata_text = _json_text({
        "run_id": run_id,
        "model": "XGBoost",
        "scenario": scenario,
        **_provenance(data_version, feature_names, model_parameters, dependency_versions),
        **({"experiment": experiment_metadata} if experiment_metadata is not None else {}),
    })
    root = Path(artifacts_dir)
    model_path = root / run_id / "model.joblib"
    metadata_path = root / run_id / "metadata.json"
    _ensure_new(root, model_path, metadata_path)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as staging:
        model_stage = Path(staging) / "model.joblib"
        metadata_stage = Path(staging) / "metadata.json"
        if isinstance(estimator, XGBRegressor):
            save_model(estimator, model_stage)
        else:
            joblib.dump(estimator, model_stage)
        metadata_stage.write_text(metadata_text, encoding="utf-8")
        _publish(((model_stage, model_path), (metadata_stage, metadata_path)))
    return model_path, metadata_path


def load_model_artifact(
    run_id: str, *, artifacts_dir: str | Path = "artifacts"
) -> XGBRegressor | Pipeline:
    """Yalnızca güvenilen yerel joblib artifact dizininden eğitilmiş nesne yükler.

    Kaynağın güvenilirliğini çağıran doğrulamalıdır. joblib dosyaları
    yükleme sırasında çalıştırılabilir Python nesneleri içerebilir.
    """
    _run_scenario(run_id)
    root = Path(artifacts_dir).resolve()
    path = (root / run_id / "model.joblib").resolve()
    if not path.is_relative_to(root):
        raise ValueError("Model artifact dizininin dışında bulunuyor.")
    estimator = joblib.load(path)
    _check_estimator(estimator)
    return estimator
