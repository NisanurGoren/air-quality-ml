"""Trusted Random Forest inference for the selected S1 and S2 pipelines."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import platform
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import TypedDict, cast

import joblib
import numpy as np
import pandas as pd
import pyarrow
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from air_quality.data.audit_data import STATIONS
from air_quality.features.fold_preprocessor import FoldPreprocessor, WIND_DIR_MAP
from air_quality.features.impute_predictors import WIND_MISSING
from air_quality.models.random_forest.data_integration import (
    DATA_VERSION,
    feature_order_hash,
    load_random_forest_data,
)
from air_quality.models.random_forest.exports import load_pipeline


_SELECTION_PATH = "results/figures/random_forest_common_validation_v1/model_selection.json"
_PROVENANCE_PATH = "results/figures/random_forest_common_validation_v1/report_sources.json"
_DATA_PATH = "artifacts/s1_s2_modeling/02_preprocessed_data"
_PREDICTIONS_PATH = "results/predictions"
_VALIDATION_ROWS = 61823
_FORBIDDEN = {"PM2.5", "target_observed", "quality_flags"}
_CALENDAR = ("month", "hour", "dayofweek", "is_weekend", "hour_sin", "hour_cos", "month_sin", "month_cos")
_WIND_MISSING_TOKENS = ("", "NA", WIND_MISSING)
_TRUSTED_MODELS = {
    "S1": {
        "run_id": "random_forest_S1_common_baseline_v1",
        "pipeline_sha256": "9f73ff1d8f42976e9d4a69bbcbb5dce08f42d0731ba47bf7441b6f4a21f04b54",
        "metadata_sha256": "1232c9f74b876ec39eb6c7ae11f23191147245c15862a0d0d23182b558686d9c",
        "feature_sha256": "4603b48728a6d9db105885e77d3fd1da4a358ecf14745563c3961db3294ac180",
        "validation_csv_sha256": "7511a84357d918013c8292090f086e145ac8fa0e685b6f3641b2d8f0f886a9ee",
    },
    "S2": {
        "run_id": "random_forest_S2_common_tuned_v1",
        "pipeline_sha256": "53825bebcf7eaad7d06745fb8acc4cc85c9bb9dd378e917695e96d7f67454058",
        "metadata_sha256": "a6e64461aca732f8ef07f695c794e89665bd471dd9399eb8ad0ab132c91b5565",
        "feature_sha256": "78933b50d2991120c36f33066d383f48e6ff28453f99ab2cdb9089fb85fe60fa",
        "validation_csv_sha256": "cd0d921d1c69f3bfe2f1168f28f283068b4a4bd83f38d9a3e18aecf352514388",
    },
}
_FOLD_PREPROCESSOR_SHA256 = "f6601f93808038afa6844b952aef13db4c8679119c27387f042385e585afa975"


class HourlyPrediction(TypedDict):
    scenario: str
    run_id: str
    pm25_raw: float
    pm25_clip_zero: float
    unit: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{label} bulunamadı: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} geçerli JSON değil: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} JSON nesnesi beklemelidir.")
    return payload


def required_features(
    scenario: str,
    *,
    repository_root: str | Path = ".",
) -> tuple[str, ...]:
    """Return authenticated raw features without deserializing the pipeline."""
    metadata, _, _ = _verified_metadata(Path(repository_root).resolve(), scenario)
    return tuple(metadata["feature_order"])


def _read_selection(root: Path) -> dict:
    selection_path = (root / _SELECTION_PATH).resolve()
    if not selection_path.is_relative_to(root):
        raise ValueError("Model seçim kaydı güvenilir proje kökü içinde olmalı.")
    selection = _read_json(selection_path, "Model seçim kaydı")
    if selection.get("selection_metric") != "rmse":
        raise ValueError("Beklenmeyen model seçim metriği.")
    if selection.get("selection_split") != "validation":
        raise ValueError("Model seçim kaydı validation dışı seçim içeremez.")
    if selection.get("test_data_used") is not False:
        raise ValueError("Model seçim kaydı test verisinin kullanıldığını bildiriyor.")
    if not isinstance(selection.get("scenarios"), dict):
        raise ValueError("Model seçim kaydı senaryo kayıtları içermeli.")
    return selection


def _safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Güvenilir repository_root dışına çözümlenen yol: {relative}")
    return path


def _verified_metadata(
    root: Path,
    scenario: str,
    *,
    verify_pipeline: bool = False,
) -> tuple[dict, dict, Path]:
    if scenario not in _TRUSTED_MODELS:
        raise ValueError("Geçersiz senaryo. Yalnızca S1 veya S2 kabul edilir.")
    trusted = _TRUSTED_MODELS[scenario]
    run_id = trusted["run_id"]
    selection = _read_selection(root)
    entry = selection["scenarios"].get(scenario)
    if not isinstance(entry, dict):
        raise ValueError(f"Model seçim kaydı {scenario} senaryosunu içermiyor.")
    if entry.get("selected_run_id") != run_id:
        raise ValueError("Seçim kaydındaki run_id güvenilir senaryo kimliğiyle uyuşmuyor.")
    if entry.get("selected_pipeline") != f"artifacts/{run_id}/pipeline.joblib":
        raise ValueError("Seçili pipeline yolu beklenen model kimliğiyle uyuşmuyor.")

    artifact_dir = _safe_path(root, f"artifacts/{run_id}")
    metadata_path = _safe_path(root, f"artifacts/{run_id}/metadata.json")
    pipeline_path = _safe_path(root, f"artifacts/{run_id}/pipeline.joblib")
    provenance = _read_json(_safe_path(root, _PROVENANCE_PATH), "Kaynak provenance kaydı")
    source_files = provenance.get("source_files")
    if not isinstance(source_files, dict):
        raise ValueError("report_sources.json source_files içermeli.")
    relative_dir = artifact_dir.relative_to(root).as_posix()
    expected_artifacts = {
        "metadata": (metadata_path, trusted["metadata_sha256"]),
        "pipeline": (pipeline_path, trusted["pipeline_sha256"]),
    }
    for kind, (path, expected_digest) in expected_artifacts.items():
        if not path.is_file():
            raise FileNotFoundError(f"{kind} dosyası bulunamadı: {path}")
        filename = "metadata.json" if kind == "metadata" else "pipeline.joblib"
        provenance_entry = source_files.get(f"{relative_dir}/{filename}")
        if not isinstance(provenance_entry, dict) or provenance_entry.get("sha256") != expected_digest:
            raise ValueError(f"report_sources.json {kind} SHA-256 sabit güvenilir değerle uyuşmuyor.")
        if kind == "metadata" or verify_pipeline:
            if _sha256(path) != expected_digest:
                raise ValueError(f"{kind} SHA-256 güvenilir değerle uyuşmuyor.")
        if path.stat().st_size != provenance_entry.get("size_bytes"):
            raise ValueError(f"report_sources.json {kind} byte boyutu dosyayla uyuşmuyor.")

    metadata = _read_json(metadata_path, "Seçili model metadata")
    if metadata.get("scenario") != scenario or metadata.get("run_id") != run_id:
        raise ValueError("Metadata senaryo veya run_id kayıtla uyuşmuyor.")
    validation_metrics = metadata.get("validation_metrics")
    if (
        not isinstance(validation_metrics, dict)
        or not np.isclose(
            float(validation_metrics.get("rmse", np.nan)),
            float(entry.get("selected_rmse", np.nan)),
            atol=1e-12,
            rtol=1e-12,
            equal_nan=False,
        )
    ):
        raise ValueError("Seçim kaydı selected_rmse metadata ile uyuşmuyor.")
    expected_selection_metadata = {
        "source_commit": metadata.get("git_commit"),
        "selected_pipeline": f"artifacts/{run_id}/pipeline.joblib",
        "selected_rmse": validation_metrics.get("rmse") if isinstance(validation_metrics, dict) else None,
        "data_version": metadata.get("data_version"),
        "model_params": metadata.get("model_params"),
        "feature_order_sha256": metadata.get("feature_order_sha256"),
        "fold_preprocessor_sha256": metadata.get("fold_preprocessor_sha256"),
        "input_sha256": metadata.get("input_sha256"),
    }
    for field_name, expected_value in expected_selection_metadata.items():
        selection_field = "selected_model_params" if field_name == "model_params" else field_name
        if entry.get(selection_field) != expected_value:
            raise ValueError(f"Seçim kaydı {selection_field} metadata ile uyuşmuyor.")

    features = metadata.get("feature_order")
    if (
        not isinstance(features, list)
        or not features
        or len(set(features)) != len(features)
        or any(not isinstance(name, str) or not name for name in features)
    ):
        raise ValueError("Metadata geçerli ve benzersiz feature_order içermeli.")
    if feature_order_hash(features) != trusted["feature_sha256"]:
        raise ValueError("Metadata feature_order SHA-256 güvenilir değerle uyuşmuyor.")
    if metadata.get("feature_order_sha256") != trusted["feature_sha256"]:
        raise ValueError("Metadata feature_order SHA-256 beklenen değerle uyuşmuyor.")
    if metadata.get("preprocessing_feature_count") != len(features):
        raise ValueError("Metadata ham özellik sayısı feature_order ile uyuşmuyor.")

    if metadata.get("data_version") != DATA_VERSION:
        raise ValueError("Model seçim kaydı veri sürümü beklenen v5 sözleşmesiyle uyuşmuyor.")
    if metadata.get("fold_preprocessor_sha256") != _FOLD_PREPROCESSOR_SHA256:
        raise ValueError("Metadata FoldPreprocessor SHA-256 beklenen değerle uyuşmuyor.")
    preprocessor_relative = "src/air_quality/features/fold_preprocessor.py"
    provenance_preprocessor = source_files.get(preprocessor_relative)
    if (
        not isinstance(provenance_preprocessor, dict)
        or provenance_preprocessor.get("sha256") != _FOLD_PREPROCESSOR_SHA256
    ):
        raise ValueError("report_sources.json FoldPreprocessor hash sabit değerle uyuşmuyor.")
    repository_preprocessor = _safe_path(root, preprocessor_relative)
    imported_preprocessor = Path(inspect.getsourcefile(FoldPreprocessor)).resolve()
    if not imported_preprocessor.is_relative_to(root):
        raise ValueError("Import edilen FoldPreprocessor repository_root dışında.")
    for source_path in (repository_preprocessor, imported_preprocessor):
        if _sha256(source_path) != _FOLD_PREPROCESSOR_SHA256:
            raise ValueError("FoldPreprocessor çalışan kaynak SHA-256 uyuşmuyor.")
    if metadata.get("model_name") != "RandomForestRegressor" or metadata.get("scale") is not False:
        raise ValueError("Metadata beklenen Random Forest/scale=False sözleşmesini bozmuyor.")
    if not isinstance(metadata.get("model_params"), dict):
        raise ValueError("Metadata model_params içermeli.")
    _validate_versions(metadata)
    return metadata, entry, pipeline_path


def _validate_versions(metadata: Mapping) -> None:
    versions = metadata.get("versions")
    if not isinstance(versions, Mapping):
        raise ValueError("Metadata bağımlılık sürümlerini içermeli.")
    current = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "pyarrow": pyarrow.__version__,
    }
    recorded_python = versions.get("python")
    if not isinstance(recorded_python, str):
        raise ValueError("Metadata Python sürümünü içermeli.")
    if ".".join(current["python"].split(".")[:2]) != ".".join(recorded_python.split(".")[:2]):
        raise ValueError("Python major/minor sürümü metadata ile uyuşmuyor.")
    for name in ("numpy", "pandas", "scikit_learn", "joblib", "pyarrow"):
        if str(versions.get(name)) != current[name]:
            raise ValueError(f"{name} sürümü metadata ile uyuşmuyor: beklenen {versions.get(name)}, çalışan {current[name]}.")


def _numeric_values(series: pd.Series, name: str) -> pd.Series:
    values = []
    for value in series.to_numpy(dtype=object):
        if pd.isna(value):
            values.append(np.nan)
            continue
        if isinstance(value, (bool, np.bool_)) or isinstance(value, (complex, np.complexfloating)):
            raise ValueError(f"{name}: boolean veya karmaşık değer kullanılamaz.")
        if not isinstance(value, Real):
            raise ValueError(f"{name}: sayısal metin veya sayısal olmayan değer kullanılamaz.")
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(f"{name}: değer kayan nokta aralığının dışında.") from error
        if not math.isfinite(number):
            raise ValueError(f"{name}: sonsuz değer kullanılamaz.")
        values.append(number)
    return pd.Series(values, index=series.index, dtype=np.float64, name=series.name)


def _validate_frame(frame: pd.DataFrame, names: tuple[str, ...], scenario: str) -> pd.DataFrame:
    if scenario not in ("S1", "S2"):
        raise ValueError("Geçersiz senaryo. Yalnızca S1 veya S2 kabul edilir.")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Toplu tahmin girdisi pandas.DataFrame olmalı.")
    if frame.empty:
        raise ValueError("Tahmin girdisi boş DataFrame olamaz.")
    if not frame.columns.is_unique:
        raise ValueError("Tekrarlanan sütun isimleri kullanılamaz.")
    forbidden = _FORBIDDEN.intersection(frame.columns)
    if forbidden:
        raise ValueError("Yasaklı hedef veya kalite sütunları: " + ", ".join(sorted(forbidden)) + ".")
    missing = [name for name in names if name not in frame.columns]
    extra = [str(name) for name in frame.columns if name not in names]
    if missing:
        raise ValueError("Eksik özellik sütunları: " + ", ".join(missing) + ".")
    if extra:
        raise ValueError("Fazladan özellik sütunları: " + ", ".join(extra) + ".")
    raw = frame.loc[:, list(names)].copy(deep=True)

    for name in ("station", "wd"):
        if name not in raw.columns:
            continue
        observed = raw[name].dropna()
        if not observed.empty:
            kinds = pd.api.types.infer_dtype(observed.astype(object), skipna=True)
            if kinds not in ("string", "unicode"):
                raise ValueError(f"{name}: metin değeri bekleniyor.")

    if "station" in raw:
        if not raw["station"].isin(STATIONS).all():
            raise ValueError("station: geçerli bir v5 istasyon adı gerekli.")
    if "wd" in raw:
        wd_missing = raw["wd"].isna() | raw["wd"].astype("string").str.strip().isin(_WIND_MISSING_TOKENS)
        if not (wd_missing | raw["wd"].isin(WIND_DIR_MAP)).all():
            raise ValueError("wd: geçersiz rüzgâr yönü veya missing category.")

    for name in names:
        if name in ("station", "wd"):
            continue
        if name.endswith("_missing"):
            values = _numeric_values(raw[name], name)
            if values.isna().any() or not values.isin([0, 1]).all():
                raise ValueError(f"{name}: missing flag değeri 0 veya 1 olmalı.")
            raw[name] = values
            base = name.removesuffix("_missing")
            if base == "wd":
                missing_values = wd_missing
            elif base in raw.columns:
                missing_values = raw[base].isna()
            elif base.startswith("PM2.5_lag_"):
                missing_values = raw[base].isna() if base in raw.columns else pd.Series(False, index=raw.index)
            else:
                continue
            if not values.eq(missing_values.astype(np.int8)).all():
                raise ValueError(f"{name}: {base} sütununun eksiklik durumuyla uyuşmuyor.")
            continue
        if name in _CALENDAR:
            values = _numeric_values(raw[name], name)
            if values.isna().any():
                raise ValueError(f"{name}: geçerli sonlu takvim değeri gerekli.")
            if name in ("month", "hour", "dayofweek") and not np.equal(values, np.floor(values)).all():
                raise ValueError(f"{name}: tam sayı takvim değeri gerekli.")
            raw[name] = values
        else:
            raw[name] = _numeric_values(raw[name], name)

    if "month" in raw and not raw["month"].between(1, 12).all():
        raise ValueError("month: 1-12 aralığında olmalı.")
    if "hour" in raw and not raw["hour"].between(0, 23).all():
        raise ValueError("hour: 0-23 aralığında olmalı.")
    if "dayofweek" in raw and not raw["dayofweek"].between(0, 6).all():
        raise ValueError("dayofweek: 0-6 aralığında olmalı.")
    if "is_weekend" in raw and not raw["is_weekend"].isin([0, 1]).all():
        raise ValueError("is_weekend: 0 veya 1 olmalı.")
    for name in ("hour_sin", "hour_cos", "month_sin", "month_cos"):
        if name in raw and not raw[name].between(-1, 1).all():
            raise ValueError(f"{name}: -1 ile 1 aralığında olmalı.")
    return raw


@dataclass(frozen=True)
class RandomForestPredictor:
    scenario: str
    run_id: str
    feature_names: tuple[str, ...]
    unit: str
    _pipeline: Pipeline = field(repr=False, compare=False)
    required_features: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_features", self.feature_names)

    def predict_batch(self, frame: pd.DataFrame) -> pd.DataFrame:
        raw = _validate_frame(frame, self.feature_names, self.scenario)
        transformed = self._pipeline.named_steps["preprocessor"].transform(raw)
        if not np.isfinite(np.asarray(transformed, dtype=np.float64)).all():
            raise ValueError("Ön işleme sonucunda geçersiz sayısal değer oluştu.")
        raw_predictions = np.asarray(
            self._pipeline.named_steps["model"].predict(transformed),
            dtype=np.float64,
        )
        if raw_predictions.shape != (len(frame),) or not np.isfinite(raw_predictions).all():
            raise ValueError("Pipeline geçersiz tahmin üretti.")
        clipped = np.clip(raw_predictions, 0.0, None)
        return pd.DataFrame(
            {
                "scenario": self.scenario,
                "run_id": self.run_id,
                "pm25_raw": raw_predictions,
                "pm25_clip_zero": clipped,
                "unit": self.unit,
            },
            index=frame.index,
        )

    def predict_one(self, features: Mapping[str, object]) -> HourlyPrediction:
        if not isinstance(features, Mapping):
            raise TypeError("Tekil tahmin girdisi özellik adı/değer eşlemesi olmalı.")
        missing = [name for name in self.feature_names if name not in features]
        extra = [str(name) for name in features if name not in self.feature_names]
        if missing:
            raise ValueError("Eksik özellikler: " + ", ".join(missing) + ".")
        if extra:
            raise ValueError("Fazladan özellikler: " + ", ".join(extra) + ".")
        frame = pd.DataFrame([[features[name] for name in self.feature_names]], columns=list(self.feature_names))
        result = self.predict_batch(frame).iloc[0]
        return cast(HourlyPrediction, result.to_dict())


def load_predictor(scenario: str, *, repository_root: str | Path = ".") -> RandomForestPredictor:
    root = Path(repository_root).resolve()
    metadata, _, pipeline_path = _verified_metadata(root, scenario, verify_pipeline=True)
    if metadata.get("negative_prediction_policy") != "np.clip(y_pred, 0.0, None)":
        raise ValueError("Beklenmeyen negatif tahmin politikası.")
    run_id = _TRUSTED_MODELS[scenario]["run_id"]
    features = metadata["feature_order"]
    pipeline = load_pipeline(run_id, output_dir=root)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Kaydedilmiş nesne sklearn Pipeline olmalı.")
    if list(pipeline.named_steps) != ["preprocessor", "model"]:
        raise ValueError("Pipeline adımları preprocessor ve model olmalı.")
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    if not isinstance(preprocessor, FoldPreprocessor):
        raise TypeError("Pipeline ortak FoldPreprocessor içermeli.")
    if not isinstance(model, RandomForestRegressor):
        raise TypeError("Pipeline RandomForestRegressor içermeli.")
    check_is_fitted(preprocessor)
    check_is_fitted(model)
    if list(preprocessor.feature_list) != features:
        raise ValueError("Pipeline preprocessor özellik listesi metadata ile uyuşmuyor.")
    if preprocessor.scale is not False:
        raise ValueError("Pipeline scale=True olamaz.")
    transformed_names = list(preprocessor.get_feature_names_out())
    if len(transformed_names) != (62 if scenario == "S1" else 100):
        raise ValueError("Dönüştürülmüş özellik sayısı beklenen senaryo sayısıyla uyuşmuyor.")
    if metadata.get("transformed_feature_names") != transformed_names:
        raise ValueError("Dönüştürülmüş özellik isimleri metadata ile uyuşmuyor.")
    if metadata.get("transformed_feature_count") != len(transformed_names):
        raise ValueError("Dönüştürülmüş özellik sayısı metadata ile uyuşmuyor.")
    recorded_params = metadata["model_params"]
    if model.get_params() != recorded_params:
        raise ValueError("Fitted model parametreleri metadata ile uyuşmuyor.")

    return RandomForestPredictor(
        scenario=scenario,
        run_id=run_id,
        feature_names=tuple(features),
        unit="µg/m³",
        _pipeline=pipeline,
    )


def check_validation(
    predictor: RandomForestPredictor,
    *,
    repository_root: str | Path = ".",
    data_dir: str | Path | None = None,
    predictions_dir: str | Path | None = None,
) -> dict:
    root = Path(repository_root).resolve()
    data_path = Path(data_dir) if data_dir is not None else root / _DATA_PATH
    predictions_path = Path(predictions_dir) if predictions_dir is not None else root / _PREDICTIONS_PATH
    if not data_path.is_absolute():
        data_path = root / data_path
    if not predictions_path.is_absolute():
        predictions_path = root / predictions_path
    data_path = data_path.resolve()
    predictions_path = predictions_path.resolve()

    bundle = load_random_forest_data(data_path, predictor.scenario, "validation")
    metadata, _, _ = _verified_metadata(root, predictor.scenario)
    input_sha256 = metadata.get("input_sha256", {}).get("validation")
    if not isinstance(input_sha256, dict):
        raise ValueError("Metadata validation source_sha256 kayıtlarını içermeli.")
    if bundle.source_sha256 is None or set(bundle.source_sha256) != set(input_sha256):
        raise ValueError("Validation source hash kümesi metadata ile eksiksiz uyuşmuyor.")
    if bundle.source_sha256 != input_sha256:
        raise ValueError("Validation source SHA-256 değerleri metadata ile uyuşmuyor.")

    batch = predictor.predict_batch(bundle.X)
    prediction_csv = predictions_path / f"{predictor.run_id}_validation.csv"
    if not prediction_csv.is_file():
        raise FileNotFoundError(f"Kayıtlı validation tahminleri bulunamadı: {prediction_csv}")
    provenance = _read_json(_safe_path(root, _PROVENANCE_PATH), "Kaynak provenance kaydı")
    csv_relative = prediction_csv.resolve().relative_to(root).as_posix()
    expected_csv = provenance.get("source_files", {}).get(csv_relative)
    if not isinstance(expected_csv, dict):
        raise ValueError("report_sources.json validation CSV kaydı eksik.")
    if (
        expected_csv.get("sha256") != _TRUSTED_MODELS[predictor.scenario].get("validation_csv_sha256")
        or prediction_csv.stat().st_size != expected_csv.get("size_bytes")
        or _sha256(prediction_csv) != expected_csv.get("sha256")
    ):
        raise ValueError("Validation CSV provenance SHA-256 veya boyut kontrolü başarısız.")
    saved = pd.read_csv(prediction_csv, float_precision="round_trip")
    if len(saved) != len(bundle.X):
        raise ValueError("Kayıtlı validation tahmin satır sayısı uyuşmuyor.")
    if len(saved) != _VALIDATION_ROWS:
        raise ValueError(f"Validation satır sayısı beklenen {_VALIDATION_ROWS} değil.")

    required_csv_columns = {"station", "timestamp", "y_true", "y_pred"}
    if not required_csv_columns.issubset(saved.columns):
        raise ValueError("Kayıtlı validation CSV zorunlu sütunları içermiyor.")
    saved_keys = pd.to_datetime(saved["timestamp"], errors="raise")
    bundle_keys = pd.to_datetime(bundle.keys["datetime"], errors="raise")
    if (
        saved["station"].isna().any()
        or saved_keys.isna().any()
        or not saved["station"].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
    ):
        raise ValueError("Kayıtlı validation anahtarlarında eksik değer var.")
    if (
        bundle.keys["station"].isna().any()
        or bundle_keys.isna().any()
        or not bundle.keys["station"].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
    ):
        raise ValueError("Validation bundle anahtarlarında eksik değer var.")
    saved_key_frame = pd.DataFrame({"station": saved["station"], "timestamp": saved_keys})
    bundle_key_frame = pd.DataFrame({"station": bundle.keys["station"], "timestamp": bundle_keys})
    if saved_key_frame.duplicated(["station", "timestamp"]).any():
        raise ValueError("Kayıtlı validation station/timestamp anahtarları tekrarlı.")
    if bundle_key_frame.duplicated(["station", "timestamp"]).any():
        raise ValueError("Validation bundle station/timestamp anahtarları tekrarlı.")
    if saved["station"].tolist() != bundle.keys["station"].tolist():
        raise ValueError("Kayıtlı validation station anahtarları uyumsuz.")
    if not np.array_equal(saved_keys.to_numpy(), bundle_keys.to_numpy()):
        raise ValueError("Kayıtlı validation timestamp anahtarları uyumsuz.")

    y_true = np.asarray(saved["y_true"], dtype=np.float64)
    if y_true.shape != (len(bundle.X),) or not np.isfinite(y_true).all() or np.any(y_true < 0):
        raise ValueError("Kayıtlı validation hedefleri geçersiz.")
    bundle_y = np.asarray(bundle.y, dtype=np.float64)
    if bundle_y.shape != (len(bundle.X),) or not np.isfinite(bundle_y).all() or np.any(bundle_y < 0):
        raise ValueError("Validation bundle hedefleri geçersiz.")
    if not np.allclose(y_true, bundle_y, atol=1e-10, rtol=1e-12, equal_nan=False):
        raise ValueError("Kayıtlı validation y_true değerleri bundle hedefleriyle uyuşmuyor.")
    raw_predictions = batch["pm25_raw"].to_numpy(dtype=np.float64)
    clipped = batch["pm25_clip_zero"].to_numpy(dtype=np.float64)
    saved_pred = np.asarray(saved["y_pred"], dtype=np.float64)
    if (
        raw_predictions.shape != (len(bundle.X),)
        or clipped.shape != (len(bundle.X),)
        or not np.isfinite(raw_predictions).all()
        or not np.isfinite(clipped).all()
        or np.any(clipped < 0)
    ):
        raise ValueError("Pipeline validation tahmin dizileri geçersiz.")
    if saved_pred.shape != (len(bundle.X),) or not np.isfinite(saved_pred).all() or np.any(saved_pred < 0):
        raise ValueError("Kayıtlı validation tahminleri geçersiz.")
    if not np.allclose(clipped, saved_pred, atol=1e-10, rtol=1e-12, equal_nan=False):
        raise ValueError("Pipeline kırpılmış tahminleri kayıtlı CSV ile uyuşmuyor.")

    mse = float(np.mean((bundle_y - clipped) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(bundle_y - clipped)))
    ss_res = float(np.sum((bundle_y - clipped) ** 2))
    ss_tot = float(np.sum((bundle_y - float(np.mean(bundle_y))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot)
    recorded_metrics = metadata.get("validation_metrics")
    if not isinstance(recorded_metrics, dict):
        raise ValueError("Metadata validation_metrics içermeli.")
    recomputed = {"rmse": rmse, "mae": mae, "mse": mse, "r2": r2}
    for name, value in recomputed.items():
        if not np.allclose(value, recorded_metrics[name], atol=1e-10, rtol=1e-12, equal_nan=False):
            raise ValueError(f"Kayıtlı {name} metriği yeniden hesaplanan değerle uyuşmuyor.")

    single_raw_diffs = []
    single_clipped_diffs = []
    indices = {0, len(batch) // 2, len(batch) - 1}
    measured_columns = [
        name for name in predictor.required_features
        if not name.endswith("_missing") and name not in ("station", "wd")
    ]
    measured_missing = bundle.X.loc[:, measured_columns].isna().any(axis=1)
    for column in predictor.required_features:
        if column.endswith("_missing"):
            measured_missing |= bundle.X[column].eq(1)
    missing_positions = np.flatnonzero(measured_missing.to_numpy())
    if missing_positions.size:
        indices.add(int(missing_positions[0]))
    if predictor.scenario == "S2":
        lag_columns = [
            name for name in predictor.required_features
            if name.startswith("PM2.5_lag_") or name.startswith("PM2.5_roll_")
        ]
        lag_missing = bundle.X.loc[:, lag_columns].isna().any(axis=1)
        for column in predictor.required_features:
            if column.startswith("PM2.5_lag_") and column.endswith("_missing"):
                lag_missing |= bundle.X[column].eq(1)
        lag_positions = np.flatnonzero(lag_missing.to_numpy())
        if lag_positions.size == 0:
            raise ValueError("S2 validation içinde eksik geçmiş ölçüm örneği bulunamadı.")
        indices.add(int(lag_positions[0]))

    for index in sorted(indices):
        one = predictor.predict_one(bundle.X.iloc[index].to_dict())
        raw_diff = abs(float(one["pm25_raw"]) - float(batch.iloc[index]["pm25_raw"]))
        clipped_diff = abs(float(one["pm25_clip_zero"]) - float(batch.iloc[index]["pm25_clip_zero"]))
        single_raw_diffs.append(raw_diff)
        single_clipped_diffs.append(clipped_diff)
        if not np.isclose(one["pm25_raw"], batch.iloc[index]["pm25_raw"], atol=1e-10, rtol=1e-12):
            raise ValueError("Tekil ve toplu ham tahminler uyuşmuyor.")
        if not np.isclose(one["pm25_clip_zero"], batch.iloc[index]["pm25_clip_zero"], atol=1e-10, rtol=1e-12):
            raise ValueError("Tekil ve toplu kırpılmış tahminler uyuşmuyor.")

    max_csv_diff = float(np.max(np.abs(clipped - saved_pred)))
    return {
        "run_id": predictor.run_id,
        "matched_validation_rows": len(saved),
        "metrics": recomputed,
        "max_prediction_difference": max_csv_diff,
        "single_batch_max_raw_difference": max(single_raw_diffs),
        "single_batch_max_clipped_difference": max(single_clipped_diffs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("S1", "S2"), required=True)
    parser.add_argument("--check-validation", action="store_true")
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--data-dir")
    parser.add_argument("--predictions-dir")
    args = parser.parse_args()
    predictor = load_predictor(args.scenario, repository_root=args.repository_root)
    result = {
        "scenario": predictor.scenario,
        "run_id": predictor.run_id,
        "required_features": len(predictor.required_features),
        "unit": predictor.unit,
    }
    if args.check_validation:
        result["validation"] = check_validation(
            predictor,
            repository_root=args.repository_root,
            data_dir=args.data_dir,
            predictions_dir=args.predictions_dir,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Model eğitimi/refit yapılmadı. Test verisi açılmadı.")


if __name__ == "__main__":
    main()
