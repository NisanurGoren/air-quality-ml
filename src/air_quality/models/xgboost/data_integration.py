"""Ortak v5 S1/S2 paketinin XGBoost için salt okunur bağlantısı."""

import json
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from ...features.impute_predictors import MISSING_INDICATORS, NUMERIC_PREDICTORS, WIND_MISSING
from .cv import _read_hours
from .evaluation import _numeric_vector, _station_hours
from .prediction_policy import PredictionPolicy


DEFAULT_DATA_DIR = Path("artifacts/s1_s2_modeling/02_preprocessed_data")
DATA_VERSION = "air_quality_s1_s2_v5_unimputed_pretransform_contract"
_CONTRACT_FILE = "tuning_contract_manifest.json"
_HOURS_FILE = "split_manifest.csv"
_ROW_COUNTS = {"train": 288369, "validation": 61823, "test": 61837}
_HOUR_COUNTS = {"train": 24544, "validation": 5260, "test": 5260}
_S1_FEATURES = (
    "station", "wd", *NUMERIC_PREDICTORS, *MISSING_INDICATORS,
    "month", "hour", "dayofweek", "is_weekend", "hour_sin", "hour_cos",
    "month_sin", "month_cos", "TEMP_DEWP_DIFF", "RH", "wd_missing", "wind_u", "wind_v",
)
_S2_FEATURES = (
    *_S1_FEATURES,
    "PM10_lag_1", "PM10_lag_3", "SO2_lag_1", "NO2_lag_1", "NO2_lag_3",
    "CO_lag_1", "CO_lag_3", "O3_lag_1", "TEMP_lag_1", "PRES_lag_1", "DEWP_lag_1",
    "RAIN_lag_1", "WSPM_lag_1", "WSPM_lag_3", "wind_u_lag_1", "wind_v_lag_1", "RH_lag_1",
    *(f"PM2.5_lag_{lag}{suffix}" for lag in (1, 2, 3, 6, 12, 24) for suffix in ("", "_missing")),
    *(f"PM2.5_roll_{metric}_{window}" for window in (3, 6, 12, 24) for metric in ("mean", "std")),
    "PM2.5_diff_1_2",
)
_FEATURES = {"S1": _S1_FEATURES, "S2": _S2_FEATURES}
_KEY_COLUMNS = ("row_idx", "station", "datetime", "split", "time_group")
_CONTEXT_KEYS = ["station", "datetime", "split"]


@dataclass(frozen=True)
class LoadedSplit:
    """Kronolojik, ham X/y/metadata ve ortak sözleşmenin kimliği."""

    X: pd.DataFrame
    y: np.ndarray
    metadata: pd.DataFrame
    scenario: str
    split: str
    data_version: str
    feature_names: tuple[str, ...]
    numeric_predictors: tuple[str, ...]
    prediction_policy: PredictionPolicy
    train_manifest: pd.DataFrame
    source_sha256: dict[str, str]
    allow_boundary_history: bool
    use_lagged_pm25: bool

    @property
    def n_samples(self) -> int:
        return len(self.y)

    @property
    def contract_id(self) -> tuple[str, str, str]:
        """Ayrı yüklemelerde sürüm ve iki ortak manifesto dosyasını karşılaştırır."""
        return self.data_version, self.source_sha256[_CONTRACT_FILE], self.source_sha256[_HOURS_FILE]


def _validate_contract(contract, strict_dimensions: bool) -> dict[str, int]:
    if not isinstance(contract, dict) or contract.get("data_version") != DATA_VERSION:
        raise ValueError("Beklenmeyen veri sürümü.")
    if contract.get("negative_prediction_policy") != "np.clip(y_pred, 0.0, None)":
        raise ValueError("Negatif tahmin politikası ortak sözleşmeyle uyuşmuyor.")
    if contract.get("allow_boundary_history") is not True or contract.get("use_lagged_pm25") is not True:
        raise ValueError("S2 geçmiş erişim politikaları v5 sözleşmesiyle uyuşmuyor.")
    if (
        contract.get("categorical_columns") != ["station", "wd"]
        or contract.get("numeric_predictors") != list(NUMERIC_PREDICTORS)
        or contract.get("missing_indicators") != list(MISSING_INDICATORS)
        or contract.get("wind_missing_category") != WIND_MISSING
    ):
        raise ValueError("Kategorik sütunlar, sayısal tahmin ediciler veya eksiklik sözleşmesi hatalı.")
    rules = contract.get("cv_leakage_rules")
    if not isinstance(rules, dict) or (
        rules.get("group_key_same_hour_together") != "time_group (datetime)"
        or rules.get("fit_imputers_encoders_scalers_only_on_fold_train") is not True
        or rules.get("target_eligibility_after_split") != "target_observed == 1 (PM2.5 notna)"
        or rules.get("excluded_from_features") != ["target_observed", "quality_flags"]
    ):
        raise ValueError("Kronolojik CV veya kat içi ön işleme sözleşmesi hatalı.")

    for scenario, expected in _FEATURES.items():
        prefix = scenario.lower()
        features = contract.get(f"{prefix}_pretransform_feature_order")
        count = contract.get(f"{prefix}_pretransform_feature_count")
        if (
            not isinstance(features, list)
            or not all(isinstance(name, str) for name in features)
            or len(set(features)) != len(features)
            or type(count) is not int
            or count != len(features)
        ):
            raise ValueError(f"{scenario} özellik listesi veya sayısı geçersiz.")
        digest = sha256(json.dumps(features, ensure_ascii=False).encode("utf-8")).hexdigest()
        if digest != contract.get(f"{prefix}_feature_order_sha256"):
            raise ValueError(f"{scenario} özellik sırası SHA-256 özeti uyuşmuyor.")
        if tuple(features) != expected:
            raise ValueError(f"{scenario} özellik listesi veya sırası v5 sözleşmesiyle uyuşmuyor.")

    counts = contract.get("row_counts")
    if (
        not isinstance(counts, dict) or counts.keys() != _ROW_COUNTS.keys()
        or any(type(count) is not int or count < 1 for count in counts.values())
        or (strict_dimensions and counts != _ROW_COUNTS)
    ):
        raise ValueError("Manifesto satır sayıları geçersiz.")
    return counts


def _validate_hours(manifest: pd.DataFrame, strict_dimensions: bool) -> pd.DataFrame:
    if list(manifest) != ["datetime", "split"]:
        raise ValueError("Saat manifestosu datetime ve split sütunlarını içermeli.")
    hours = _read_hours(manifest[["datetime"]], "datetime", "Saat manifestosu")
    ranks = manifest["split"].map({"train": 0, "validation": 1, "test": 2})
    if (
        not hours.is_unique or not hours.is_monotonic_increasing
        or not (np.diff(hours.to_numpy()) == np.timedelta64(1, "h")).all()
        or ranks.isna().any() or not ranks.is_monotonic_increasing or set(ranks) != {0, 1, 2}
    ):
        raise ValueError("Saat manifestosu benzersiz, kesintisiz ve kronolojik üç bölüm içermeli.")
    if strict_dimensions and manifest["split"].value_counts().to_dict() != _HOUR_COUNTS:
        raise ValueError("Saat manifestosu bölüm boyutları v5 sözleşmesiyle uyuşmuyor.")
    return manifest.assign(datetime=hours)


def _validate_rows(X, targets, keys, context, manifest, scenario, split, n_rows):
    if not len(X) == len(targets) == len(keys) == len(context) == n_rows:
        raise ValueError("X, y, keys ve context satır sayıları uyuşmuyor.")
    features = list(_FEATURES[scenario])
    if list(X) != features or list(targets) != ["PM2.5"] or list(keys) != list(_KEY_COLUMNS):
        raise ValueError("X özellik sırası, y veya keys şeması uyuşmuyor.")
    if not context.columns.is_unique or not (
        set(features + _CONTEXT_KEYS + ["PM2.5", "target_observed"]) <= set(context)
    ):
        raise ValueError("Context gerekli özellikleri, hedefi ve anahtarları içermeli.")
    if keys["row_idx"].dtype.kind not in "iu" or not np.array_equal(keys["row_idx"], np.arange(n_rows)):
        raise ValueError("row_idx özgün dosya konumlarıyla eşleşmiyor.")
    _, hours = _station_hours(keys, "datetime")
    keys = keys.assign(datetime=hours)
    if not keys["split"].eq(split).fillna(False).all() or not keys["datetime"].map(
        manifest.set_index("datetime")["split"]
    ).eq(split).all():
        raise ValueError("Satır split üyeliği saat manifestosuyla uyuşmuyor.")
    if not keys["time_group"].eq(keys["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")).fillna(False).all():
        raise ValueError("time_group, datetime anahtarıyla uyuşmuyor.")
    y = _numeric_vector(targets["PM2.5"], "PM2.5")
    if (y < 0).any() or not context["target_observed"].eq(1).fillna(False).all():
        raise ValueError("PM2.5 hedefleri negatif olmayan gözlenmiş ölçümler olmalı.")
    if not keys[_CONTEXT_KEYS].equals(context[_CONTEXT_KEYS]):
        raise ValueError("Context ve keys satır anahtarları uyuşmuyor.")
    if not np.array_equal(y, context["PM2.5"]):
        raise ValueError("Context ve y hedefleri satır bazında uyuşmuyor.")
    if not X.equals(context[features]):
        raise ValueError("Context ve X ham özellikleri satır bazında uyuşmuyor.")
    for name in features[2:]:
        values = X[name]
        if values.dtype.kind not in "iuf" or np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"{name} sayısal olmalı ve sonsuz değer içermemeli.")

    order = keys.sort_values(["datetime", "station"]).index.to_numpy()
    sorted_keys = keys.iloc[order].reset_index(drop=True)
    if not sorted_keys[_CONTEXT_KEYS].equals(context[_CONTEXT_KEYS].iloc[order].reset_index(drop=True)):
        raise ValueError("Sıralama sonrası satır anahtarları uyuşmuyor.")
    return X.iloc[order].reset_index(drop=True), y[order], sorted_keys


def _require_pyarrow() -> None:
    try:
        import_module("pyarrow")
    except ImportError as error:
        raise ImportError("S1/S2 Parquet verisini okumak için etkin Python ortamında PyArrow gerekli.") from error


def _read_split_manifest(root: Path, *, strict_dimensions: bool):
    source_sha256 = {}
    contract_bytes = (root / _CONTRACT_FILE).read_bytes()
    source_sha256[_CONTRACT_FILE] = sha256(contract_bytes).hexdigest()
    contract = json.loads(contract_bytes.decode("utf-8-sig"))
    counts = _validate_contract(contract, strict_dimensions)
    with (root / _HOURS_FILE).open("rb") as stream:
        source_sha256[_HOURS_FILE] = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        manifest = _validate_hours(pd.read_csv(stream), strict_dimensions)
    return contract, counts, manifest, source_sha256


def _split_table_names(scenario: str, tag: str) -> tuple[str, ...]:
    return (
        f"{scenario}_X_{tag}_raw_pretransform.parquet", f"y_{tag}.parquet",
        f"keys_{tag}.parquet", f"S2_full_context_{tag}_pretransform.parquet",
    )


def _read_split_tables(
    root: Path, scenario: str, tag: str, source_sha256: dict[str, str],
    *, expected_sha256: dict[str, str] | None = None,
):
    if tag == "test" and expected_sha256 is None:
        raise ValueError("Test Parquet dosyaları için onaylı SHA256 referansları gerekli.")
    with ExitStack() as stack:
        streams = []
        for name in _split_table_names(scenario, tag):
            stream = stack.enter_context((root / name).open("rb"))
            digest = file_digest(stream, "sha256").hexdigest()
            if expected_sha256 is not None and digest != expected_sha256.get(name):
                raise ValueError(f"Test Parquet SHA256 değeri uyuşmuyor: {name}")
            source_sha256[name] = digest
            stream.seek(0)
            streams.append(stream)
        # Her dosyanın özeti doğrulanmadan hiçbir Parquet tablosu ayrıştırılmaz.
        return [pd.read_parquet(stream, engine="pyarrow").reset_index(drop=True) for stream in streams]


def load_split(
    scenario: str,
    split: str,
    *,
    directory: str | Path = DEFAULT_DATA_DIR,
    strict_dimensions: bool = True,
) -> LoadedSplit:
    """S1/S2 train veya validation girdilerini doğrular ve kronolojik sıralar.

    Ham eksiklikler korunur. Context yalnızca satır doğrulaması içindir;
    hedef filtresinden geçtiği için tam tarihçe değildir. CV'ye eksiksiz
    train_manifest verilmelidir. strict_dimensions=False küçük sentetik
    paketlerde yalnızca üretim satır ve saat sayılarını esnetir.

    source_sha256 okunan dosyaların kimliğini belgeler. Güvenilir bir
    referansla karşılaştırılmadığında tek başına veri doğruluğunu kanıtlamaz.
    """
    if scenario not in _FEATURES or split not in ("train", "validation"):
        raise ValueError("Yalnızca S1/S2 ve train/validation desteklenir.")
    _require_pyarrow()
    root = Path(directory)
    contract, counts, manifest, source_sha256 = _read_split_manifest(
        root, strict_dimensions=strict_dimensions,
    )
    tag = "train" if split == "train" else "val"
    tables = _read_split_tables(root, scenario, tag, source_sha256)
    X, y, metadata = _validate_rows(*tables, manifest, scenario, split, counts[split])
    return LoadedSplit(
        X, y, metadata, scenario, split, DATA_VERSION, _FEATURES[scenario], NUMERIC_PREDICTORS,
        "clip_zero", manifest.loc[manifest["split"].eq("train")].reset_index(drop=True),
        source_sha256, contract["allow_boundary_history"], contract["use_lagged_pm25"],
    )
