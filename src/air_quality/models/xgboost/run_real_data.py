"""S1/S2 veri kontrolü ve XGBoost doğrulama deneyleri."""

import argparse
import json
import math
import platform
import subprocess
from collections.abc import Callable, Mapping
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from inspect import getsourcefile
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ...features.fold_preprocessor import FoldPreprocessor
from .cv import build_time_series_cv
from .data_integration import DEFAULT_DATA_DIR, load_split
from .evaluation import CLASS_POLICIES, DEFAULT_CLASS_POLICY, ClassPolicy, _validate_class_policy, evaluate_air_quality
from .exports import (
    _ensure_new,
    _evaluation_paths,
    _json_text,
    _publish,
    _validate_run,
    save_evaluation_outputs,
    save_model_artifact,
)
from .model import build_model
from .optimization import DEFAULT_PARAM_DISTRIBUTIONS, _validate_parameter_names
from .pipeline import PipelineResult, train_baseline_pipeline, tune_pipeline, validate_split_pair
from .rolling_evaluation import _coverage_policy, _validate_min_periods, evaluate_rolling_averages


_CLI_PREPROCESSOR = object()


def check_data(scenario: str, *, data_dir: str | Path = DEFAULT_DATA_DIR, n_splits: int = 3) -> dict:
    """Train ve validation sözleşmesi ile saat bazlı CV indekslerini raporlar."""
    train = load_split(scenario, "train", directory=data_dir)
    validation = load_split(scenario, "validation", directory=data_dir)
    validate_split_pair(train, validation)
    folds = build_time_series_cv(train.metadata, train.train_manifest, n_splits=n_splits)
    return {
        "scenario": scenario,
        "data_version": train.data_version,
        "contract_id": train.contract_id,
        "train_shape": train.X.shape,
        "validation_shape": validation.X.shape,
        "n_raw_features": len(train.feature_names),
        "prediction_policy": train.prediction_policy,
        "allow_boundary_history": train.allow_boundary_history,
        "use_lagged_pm25": train.use_lagged_pm25,
        "cv_folds": [
            {"train_rows": len(fold_train), "validation_rows": len(fold_val)}
            for fold_train, fold_val in folds
        ],
        "input_sha256": {"train": train.source_sha256, "validation": validation.source_sha256},
    }


def _parameter_values(value):
    """Model ayarlarında sonlu olmayan float değerleri etiketli JSON'a taşır.

    Örneğin XGBoost missing=NaN değeri {"nonfinite_float": "NaN"} olur.
    Infinity ve -Infinity ayrı değerlerdir. Metrik JSON kuralları gevşetilmez.
    """
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        label = "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        return {"nonfinite_float": label}
    if isinstance(value, Mapping):
        return {key: _parameter_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)) and (
        not isinstance(value, np.ndarray) or value.ndim > 0
    ):
        return [_parameter_values(item) for item in value]
    if isinstance(value, np.ndarray):
        return _parameter_values(value.item())
    return value


def _validate_search_space(param_distributions: Mapping | None) -> tuple[dict, dict]:
    source = DEFAULT_PARAM_DISTRIBUTIONS if param_distributions is None else param_distributions
    if not isinstance(source, Mapping) or not source:
        raise ValueError("Arama uzayı boş olmayan bir parametre eşlemesi olmalı.")
    if not all(isinstance(name, str) for name in source):
        raise ValueError("Arama uzayındaki parametre adları metin olmalı.")
    if {"random_state", "seed"}.intersection(source):
        raise ValueError("random_state ve seed arama uzayında değiştirilemez.")
    _validate_parameter_names(source, build_model())

    space, metadata = {}, {}
    for name, candidates in source.items():
        if not isinstance(candidates, (list, tuple, np.ndarray)) or (
            isinstance(candidates, np.ndarray) and candidates.ndim != 1
        ):
            raise ValueError(
                f"{name}: adaylar list, tuple veya tek boyutlu NumPy array olmalı; "
                "olasılık dağılımları desteklenmez."
            )
        if len(candidates) == 0:
            raise ValueError(f"{name}: aday dizisi boş olamaz.")
        space[name] = list(candidates)
        try:
            metadata[name] = _parameter_values(space[name])
            _json_text({name: metadata[name]})
        except (TypeError, ValueError, OverflowError, RecursionError) as error:
            raise ValueError(f"{name}: aday değerleri JSON ile kaydedilebilmeli.") from error
    return space, metadata


def _validate_options(n_iter, n_splits, random_state, n_jobs, verbose):
    if any(isinstance(value, bool) or not isinstance(value, Integral)
           for value in (n_iter, n_splits, random_state, n_jobs, verbose)):
        raise ValueError("n_iter, n_splits, random_state, n_jobs ve verbose tam sayı olmalı.")
    if n_iter < 1 or n_splits < 2 or not 0 <= random_state <= 2**32 - 1 or n_jobs == 0 or verbose < 0:
        raise ValueError("n_iter ≥ 1, n_splits ≥ 2, seed 0–2³²−1, n_jobs ≠ 0 ve verbose ≥ 0 olmalı.")


def _git(directory: Path, *args: str) -> bytes | None:
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=directory, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _source_identity(transformer) -> tuple[dict, dict]:
    directory = Path(__file__).resolve().parent
    head = _git(directory, "rev-parse", "HEAD")
    root = _git(directory, "rev-parse", "--show-toplevel")
    status = _git(directory, "status", "--porcelain")
    git_info = {
        "head_commit": head.decode().strip() if head else None,
        "working_tree_dirty": bool(status) if status is not None else None,
        "xgboost_code_commit": None,
    }
    repository = Path(root.decode("utf-8").strip()) if root else None
    if repository and head and directory.is_relative_to(repository):
        code_status = _git(repository, "status", "--porcelain", "--",
                           directory.relative_to(repository).as_posix())
        tracked = _git(directory, "ls-files", "--error-unmatch", Path(__file__).name)
        if tracked and code_status == b"":
            git_info["xgboost_code_commit"] = git_info["head_commit"]

    identity = {"local_source_sha256": None, "source_commit": None, "git_blob_oid": None}
    try:
        filename = getsourcefile(type(transformer))
        source = Path(filename).resolve() if filename else None
        if source is None:
            return git_info, identity
        contents = source.read_bytes()
    except (OSError, TypeError):
        return git_info, identity
    identity["local_source_sha256"] = sha256(contents).hexdigest()
    if repository and head and source.is_relative_to(repository):
        relative = source.relative_to(repository).as_posix()
        ref = f"{git_info['head_commit']}:{relative}"
        blob = _git(repository, "show", ref)
        if blob is not None and contents.replace(b"\r\n", b"\n") == blob.replace(b"\r\n", b"\n"):
            commit = _git(repository, "log", "-1", "--format=%H", git_info["head_commit"], "--", relative)
            oid = _git(repository, "rev-parse", ref)
            identity["source_commit"] = commit.decode().strip() if commit else None
            identity["git_blob_oid"] = oid.decode().strip() if oid else None
    return git_info, identity


def _dependency_versions() -> dict:
    packages = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib",
                    "pyarrow", "shap", "matplotlib"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return packages


def run_training(
    scenario: str,
    mode: str,
    *,
    preprocessor,
    preprocessing_version: str,
    run_id: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    artifacts_dir: str | Path = "artifacts",
    output_dir: str | Path = "results",
    model_params: Mapping | None = None,
    param_distributions: Mapping | None = None,
    n_iter: int = 15,
    n_splits: int = 3,
    random_state: int = 42,
    n_jobs: int = 1,
    verbose: int = 0,
    class_policy: ClassPolicy = DEFAULT_CLASS_POLICY,
    rolling_min_periods: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Açıkça verilen ön işleyiciyle baseline veya tuning deneyini çalıştırır.

    Yalnızca train/validation yüklenir. n_jobs CV arama paralelliğidir.
    Tune modu JSON ile kaydedilebilen, boş olmayan list, tuple veya tek
    boyutlu NumPy dizilerini kabul eder. Dağılımlar bu akışta desteklenmez.
    Sınıf ve rolling politikaları fit sonrasında uygulanır. 24 saatlik
    değerlendirme yalnızca rolling_min_periods açıkça verilirse çalışır.
    """
    if mode not in ("baseline", "tune"):
        raise ValueError("Programatik eğitim modu baseline veya tune olmalı.")
    if preprocessor is None:
        raise ValueError("Eğitim için ortak ön işleyici açıkça verilmelidir.")
    if not isinstance(preprocessing_version, str) or not preprocessing_version.strip():
        raise ValueError("Ön işleme sürümü açıkça verilmelidir.")
    if (mode == "tune" and model_params is not None) or (
        mode == "baseline" and param_distributions is not None
    ):
        raise ValueError("model_params baseline, param_distributions tune moduna aittir.")
    _validate_options(n_iter, n_splits, random_state, n_jobs, verbose)
    _validate_run(run_id, scenario)
    _validate_class_policy(class_policy)
    if rolling_min_periods is not None:
        _validate_min_periods(rolling_min_periods)
    if mode == "tune":
        search_space, search_metadata = _validate_search_space(param_distributions)
    artifact_root, output_root = Path(artifacts_dir), Path(output_dir)
    run_dir = artifact_root / run_id
    for folder in (artifact_root, output_root, run_dir, output_root / "metrics", output_root / "predictions"):
        if folder.exists() and not folder.is_dir():
            raise FileExistsError(f"Çıktı yolu bir dizin değil: {folder}")
    model_path, metadata_path, cv_path = (
        run_dir / "model.joblib", run_dir / "metadata.json", run_dir / "cv_results.csv",
    )
    metrics_path, predictions_path, raw_path = _evaluation_paths(output_root, run_id, "validation")
    _ensure_new(artifact_root, model_path, metadata_path, cv_path)
    _ensure_new(output_root, metrics_path, predictions_path, raw_path)

    if progress:
        progress(f"{scenario} / {run_id} — train ve validation yükleniyor.")
    train = load_split(scenario, "train", directory=data_dir)
    validation = load_split(scenario, "validation", directory=data_dir)
    if preprocessor is _CLI_PREPROCESSOR:
        preprocessor = FoldPreprocessor(feature_list=train.feature_names, scale=False)
    preprocessor_params = _parameter_values(preprocessor.get_params()) if callable(
        getattr(preprocessor, "get_params", None)
    ) else None
    try:
        _json_text({"preprocessor_params": preprocessor_params})
    except (TypeError, ValueError, OverflowError, RecursionError):
        # Programatik çağıranlar JSON'a taşınamayan sklearn nesneleri verebilir.
        preprocessor_params = None
    git_info, source_identity = _source_identity(preprocessor)
    if progress:
        progress(f"Train {train.n_samples}, validation {validation.n_samples} satır.")
        if mode == "tune":
            planned = min(n_iter, math.prod(map(len, search_space.values())))
            progress(f"Optimizasyon başlıyor — {planned} aday, {n_splits} kronolojik CV katı.")
        else:
            progress("Baseline eğitimi başlıyor.")
    # Pipeline giriş noktaları fit öncesinde ortak veri sözleşmesini doğrular.
    if mode == "baseline":
        result = train_baseline_pipeline(
            train, validation, preprocessor,
            model_params={**(model_params or {}), "random_state": random_state},
        )
    else:
        result = tune_pipeline(
            train, validation, preprocessor, param_distributions=search_space,
            n_iter=n_iter, n_splits=n_splits, random_state=random_state, n_jobs=n_jobs, verbose=verbose,
        )

    quality = evaluate_air_quality(
        validation.y, result.evaluation_predictions, class_policy=class_policy,
    )
    rolling = None
    if rolling_min_periods is not None:
        rolling = evaluate_rolling_averages(
            validation.metadata, validation.y, result.raw_predictions, split="validation",
            min_periods=rolling_min_periods, prediction_policy=result.prediction_policy,
            class_policy=class_policy,
        )
    transformer_class = type(result.pipeline.named_steps["preprocessor"])
    model_parameters = result.pipeline.named_steps["model"].get_params()
    provenance = {
        "data_version": train.data_version,
        "feature_names": train.feature_names,
        "model_parameters": _parameter_values(model_parameters),
        "dependency_versions": _dependency_versions(),
    }
    experiment = {
        "mode": mode,
        "split": "validation",
        "n_samples": validation.n_samples,
        "contract_id": train.contract_id,
        "raw_feature_names": train.feature_names,
        "raw_feature_order_sha256": sha256(
            json.dumps(train.feature_names, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "transformed_feature_names": result.transformed_feature_names,
        "preprocessor_class": f"{transformer_class.__module__}.{transformer_class.__qualname__}",
        "preprocessor": {
            "class": transformer_class.__qualname__,
            "module": transformer_class.__module__,
            "params": preprocessor_params,
            **source_identity,
        },
        "git": git_info,
        "preprocessing_version": preprocessing_version,
        "prediction_policy": result.prediction_policy,
        "allow_boundary_history": train.allow_boundary_history,
        "use_lagged_pm25": train.use_lagged_pm25,
        "cv_n_splits": n_splits if mode == "tune" else None,
        "random_state": random_state,
        "model_random_state": model_parameters["random_state"],
        "search_settings": {
            "n_iter": n_iter, "n_jobs": n_jobs, "verbose": verbose, "scoring": "clip_zero_rmse",
            "param_distributions": search_metadata,
            "evaluated_candidates": len(result.cv_results["params"]),
        } if mode == "tune" else None,
        "best_params": _parameter_values(result.best_params),
        "input_sha256": {"train": train.source_sha256, "validation": validation.source_sha256},
        "class_conversion_status": "Seçilen sınıf kuralının ekip karşılaştırmasındaki kullanımı geçicidir.",
        "class_conversion_policy": class_policy,
        "class_metrics_provisional": True,
        "rolling_24h_status": (
            "Seçilen kapsamayla hesaplandı." if rolling is not None
            else "Minimum kapsama seçilmediği için ertelendi."
        ),
        "rolling_24h_policy": _coverage_policy(rolling.min_periods) if rolling is not None else None,
        "rolling_min_periods": rolling.min_periods if rolling is not None else None,
        "optimization_includes_refit": mode == "tune",
    }
    timings = {
        "training_seconds": result.training_seconds,
        "prediction_seconds": result.prediction_seconds,
        "optimization_seconds": result.optimization_seconds,
        "best_cv_rmse": result.best_cv_rmse,
    }
    artifact_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=artifact_root) as model_stage, TemporaryDirectory(dir=output_root) as result_stage:
        staged_model, staged_metadata = save_model_artifact(
            result.pipeline, run_id=run_id, scenario=scenario, artifacts_dir=model_stage,
            experiment_metadata={**experiment, **timings}, **provenance,
        )
        staged_metrics, staged_predictions = save_evaluation_outputs(
            run_id=run_id, scenario=scenario, split="validation", metadata=validation.metadata,
            y_true=validation.y, y_pred=result.evaluation_predictions,
            raw_predictions=result.raw_predictions, prediction_policy=result.prediction_policy,
            class_policy=class_policy, rolling=rolling,
            regression_metrics=result.regression_metrics, air_quality_metrics=quality,
            experiment_metadata=experiment, output_dir=result_stage, **provenance, **timings,
        )
        staged_raw = _evaluation_paths(Path(result_stage), run_id, "validation")[2]
        files = (
            (staged_model, model_path), (staged_metadata, metadata_path),
            (staged_metrics, metrics_path), (staged_predictions, predictions_path),
            (staged_raw, raw_path),
        )
        if result.cv_results is not None:
            staged_cv = Path(model_stage) / "cv_results.csv"
            pd.DataFrame(result.cv_results).to_csv(staged_cv, index=False, encoding="utf-8")
            files += ((staged_cv, cv_path),)
        _publish(files)
    if progress:
        progress("Deney tamamlandı — validation " + json.dumps(result.regression_metrics, ensure_ascii=False))
        progress(f"Geçici sınıf metrikleri ({class_policy}) — "
                 f"accuracy={quality['accuracy']}, macro_f1={quality['macro_f1']}")
        if rolling is not None:
            progress(f"24 saatlik kapsam ({rolling.min_periods}/24) — "
                     f"{rolling.valid_windows}/{rolling.total_observations} (%{100 * rolling.coverage_ratio:.2f})")
        for _, destination in files:
            progress(f"Yazıldı — {destination}")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("S1", "S2"), required=True)
    parser.add_argument("--mode", choices=("check", "baseline", "tune"), default="check",
                        help="check yalnızca veriyi denetler; baseline ve tune model eğitir")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="v5 Parquet paketinin dizini")
    parser.add_argument("--run-id", help="eğitim için zorunlu ve benzersiz (ör. xgboost_S1_common_baseline_v1)")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-iter", type=int, default=15, help="tuning aday bütçesi")
    parser.add_argument("--n-splits", type=int, default=3, help="kronolojik CV katı sayısı")
    parser.add_argument("--random-state", type=int, default=42, help="model ve aramanın tohumu")
    parser.add_argument("--n-jobs", type=int, default=1, help="CV paralelliği")
    parser.add_argument("--verbose", type=int, default=0, help="RandomizedSearchCV ayrıntı düzeyi")
    parser.add_argument("--class-policy", choices=CLASS_POLICIES, default=DEFAULT_CLASS_POLICY,
                        help="saatlik ve 24 saatlik sınıf dönüşümü")
    parser.add_argument("--rolling-min-periods", type=int, choices=range(1, 25), metavar="1–24",
                        help="24 saatlik değerlendirmeyi açar ve minimum eşleşmiş saat sayısını belirler")
    args = parser.parse_args(argv)
    try:
        _validate_options(args.n_iter, args.n_splits, args.random_state, args.n_jobs, args.verbose)
        if args.run_id is not None:
            _validate_run(args.run_id, args.scenario)
        if args.mode == "check":
            print(json.dumps(check_data(args.scenario, data_dir=args.data_dir, n_splits=args.n_splits),
                             ensure_ascii=False, indent=2))
            return
        if args.run_id is None:
            parser.error("baseline ve tune için --run-id zorunlu.")
        run_training(
            args.scenario, args.mode, preprocessor=_CLI_PREPROCESSOR,
            preprocessing_version="common_fold_preprocessor", run_id=args.run_id,
            data_dir=args.data_dir, artifacts_dir=args.artifacts_dir, output_dir=args.output_dir,
            n_iter=args.n_iter, n_splits=args.n_splits, random_state=args.random_state,
            n_jobs=args.n_jobs, verbose=args.verbose, progress=lambda message: print(message, flush=True),
            class_policy=args.class_policy, rolling_min_periods=args.rolling_min_periods,
        )
    except (ImportError, OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
