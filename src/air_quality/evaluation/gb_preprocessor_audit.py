from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _ensure_gb_estimator(base_estimator: Any | None) -> GradientBoostingRegressor:
    if base_estimator is None:
        return GradientBoostingRegressor(random_state=42)
    if not isinstance(base_estimator, GradientBoostingRegressor):
        raise TypeError(
            "Bu denetim yalnızca sklearn.ensemble.GradientBoostingRegressor içindir; "
            f"alınan tip: {type(base_estimator).__name__}"
        )
    return clone(base_estimator)


def evaluate_preprocessors_on_folds(
    df,
    feature_cols: list[str],
    target_col: str,
    splits,
    preprocessors: dict[str, Any],
    run_prefix: str,
    base_estimator: GradientBoostingRegressor | None = None,
    protocol_meta: dict[str, Any] | None = None,
    artifacts_root: str = "artifacts",
    metrics_root: str = "results/metrics",
    save_full_pipeline: bool = False,
) -> dict[str, dict[str, Any]]:
    """
    İki veya daha fazla ön işleme adayını aynı fold bölünmeleri üzerinde,
    öğrenilen dönüşümleri yalnızca train_idx üzerinde fit ederek karşılaştırır.
    """
    artifacts_base = Path(artifacts_root)
    metrics_base = Path(metrics_root)
    artifacts_base.mkdir(parents=True, exist_ok=True)
    metrics_base.mkdir(parents=True, exist_ok=True)

    estimator_template = _ensure_gb_estimator(base_estimator)
    summary: dict[str, dict[str, Any]] = {}

    for prep_name, prep_template in preprocessors.items():
        run_id = f"{run_prefix}_{prep_name}"
        fold_records: list[dict[str, Any]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            train_df = df.iloc[train_idx].copy()
            val_df = df.iloc[val_idx].copy()

            prep = clone(prep_template)
            X_train = prep.fit_transform(train_df[feature_cols], train_df[target_col])
            X_val = prep.transform(val_df[feature_cols])

            y_train = train_df[target_col].to_numpy()
            y_val = val_df[target_col].to_numpy()

            model = clone(estimator_template)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)

            mse = float(mean_squared_error(y_val, preds))
            rmse = float(np.sqrt(mse))
            mae = float(mean_absolute_error(y_val, preds))
            r2 = float(r2_score(y_val, preds))

            fold_records.append(
                {
                    "fold": int(fold_idx),
                    "n_train": int(len(train_idx)),
                    "n_val": int(len(val_idx)),
                    "rmse": rmse,
                    "mae": mae,
                    "mse": mse,
                    "r2": r2,
                }
            )

        pipeline_path = artifacts_base / run_id / "pipeline.joblib"
        artifact_saved = False

        if save_full_pipeline:
            full_prep = clone(prep_template)
            X_full = full_prep.fit_transform(df[feature_cols], df[target_col])
            full_model = clone(estimator_template).fit(X_full, df[target_col].to_numpy())

            pipeline_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "preprocessor": full_prep,
                    "model": full_model,
                    "features": list(feature_cols),
                    "model_family": "sklearn.ensemble.GradientBoostingRegressor",
                    "preprocessor_version": prep_name,
                },
                pipeline_path,
            )
            artifact_saved = True

        report: dict[str, Any] = {
            "run_id": run_id,
            "model_family": "sklearn.ensemble.GradientBoostingRegressor",
            "model_params": estimator_template.get_params(),
            "preprocessor_version": prep_name,
            "leakage_guard": "fit_on_train_idx_only",
            "protocol": protocol_meta or {},
            "artifact_path": str(pipeline_path),
            "artifact_saved": artifact_saved,
            "folds": fold_records,
            "mean_metrics": {
                "rmse": float(np.mean([r["rmse"] for r in fold_records])),
                "mae": float(np.mean([r["mae"] for r in fold_records])),
                "mse": float(np.mean([r["mse"] for r in fold_records])),
                "r2": float(np.mean([r["r2"] for r in fold_records])),
            },
        }

        metrics_path = metrics_base / f"{run_id}_validation.json"
        metrics_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        summary[prep_name] = report

    return summary
