from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone


def resolve_common_fold_preprocessor_class():
    """CommonFoldPreprocessor sÄ±nÄ±fÄ±nÄ± mevcut modÃ¼llerden bulur."""
    candidate_modules = [
        "air_quality.features.common_fold_preprocessor",
        "air_quality.features.fold_preprocessor",
        "air_quality.models.gradient_boosting.common_preprocessing",
    ]
    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "CommonFoldPreprocessor"):
                return getattr(mod, "CommonFoldPreprocessor"), mod_name
        except ImportError:
            continue
    raise ImportError(
        "CommonFoldPreprocessor bulunamadÄ±. SÄ±nÄ±fÄ±n bulunduÄŸu modÃ¼l adÄ±nÄ± "
        "resolve_common_fold_preprocessor_class() iÃ§ine ekleyebilirsin."
    )


def build_chronological_hour_folds(
    df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    datetime_col: str = "datetime",
    n_splits: int = 3,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """
    Tam saat manifestosundaki 'train' saatlerini kronolojik sÄ±rayla n_splits
    ardÄ±ÅŸÄ±k doÄŸrulama bloÄŸuna ayÄ±rÄ±r ve her fold iÃ§in (fold_name, train_idx, val_idx) Ã¼retir.
    """
    dt_series = pd.to_datetime(df[datetime_col])
    train_hours = (
        manifest_df.loc[manifest_df["split"] == "train", datetime_col]
        .pipe(pd.to_datetime)
        .sort_values()
        .unique()
    )
    hour_chunks = [chunk for chunk in np.array_split(train_hours, n_splits) if len(chunk) > 0]

    folds: list[tuple[str, np.ndarray, np.ndarray]] = []
    for idx, val_hours in enumerate(hour_chunks, start=1):
        val_start = pd.Timestamp(val_hours[0])
        val_end = pd.Timestamp(val_hours[-1])

        # O katÄ±n doÄŸrulama penceresinden Ã¶nceki tÃ¼m saatler eÄŸitimdir (kronolojik ve sÄ±zÄ±ntÄ±sÄ±z)
        tr_idx = df.index[dt_series < val_start].to_numpy()
        va_idx = df.index[(dt_series >= val_start) & (dt_series <= val_end)].to_numpy()

        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue

        folds.append((f"chrono_fold_{idx}", tr_idx, va_idx))

    return folds


def _to_named_dataframe(transformed: Any, fallback_names: list[str] | None = None) -> pd.DataFrame:
    """Preprocessor Ã§Ä±ktÄ±sÄ±nÄ± sÃ¼tun adlarÄ±yla birlikte DataFrame'e Ã§evirir."""
    if isinstance(transformed, pd.DataFrame):
        return transformed.copy()
    arr = np.asarray(transformed)
    if fallback_names is not None and len(fallback_names) == arr.shape[1]:
        cols = list(fallback_names)
    else:
        cols = [f"col_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


def _extract_feature_names(prep: Any, df_out: pd.DataFrame) -> list[str]:
    if hasattr(prep, "get_feature_names_out"):
        try:
            names = prep.get_feature_names_out()
            if names is not None and len(names) == df_out.shape[1]:
                return [str(x) for x in names]
        except Exception:
            pass
    return [str(c) for c in df_out.columns]


def _compare_pair(
    fold_name: str,
    part_name: str,
    prep_fold: Any,
    out_fold_raw: Any,
    prep_common: Any,
    out_common_raw: Any,
) -> dict[str, Any]:
    df_f = _to_named_dataframe(out_fold_raw)
    df_c = _to_named_dataframe(out_common_raw)

    cols_f = _extract_feature_names(prep_fold, df_f)
    cols_c = _extract_feature_names(prep_common, df_c)
    df_f.columns = cols_f
    df_c.columns = cols_c

    same_names_exact_order = cols_f == cols_c
    only_in_fold = [c for c in cols_f if c not in set(cols_c)]
    only_in_common = [c for c in cols_c if c not in set(cols_f)]
    common_cols = [c for c in cols_f if c in set(cols_c)]

    differing_cols: list[str] = []
    per_col_max_diff: dict[str, float] = {}
    same_row_count = min(len(df_f), len(df_c))

    for col in common_cols:
        s_f = df_f[col].iloc[:same_row_count]
        s_c = df_c[col].iloc[:same_row_count]

        if pd.api.types.is_numeric_dtype(s_f) and pd.api.types.is_numeric_dtype(s_c):
            a = pd.to_numeric(s_f, errors="coerce").to_numpy(dtype=np.float64)
            b = pd.to_numeric(s_c, errors="coerce").to_numpy(dtype=np.float64)
            both_nan = np.isnan(a) & np.isnan(b)
            valid = ~both_nan
            if not np.all(valid):
                # Biri NaN diÄŸeri sayÄ±sal olan satÄ±rlar varsa fark olarak iÅŸaretle
                if np.any(np.isnan(a) != np.isnan(b)):
                    differing_cols.append(col)
                    per_col_max_diff[col] = float("inf")
                    continue
            if np.any(valid):
                diff_val = float(np.max(np.abs(a[valid] - b[valid])))
            else:
                diff_val = 0.0
            per_col_max_diff[col] = diff_val
            if diff_val > 1e-12:
                differing_cols.append(col)
        else:
            neq = ~(s_f.astype(str).to_numpy() == s_c.astype(str).to_numpy())
            if np.any(neq):
                differing_cols.append(col)
                per_col_max_diff[col] = float(np.sum(neq))
            else:
                per_col_max_diff[col] = 0.0

    numeric_diffs = [v for v in per_col_max_diff.values() if np.isfinite(v)]
    max_abs_diff = float(max(numeric_diffs)) if numeric_diffs else 0.0

    return {
        "fold": fold_name,
        "split_part": part_name,
        "rows_fold_preprocessor": int(len(df_f)),
        "rows_common_fold_preprocessor": int(len(df_c)),
        "row_count_match": bool(len(df_f) == len(df_c)),
        "n_cols_fold_preprocessor": int(len(cols_f)),
        "n_cols_common_fold_preprocessor": int(len(cols_c)),
        "feature_names_and_order_match": bool(same_names_exact_order),
        "only_in_fold_preprocessor": only_in_fold,
        "only_in_common_fold_preprocessor": only_in_common,
        "differing_common_cols": differing_cols,
        "max_abs_diff": max_abs_diff,
    }


def compare_fold_and_common_preprocessors(
    unimputed_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    fold_prep_template: Any,
    common_prep_template: Any,
    output_json_path: str | Path | None = None,
    n_splits: int = 3,
) -> dict[str, Any]:
    """
    Ã–ncesinde StationMedianImputer uygulamadan, V5 doldurulmamÄ±ÅŸ girdi Ã¼zerinde
    aynÄ± 3 kronolojik katta FoldPreprocessor ve CommonFoldPreprocessor Ã§Ä±ktÄ±larÄ±nÄ±
    her fold iÃ§inde yalnÄ±zca kendi eÄŸitim kÄ±smÄ±na fit ederek karÅŸÄ±laÅŸtÄ±rÄ±r.
    """
    folds = build_chronological_hour_folds(
        df=unimputed_df,
        manifest_df=manifest_df,
        datetime_col="datetime",
        n_splits=n_splits,
    )

    records: list[dict[str, Any]] = []
    for fold_name, tr_idx, va_idx in folds:
        tr_df = unimputed_df.loc[tr_idx].copy()
        va_df = unimputed_df.loc[va_idx].copy()

        # Her sÄ±nÄ±f yalnÄ±zca kendi fold eÄŸitim verisine (tr_df) fit edilir
        p_fold = clone(fold_prep_template).fit(tr_df)
        p_common = clone(common_prep_template).fit(tr_df)

        fold_tr_out = p_fold.transform(tr_df)
        fold_va_out = p_fold.transform(va_df)

        common_tr_out = p_common.transform(tr_df)
        common_va_out = p_common.transform(va_df)

        records.append(
            _compare_pair(fold_name, "train", p_fold, fold_tr_out, p_common, common_tr_out)
        )
        records.append(
            _compare_pair(fold_name, "validation", p_fold, fold_va_out, p_common, common_va_out)
        )

    global_max_abs_diff = max((r["max_abs_diff"] for r in records), default=0.0)
    report: dict[str, Any] = {
        "audit_type": "direct_preprocessor_comparison_unimputed_v5_chrono_folds",
        "station_median_imputer_preapplied": False,
        "model_training_performed": False,
        "n_chronological_folds": len(folds),
        "global_max_abs_diff": float(global_max_abs_diff),
        "comparisons": records,
    }

    if output_json_path is not None:
        out_path = Path(output_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report