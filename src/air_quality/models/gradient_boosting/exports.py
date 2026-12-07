"""Gradient Boosting doğrulama çıktılarının kaydedilmesi."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def save_validation_outputs(
    *,
    run_id,
    metrics,
    metadata,
    y_true,
    y_pred,
    output_dir="results",
):
    """Metrikleri ve satır sırası eşleşen doğrulama tahminlerini kaydeder.

    metadata, doğrulama verisiyle aynı sırada station ve timestamp
    sütunlarını içermelidir. İndeks üzerinden otomatik eşleştirme yapılmaz.
    Seviye etiketleri bu aşamada üretilmez.
    """
    if not isinstance(run_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id
    ):
        raise ValueError("run_id yalnızca harf, rakam, alt çizgi ve tire içermeli.")

    required = ["station", "timestamp"]
    if not all(column in metadata.columns for column in required):
        raise ValueError("metadata station ve timestamp sütunlarını içermeli.")

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Hedefler ve tahminler tek boyutlu olmalı.")

    if not (len(metadata) == len(actual) == len(predicted)):
        raise ValueError("Metadata, hedef ve tahmin uzunlukları aynı olmalı.")

    if len(actual) == 0:
        raise ValueError("Boş tahmin çıktısı kaydedilemez.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Hedefler ve tahminler sonlu sayılar olmalı.")

    frame = metadata.loc[:, required].copy().reset_index(drop=True)
    if frame.isna().any().any():
        raise ValueError("İstasyon ve zaman bilgileri eksik olamaz.")
    if frame.duplicated(required).any():
        raise ValueError("İstasyon ve zaman anahtarları benzersiz olmalı.")

    frame["y_true"] = actual
    frame["y_pred"] = predicted

    numeric_metrics = {
        name: float(value) for name, value in metrics.items()
    }
    payload = {
        "run_id": run_id,
        "split": "validation",
        "n_samples": len(frame),
        "metrics": numeric_metrics,
    }
    metrics_text = json.dumps(
        payload, ensure_ascii=False, indent=2, allow_nan=False
    )

    root = Path(output_dir)
    metrics_path = root / "metrics" / f"{run_id}_validation.json"
    predictions_path = root / "predictions" / f"{run_id}_validation.csv"

    if metrics_path.exists() or predictions_path.exists():
        raise FileExistsError("Bu run_id için çıktı var; yeni bir kimlik kullan.")

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_path.write_text(metrics_text + "\n", encoding="utf-8")
    frame.to_csv(predictions_path, index=False, encoding="utf-8")

    return metrics_path, predictions_path
