"""Kayıtlı Gradient Boosting pipeline'larından eğitim yapmadan ağaç önemleri."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


def importance_tables(pipeline, feature_order):
    """Dönüştürülmüş ve ham değişkenlere gruplanmış impurity önemleri."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Ön işleme ve modeli içeren Pipeline gerekiyor.")
    preprocessor = pipeline.named_steps["preprocessing"]
    model = pipeline.named_steps["model"]
    if not isinstance(model, GradientBoostingRegressor):
        raise TypeError("Model GradientBoostingRegressor olmalı.")
    check_is_fitted(model)
    if list(preprocessor.feature_list) != list(feature_order):
        raise ValueError("Metadata özellik sırası ile model uyuşmuyor.")
    names = list(preprocessor.feature_names_out_)
    values = np.asarray(model.feature_importances_, dtype=float)
    if len(names) != len(values) or len(names) != len(set(names)):
        raise ValueError("Dönüştürülmüş özellik isimleri/önemleri uyuşmuyor.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Geçersiz önem değerleri.")
    if not (np.isclose(values.sum(), 1.) or np.isclose(values.sum(), 0.)):
        raise ValueError("Önem toplamı beklenen aralıkta değil.")
    raw = set(feature_order)
    sources = []
    for name in names:
        if name in raw:
            sources.append(name)
        elif "station" in raw and name.startswith("station_"):
            sources.append("station")
        elif "wd" in raw and name.startswith("wd_"):
            sources.append("wd")
        else:
            raise ValueError(f"Ham değişkene eşlenemeyen özellik: {name}")
    table = pd.DataFrame({"feature": names, "source_feature": sources, "importance": values})
    grouped = table.groupby("source_feature", sort=True, as_index=False)["importance"].sum()
    grouped = grouped.rename(columns={"source_feature": "feature"})
    return (table.sort_values(["importance", "feature"], ascending=[False, True]).reset_index(drop=True),
            grouped.sort_values(["importance", "feature"], ascending=[False, True]).reset_index(drop=True))


def generate_importance(artifacts_dir="artifacts", output_dir="results/figures/gradient_boosting_common_importance_v1"):
    """Yalnızca kullanıcının yerelde ürettiği güvenilir joblib kayıtlarını okur."""
    tables, sources, identities = {}, {}, []
    for scenario in ("S1", "S2"):
        run_id = f"gradient_boosting_{scenario}_common_tuned_v1"
        folder = Path(artifacts_dir) / run_id
        meta_path, model_path = folder / "metadata.json", folder / "pipeline.joblib"
        metadata = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if (metadata["run_id"] != run_id or metadata["scenario"] != scenario
                or metadata["mode"] != "tune" or metadata["split"] != "validation"):
            raise ValueError("Beklenen arama koşusunun metadata bilgileri uyuşmuyor.")
        identity = (metadata["data_version"], metadata["preprocessing_version"])
        identities.append(identity)
        pipeline = joblib.load(model_path)
        tables[scenario] = importance_tables(pipeline, metadata["feature_order"])
        sources[scenario] = {
            "run_id": run_id, "data_version": identity[0], "preprocessing_version": identity[1],
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "metadata_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
            "transformed_features": len(tables[scenario][0]),
        }
    if identities[0] != identities[1]:
        raise ValueError("S1/S2 veri veya ön işleme sürümleri farklı.")
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError("Çıktı klasörü zaten var; yeni --output-dir kullanın.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.mkdir(parents=True, exist_ok=False)
    with plt.rc_context({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2}):
        figure, axes = plt.subplots(1, 2, figsize=(13, 7))
        for axis, scenario in zip(axes, ("S1", "S2")):
            transformed, grouped = tables[scenario]
            transformed.to_csv(destination / f"{scenario}_transformed_importance.csv", index=False)
            grouped.to_csv(destination / f"{scenario}_grouped_importance.csv", index=False)
            top = grouped.head(15).iloc[::-1]
            axis.barh(top.feature, top.importance, color="#537895" if scenario == "S1" else "#dd8452")
            axis.set(title=f"{scenario} tuned - top 15 grouped features",
                     xlabel="Training-derived impurity importance")
        figure.tight_layout()
        figure.savefig(destination / "01_grouped_feature_importance.png", dpi=300, bbox_inches="tight")
        plt.close(figure)
    payload = {
        "method": "GradientBoostingRegressor.feature_importances_",
        "sources": sources,
        "notes": ["Training-derived impurity reduction; not a causal or permutation importance estimate.",
                  "One-hot station/wd columns are summed to their original variable; wd_missing stays separate.",
                  "No fit, predict, raw data, validation CSV, or test data access.",
                  "Recorded preprocessing versions are preserved; no equivalence to a newer protocol is claimed."],
    }
    (destination / "importance_sources.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--output-dir", default="results/figures/gradient_boosting_common_importance_v1")
    args = parser.parse_args()
    print(generate_importance(args.artifacts_dir, args.output_dir))


if __name__ == "__main__":
    main()
