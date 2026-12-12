"""Kaydedilmiş modeller için doğrulama örnekleminde gruplu permütasyon önemi."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from .data_integration import load_split
from .feature_importance import importance_tables


def grouped_permutation(model, matrix, y, names, groups, *, n_repeats=5, random_state=42):
    """Dönüştürülmüş değişken gruplarını karıştırır; hiçbir fit çağırmaz.

    Aynı grubun tüm one-hot sütunlarına aynı satır permütasyonu uygulanır.
    Önem = karıştırılmış RMSE - örneklemin başlangıç RMSE'si.
    """
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, int) or n_repeats < 1:
        raise ValueError("n_repeats pozitif tamsayı olmalı.")
    values, actual = np.asarray(matrix, dtype=float), np.asarray(y, dtype=float)
    if (values.ndim != 2 or actual.ndim != 1 or len(actual) < 2
            or len(values) != len(actual) or values.shape[1] != len(names)
            or len(names) != len(set(names))):
        raise ValueError("Matris, hedef veya özellik boyutları uyuşmuyor.")
    if not np.isfinite(values).all() or not np.isfinite(actual).all():
        raise ValueError("Girdiler sonlu olmalı.")
    positions = [i for indices in groups.values() for i in indices]
    if sorted(positions) != list(range(values.shape[1])):
        raise ValueError("Gruplar bütün sütunları tam bir kez kapsamalı.")

    def rmse(data):
        predictions = np.clip(model.predict(pd.DataFrame(data, columns=names)), 0., None)
        return float(np.sqrt(mean_squared_error(actual, predictions)))

    baseline = rmse(values)
    rng = np.random.default_rng(random_state)
    permutations = [rng.permutation(len(actual)) for _ in range(n_repeats)]
    records = []
    for feature, indices in groups.items():
        deltas = []
        for permutation in permutations:
            changed = values.copy()
            changed[:, indices] = values[permutation][:, indices]
            deltas.append(rmse(changed) - baseline)
        record = {"feature": feature, "importance_mean_rmse_increase": float(np.mean(deltas)),
                  "importance_std": float(np.std(deltas, ddof=0)), "n_columns": len(indices)}
        record.update({f"repeat_{i + 1}": value for i, value in enumerate(deltas)})
        records.append(record)
    table = pd.DataFrame(records).sort_values(
        ["importance_mean_rmse_increase", "feature"], ascending=[False, True]
    ).reset_index(drop=True)
    return baseline, table


def generate_report(*, data_dir="artifacts/s1_s2_modeling/02_preprocessed_data",
                    artifacts_dir="artifacts",
                    output_dir="results/figures/gradient_boosting_common_permutation_v1",
                    sample_size=2000, n_repeats=5, random_state=42):
    """İki mevcut tuned pipeline ve yalnızca validation girdilerini kullanır."""
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 2:
        raise ValueError("sample_size en az 2 olmalı.")
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError("Rapor klasörü zaten var; yeni --output-dir kullanın.")
    tables, provenance, common_keys, common_y, sample = {}, {}, None, None, None
    reference_identity = None
    for scenario in ("S1", "S2"):
        run_id = f"gradient_boosting_{scenario}_common_tuned_v1"
        folder = Path(artifacts_dir) / run_id
        meta_path, model_path = folder / "metadata.json", folder / "pipeline.joblib"
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if (meta["run_id"] != run_id or meta["mode"] != "tune"
                or meta["scenario"] != scenario or meta["split"] != "validation"):
            raise ValueError("Beklenen tuned koşu değil.")
        identity = (meta["data_version"], meta["preprocessing_version"], meta["negative_prediction_policy"])
        if reference_identity is not None and identity != reference_identity:
            raise ValueError("S1/S2 protokol sürümleri uyuşmuyor.")
        reference_identity = identity
        X, y, keys, contract = load_split(data_dir, scenario, "validation")
        if contract["data_version"] != meta["data_version"] or list(X.columns) != meta["feature_order"]:
            raise ValueError("Model metadata ve girdi sözleşmesi uyuşmuyor.")
        filenames = ["tuning_contract_manifest.json", "split_manifest.csv", "keys_val.parquet",
                     "y_val.parquet", f"{scenario}_X_val_raw_pretransform.parquet"]
        hashes = {name: hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest() for name in filenames}
        if any(meta["input_sha256"].get(name) != digest for name, digest in hashes.items()):
            raise ValueError("Validation girdileri eğitim sırasında kaydedilen hashlerle uyuşmuyor.")
        if common_keys is None:
            common_keys, common_y = keys, y
            sample = np.sort(np.random.default_rng(random_state).choice(len(X), min(sample_size, len(X)), replace=False))
        else:
            pd.testing.assert_frame_equal(common_keys, keys)
            np.testing.assert_array_equal(common_y, y)
        pipeline = joblib.load(model_path)
        transformed_table, _ = importance_tables(pipeline, meta["feature_order"])
        preprocessor, model = pipeline.named_steps["preprocessing"], pipeline.named_steps["model"]
        matrix = preprocessor.transform(X.iloc[sample])
        names = list(preprocessor.feature_names_out_)
        if list(matrix.columns) != names:
            raise ValueError("Dönüştürülmüş özellik sırası uyuşmuyor.")
        mapping = transformed_table.set_index("feature")["source_feature"].to_dict()
        groups = {source: [i for i, name in enumerate(names) if mapping[name] == source]
                  for source in sorted(set(mapping.values()))}
        print(f"{scenario}: {len(sample)} validation rows, {len(groups)} groups x {n_repeats} repeats", flush=True)
        baseline, tables[scenario] = grouped_permutation(
            model, matrix, y[sample], names, groups, n_repeats=n_repeats, random_state=random_state
        )
        provenance[scenario] = {"run_id": run_id, "sample_baseline_rmse": baseline,
                                "data_version": identity[0], "preprocessing_version": identity[1],
                                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                                "metadata_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
                                "validation_input_sha256": hashes}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.mkdir(parents=True, exist_ok=False)
    with plt.rc_context({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2}):
        figure, axes = plt.subplots(1, 2, figsize=(13, 7))
        for axis, scenario in zip(axes, ("S1", "S2")):
            table = tables[scenario]
            table.to_csv(destination / f"{scenario}_grouped_permutation.csv", index=False)
            top = table.head(15).iloc[::-1]
            axis.barh(top.feature, top.importance_mean_rmse_increase, xerr=top.importance_std,
                      capsize=2, color="#537895" if scenario == "S1" else "#dd8452")
            axis.axvline(0., color="#333333", linewidth=0.8)
            axis.set(title=f"{scenario} tuned - validation permutation",
                     xlabel="RMSE increase (ug/m3), mean +/- std")
        figure.tight_layout()
        figure.savefig(destination / "01_grouped_permutation_importance.png", dpi=300, bbox_inches="tight")
        plt.close(figure)
    selected = common_keys.iloc[sample][["station", "datetime"]].copy()
    selected.insert(0, "validation_position", sample)
    selected.to_csv(destination / "sample_keys.csv", index=False)
    metadata = {"method": "grouped permutation after fitted preprocessing",
                "sample_size": len(sample), "n_repeats": n_repeats, "random_state": random_state,
                "split": "validation", "sources": provenance,
                "notes": ["No fit or test data access. Existing pipelines are unchanged.",
                          "Sample RMSE is not the full validation RMSE.",
                          "One-hot groups share a permutation; flags, lags and derived columns remain separate.",
                          "Correlated/time-dependent columns can form unrealistic combinations when shuffled.",
                          "This is marginal importance in transformed space, not causality or raw-input intervention.",
                          "Negative importance values are retained; std is repeat variability, not a confidence interval."]}
    (destination / "permutation_sources.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="artifacts/s1_s2_modeling/02_preprocessed_data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--output-dir", default="results/figures/gradient_boosting_common_permutation_v1")
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--n-repeats", type=int, default=5)
    args = parser.parse_args()
    print(generate_report(**vars(args)))


if __name__ == "__main__":
    main()
