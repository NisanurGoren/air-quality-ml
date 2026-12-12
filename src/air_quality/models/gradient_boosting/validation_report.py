"""Kaydedilmiş GB doğrulama çıktılarından eğitim yapmadan grafik üretir."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def run_name(scenario, mode):
    return f"gradient_boosting_{scenario}_common_{mode}_v1"


def load_results(results_dir):
    """Sabit dört validation koşusunu ve iki tuned CSV'sini doğrular."""
    root = Path(results_dir)
    records, predictions, hashes = [], {}, {}
    previous = None
    for scenario in ("S1", "S2"):
        baseline = None
        for mode in ("baseline", "tuned"):
            run_id = run_name(scenario, mode)
            path = root / "metrics" / f"{run_id}_validation.json"
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            if (payload["run_id"] != run_id or payload["scenario"] != scenario
                    or payload["split"] != "validation"
                    or payload["mode"] != ("tune" if mode == "tuned" else mode)):
                raise ValueError("Koşu/senaryo/split bilgisi uyuşmuyor.")
            identity = (payload["data_version"], payload["preprocessing_version"],
                        payload["negative_prediction_policy"], payload["n_samples"])
            if previous is not None and identity != previous:
                raise ValueError("Veri, ön işleme veya kapsam sürümü uyuşmuyor.")
            previous = identity
            if mode == "baseline":
                baseline = payload
            elif (baseline["input_sha256"] != payload["input_sha256"]
                  or baseline["feature_order"] != payload["feature_order"]):
                raise ValueError("Başlangıç/arama girdileri aynı değil.")
            metrics = {key: float(payload["metrics"][key]) for key in ("rmse", "mae", "mse", "r2")}
            if not np.isfinite(list(metrics.values())).all():
                raise ValueError("Sonlu olmayan metrik.")
            records.append({"scenario": scenario, "model": mode, "run_id": run_id,
                            "data_version": identity[0], "preprocessing_version": identity[1],
                            **metrics})
            if mode != "tuned":
                continue
            path = root / "predictions" / f"{run_id}_validation.csv"
            frame = pd.read_csv(path, keep_default_na=False)
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            required = ["station", "timestamp", "y_true", "y_pred"]
            if not all(c in frame for c in required):
                raise ValueError("Tahmin CSV sütunları eksik.")
            frame = frame[required].copy()
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
            if (len(frame) != payload["n_samples"] or len(frame) < 2
                    or frame["station"].astype(str).str.strip().eq("").any()
                    or frame["timestamp"].isna().any()
                    or frame.duplicated(["station", "timestamp"]).any()):
                raise ValueError("Eksik/tekrarlı anahtar veya hatalı satır sayısı.")
            values = frame[["y_true", "y_pred"]].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values[:, 1] < 0).any():
                raise ValueError("Geçersiz hedef/tahmin.")
            actual, predicted = values.T
            mse = mean_squared_error(actual, predicted)
            recomputed = {"mse": mse, "rmse": np.sqrt(mse),
                          "mae": mean_absolute_error(actual, predicted),
                          "r2": r2_score(actual, predicted)}
            if any(not np.isclose(metrics[k], v, rtol=1e-9, atol=1e-9) for k, v in recomputed.items()):
                raise ValueError("CSV tahminleri ile JSON metrikleri uyuşmuyor.")
            predictions[scenario] = frame.sort_values(["station", "timestamp"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(predictions["S1"][["station", "timestamp", "y_true"]],
                                  predictions["S2"][["station", "timestamp", "y_true"]])
    return pd.DataFrame(records), predictions, hashes


def generate_report(results_dir="results", output_dir="results/figures/gradient_boosting_common_validation_v1", station=None):
    """Yalnızca validation JSON/CSV okur; model, Parquet ve test açmaz."""
    comparison, predictions, hashes = load_results(results_dir)
    station = str(station) if station is not None else str(predictions["S1"].station.iloc[0])
    if station not in set(predictions["S1"].station.astype(str)):
        raise ValueError("Seçilen istasyon doğrulama verisinde yok.")
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError("Rapor klasörü zaten var; yeni --output-dir kullanın.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.mkdir(parents=True, exist_ok=False)
    comparison.to_csv(destination / "validation_comparison.csv", index=False)

    def save(figure, name):
        figure.tight_layout()
        figure.savefig(destination / name, dpi=300, bbox_inches="tight")
        plt.close(figure)

    with plt.rc_context({"axes.grid": True, "grid.alpha": 0.25, "font.size": 10}):
        figure, axes = plt.subplots(1, 3, figsize=(12, 4))
        for axis, metric in zip(axes, ("rmse", "mae", "r2")):
            for offset, mode, color in [(-0.18, "baseline", "#537895"), (0.18, "tuned", "#dd8452")]:
                values = comparison[comparison.model.eq(mode)].set_index("scenario").loc[["S1", "S2"], metric]
                bars = axis.bar(np.arange(2) + offset, values, width=0.35, label=mode, color=color)
                axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
            axis.set_xticks([0, 1], ["S1", "S2"])
            axis.set_title(f"Validation {metric.upper()}")
            axis.set_ylabel("PM2.5 (ug/m3)" if metric != "r2" else "R2")
            axis.margins(y=0.18)
        axes[0].legend()
        save(figure, "01_validation_comparison.png")

        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        for axis, scenario in zip(axes, ("S1", "S2")):
            frame = predictions[scenario]
            sample = frame.sample(n=min(5000, len(frame)), random_state=42)
            axis.scatter(sample.y_true, sample.y_pred, s=5, alpha=0.3, rasterized=True)
            upper = float(sample[["y_true", "y_pred"]].max().max())
            axis.plot([0, upper], [0, upper], color="#333333", linestyle="--")
            axis.set(xlabel="Observed PM2.5 (ug/m3)", ylabel="Predicted PM2.5 (ug/m3)",
                     title=f"{scenario} tuned - validation sample")
        save(figure, "02_observed_predicted.png")

        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        for axis, scenario in zip(axes, ("S1", "S2")):
            frame = predictions[scenario]
            errors = (frame.y_pred - frame.y_true).to_numpy(dtype=float)
            padding = max(0.5, float(np.ptp(errors)) * 0.01)
            edges = np.linspace(errors.min() - padding, errors.max() + padding, 81)
            axis.hist(errors, bins=edges, color="#537895")
            axis.axvline(0, color="#333333", linestyle="--")
            axis.set(xlabel="Prediction - observation (ug/m3)", ylabel="Rows",
                     title=f"{scenario} tuned - validation errors")
        save(figure, "03_error_distribution.png")

        figure, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        for axis, scenario in zip(axes, ("S1", "S2")):
            frame = predictions[scenario]
            subset = frame[frame.station.astype(str).eq(station)].set_index("timestamp")
            end = subset.index.max()
            subset = subset.loc[subset.index > end - pd.Timedelta(7, unit="D")]
            subset = subset.reindex(pd.date_range(subset.index.min(), end, freq="h"))
            axis.plot(subset.index, subset.y_true, label="Observed", linewidth=1)
            axis.plot(subset.index, subset.y_pred, label="Predicted", linewidth=1, alpha=0.8)
            axis.set(title=f"{scenario} tuned - {station}, last 7 validation days", ylabel="PM2.5 (ug/m3)")
            axis.legend()
        figure.autofmt_xdate()
        save(figure, "04_station_time_series.png")
    provenance = {"split": "validation", "station": station, "source_sha256": hashes,
                  "notes": ["No training or test data access.",
                            "Preprocessing version is retained; no equivalence to newer standards is claimed.",
                            "Class and 24-hour evaluation policies are not applied."]}
    (destination / "report_sources.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="results/figures/gradient_boosting_common_validation_v1")
    parser.add_argument("--station")
    args = parser.parse_args()
    print(generate_report(args.results_dir, args.output_dir, args.station))


if __name__ == "__main__":
    main()
