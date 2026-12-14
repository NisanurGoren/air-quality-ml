"""Hourly validation levels from archived predictions; no training or test reads."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from air_quality.models.xgboost import evaluation as shared_evaluation
from .validation_report import load_results

POLICIES = ("shared_upper_inclusive", "truncate_to_one_decimal")


def classify_frame(frame, class_policy):
    """Six-class metrics, keeping the existing evaluation policy explicit."""
    if class_policy not in POLICIES:
        raise ValueError("An explicit supported class policy is required.")
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("Nonempty DataFrame with unique columns required.")
    required = {"station", "timestamp", "y_true", "y_pred"}
    if not required.issubset(frame.columns):
        raise ValueError("Prediction columns are missing.")
    if not frame.station.map(lambda s: isinstance(s, str) and bool(s.strip())).all():
        raise ValueError("Invalid station key.")
    times = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, errors="raise"))
    if times.hasnans or times.tz is not None or not times.equals(times.floor("h")):
        raise ValueError("Expected timezone-naive hourly timestamps.")
    if pd.MultiIndex.from_arrays([frame.station, times]).has_duplicates:
        raise ValueError("Duplicate station/hour keys.")
    values = frame[["y_true", "y_pred"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Nonnegative finite targets and clipped predictions required.")
    result = shared_evaluation.evaluate_air_quality(
        values[:, 0], values[:, 1], class_policy=class_policy,
    )
    result["macro_precision"] = float(np.mean([v["precision"] for v in result["per_class"].values()]))
    result["macro_recall"] = float(np.mean([v["recall"] for v in result["per_class"].values()]))
    result["n_samples"] = len(frame)
    result["confusion_matrix"] = result["confusion_matrix"].tolist()
    return result


def generate_report(results_dir="results", output_dir=None, *, class_policy):
    """Reuse archived regression consistency checks and compare all validation rows."""
    if class_policy not in POLICIES:
        raise ValueError("Unsupported class policy.")
    destination = Path(output_dir or f"results/figures/gradient_boosting_hourly_levels_{class_policy}_v1")
    if destination.exists():
        raise FileExistsError("Output already exists; choose a new --output-dir.")
    comparison, predictions, hashes = load_results(results_dir)
    metrics = {s: classify_frame(predictions[s], class_policy) for s in ("S1", "S2")}
    rows, per_class = [], []
    for scenario in ("S1", "S2"):
        row = {"scenario": scenario, "run_id": f"gradient_boosting_{scenario}_common_tuned_v1",
               "split": "validation", "scale": "hourly", "class_policy": class_policy}
        row.update({key: metrics[scenario][key] for key in (
            "n_samples", "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "weighted_f1", "within_one_level_accuracy")})
        rows.append(row)
        for level, values in metrics[scenario]["per_class"].items():
            per_class.append({"scenario": scenario, "level": level, **values})
    evaluator_path = Path(shared_evaluation.__file__)
    payload = {
        "split": "validation", "scale": "hourly", "class_policy": class_policy,
        "policy_status": "Explicit analysis setting; not an assertion of team approval.",
        "class_order": list(range(6)), "confusion_rows": "observed", "confusion_columns": "predicted",
        "policy_implementation": "air_quality.models.xgboost.evaluation.pm25_to_levels",
        "evaluation_source_sha256": hashlib.sha256(evaluator_path.read_bytes()).hexdigest(),
        "source_sha256": hashes,
        "experiments": comparison.loc[comparison.model.eq("tuned"),
                                      ["scenario", "run_id", "data_version", "preprocessing_version"]].to_dict("records"),
        "metrics": metrics,
        "notes": ["All archived S1/S2 validation keys and targets match; no rows dropped.",
                  "Regression metrics were checked against archived metadata before classification.",
                  "No fit, model loading, Parquet, test data or 24-hour evaluation.",
                  "Hourly concentration levels are not official daily AQI.",
                  "Macro metrics include all six levels; undefined values use zero.",
                  "Accuracy values are fractions, not percentages. No 80-percent target claim is inferred.",
                  "Existing model/preprocessing versions are preserved; newer protocol equivalence is not claimed."],
    }
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for axis, scenario in zip(axes, ("S1", "S2")):
        matrix = np.array(metrics[scenario]["confusion_matrix"])
        image = axis.imshow(matrix, cmap="Blues")
        axis.set(xticks=range(6), yticks=range(6), xlabel="Predicted level", ylabel="Observed level",
                 title=f"{scenario} tuned - hourly validation")
        for i in range(6):
            for j in range(6):
                axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                          color="white" if matrix[i, j] > matrix.max() / 2 else "black", fontsize=8)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(f"Class policy: {class_policy}")
    figure.tight_layout()
    destination.mkdir(parents=True, exist_ok=False)
    try:
        figure.savefig(destination / "01_hourly_confusion_matrices.png", dpi=250, bbox_inches="tight")
    finally:
        plt.close(figure)
    pd.DataFrame(rows).to_csv(destination / "hourly_comparison.csv", index=False)
    pd.DataFrame(per_class).to_csv(destination / "hourly_per_class.csv", index=False)
    (destination / "hourly_metrics.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-policy", required=True, choices=POLICIES)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    print(generate_report(args.results_dir, args.output_dir, class_policy=args.class_policy))
    print("Validation only. No training; test files were not opened.")


if __name__ == "__main__":
    main()
