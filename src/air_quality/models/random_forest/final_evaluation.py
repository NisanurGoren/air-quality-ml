"""Seçilmiş RF modellerinin izole nihai değerlendirmesi."""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from . import inference
from ..xgboost.evaluation import evaluate_air_quality, evaluate_regression, pm25_to_levels
from ..xgboost.rolling_evaluation import evaluate_rolling_averages

CONFIG = Path("configs/random_forest_final_test.json")
APPROVED = "7b5bea26b579df8a9c567f9d8c94756502602712d8f9436138e6a746e3512587"
DATA = Path("artifacts/s1_s2_modeling/02_preprocessed_data")
OUT = Path("results/random_forest_final_test_v1")
FIG = OUT.parent / "figures" / OUT.name
ZIP = Path("artifacts/delivery/random_forest_final_test_predictions.zip")
SC = ("S1", "S2")
KEY = ["timestamp", "station"]
BASE = ["station", "timestamp", "y_true"]
POLICY = "shared_upper_inclusive"
HOURS = pd.date_range("2016-07-24 20:00", "2017-02-28 23:00", freq="h")
N = 61837
STATUS = dict(training_performed=False, refit_performed=False, tuning_performed=False,
              test_based_model_selection=False, coverage_scope="rf_only_not_team_intersection",
              team_common_coverage_status="pending", project_success_status="pending",
              hourly_accuracy_goal="pending", lr_rmse_goal="pending")
LABELS = ["S1 Baseline", "S2 Tuned"]
COLORS = ["#4C7899", "#D88955"]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f"SHA-256: {path}")
    return data


def protocol():
    config = json.loads(CONFIG.read_bytes())
    require(digest(json.dumps(config, sort_keys=True).encode()) == APPROVED, "Protokol")
    for s, trusted in inference._TRUSTED_MODELS.items():
        require(config["scenarios"][s] == dict(trusted, validation_rmse=config["scenarios"][s]["validation_rmse"]), s)
    return config


def manifest_hours(frame):
    dates = pd.DatetimeIndex(frame.datetime)
    require(dates.equals(pd.date_range(dates.min(), dates.max(), freq="h")), "Saat dizisi")
    require(frame.split.drop_duplicates().tolist() == ["train", "validation", "test"]
            and frame.split.map({"train": 0, "validation": 1, "test": 2}).is_monotonic_increasing,
            "Kronoloji")
    require(dates[frame.split == "test"].equals(HOURS), "Test dönemi")


def check(config):
    selection = inference._read_selection(Path.cwd())
    predictors, records = {}, {}
    common = {}
    for s, raw, transformed in zip(SC, (35, 73), (62, 100)):
        entry = config["scenarios"][s]
        chosen = selection["scenarios"][s]
        require(chosen["selected_run_id"] == entry["run_id"]
                and chosen["selected_rmse"] == entry["validation_rmse"], "Model seçimi")
        model = inference.load_predictor(s)
        predictors[s] = model
        m = json.loads(checked(Path("artifacts") / model.run_id / "metadata.json", entry["metadata_sha256"]))
        require(model.run_id == entry["run_id"] and len(model.required_features) == raw
                and m["transformed_feature_count"] == transformed
                and m["data_version"] == config["data_version"], s)
        records[s] = {k: m[k] for k in ("feature_order_sha256", "fold_preprocessor_sha256",
                                        "model_params", "cv", "train_rows", "versions", "git_commit")}
        records[s]["historical_timings"] = m["timings"]
        for split in ("train", "validation"):
            for name in ("tuning_contract_manifest.json", "split_manifest.csv"):
                sha = m["input_sha256"][split][name]
                require(common.setdefault(name, sha) == sha, name)
    contract, manifest = [checked(DATA / name, sha) for name, sha in common.items()]
    contract = json.loads(contract)
    require(contract["data_version"] == config["data_version"] and contract["row_counts"]["test"] == N,
            "Veri sürümü")
    manifest_hours(pd.read_csv(BytesIO(manifest), parse_dates=["datetime"]))
    for s, model in predictors.items():
        names = list(model.required_features)
        require(contract[s.lower()+"_pretransform_feature_order"] == names
                and contract[s.lower()+"_feature_order_sha256"] == inference.feature_order_hash(names)
                == records[s]["feature_order_sha256"], "Özellik sözleşmesi")
        validation(config["scenarios"][s])
    return predictors, dict(models=records, manifest_sha256=common)


def ordered(frame):
    return frame.sort_values(KEY).reset_index(drop=True)


def validate(frame, count, test=True):
    t = frame.timestamp
    require(len(frame) == count and not frame[BASE].isna().any().any()
            and frame.station.str.strip().ne("").all() and not frame.duplicated(KEY).any()
            and t.dt.tz is None and t.eq(t.dt.floor("h")).all()
            and np.isfinite(frame.y_true).all() and frame.y_true.ge(0).all(), "Anahtar veya hedef")
    if test:
        require(t.isin(HOURS).all() and frame.station.nunique() == 12, "Test kapsamı")


def align(tables, predictors):
    k = tables["keys_test.parquet"]
    ctx = tables["S2_full_context_test_pretransform.parquet"]
    y = tables["y_test.parquet"]
    require(all(len(f) == N for f in tables.values()) and list(y) == ["PM2.5"]
            and list(k) == ["row_idx", "station", "datetime", "split", "time_group"]
            and np.array_equal(k.row_idx, np.arange(N)) and k.split.eq("test").fillna(False).all()
            and k.time_group.eq(k.datetime.dt.strftime("%Y-%m-%d %H:%M:%S")).fillna(False).all(),
            "Test şeması")
    pd.testing.assert_frame_equal(k[["station", "datetime"]], ctx[["station", "datetime"]], check_exact=True)
    require(np.array_equal(ctx["PM2.5"], y["PM2.5"]) and ctx.target_observed.eq(1).fillna(False).all(), "Context")
    base = k.rename(columns={"datetime": "timestamp"}).assign(y_true=y["PM2.5"].to_numpy())
    validate(base, N)
    order = ordered(base).row_idx.to_numpy()
    features = {}
    for s, model in predictors.items():
        x = tables[f"{s}_X_test_raw_pretransform.parquet"]
        names = list(model.required_features)
        require(list(x) == names and not {"PM2.5", "target_observed", "quality_flags"}.intersection(names)
                and not np.isinf(x.select_dtypes("number").to_numpy(dtype=float, na_value=np.nan)).any(), s)
        pd.testing.assert_frame_equal(x, ctx[names], check_exact=True)
        features[s] = x.iloc[order].reset_index(drop=True)
    return ordered(base)[BASE], features


def load_test(hashes, predictors):
    require(len(hashes) == 5 and set(predictors) == set(SC), "Eksik kaynak")
    blobs = {name: checked(DATA / name, sha) for name, sha in hashes.items()}
    return align({name: pd.read_parquet(BytesIO(b)) for name, b in blobs.items()}, predictors)


def read_csv(path):
    return pd.read_csv(path, parse_dates=["timestamp"], float_precision="round_trip")


def validation(entry):
    path = Path("results/predictions") / (entry["run_id"] + "_validation.csv")
    f = read_csv(BytesIO(checked(path, entry["validation_csv_sha256"])))
    validate(f, 61823, False)
    require(f.timestamp.max() < HOURS[0], "Validation")
    f["y_pred"] = np.clip(f.y_pred, 0., None)
    require(np.isclose(evaluate_regression(f.y_true, f.y_pred)["rmse"], entry["validation_rmse"],
                       rtol=1e-12), "Validation RMSE")
    return ordered(f)


def scores(y, p):
    q = evaluate_air_quality(y, p, class_policy=POLICY)
    cm = q["confusion_matrix"]
    for axis, v in enumerate((p, y)):
        levels = pm25_to_levels(v, class_policy=POLICY)
        np.testing.assert_array_equal(levels, np.searchsorted([9., 35.4, 55.4, 125.4, 225.4], v))
        np.testing.assert_array_equal(cm.sum(axis=axis), np.bincount(levels, minlength=6))
    np.testing.assert_array_equal(cm.sum(axis=1), [q["per_class"][i]["support"] for i in range(6)])
    q["confusion_matrix"] = cm.tolist()
    return dict(n_samples=len(y), **evaluate_regression(y, p), **q)


def windows(f, split):
    w = evaluate_rolling_averages(f, f.y_true, f.y_pred, time_column="timestamp",
                                  split=split, min_periods=18, prediction_policy="clip_zero",
                                  class_policy=POLICY).windows
    return ordered(w.rename(columns={"datetime": "timestamp"}))


def reference(f, w):
    # Eksik saatleri açıkça ekleyerek bağımsız takvim hesabı yap.
    for station, part in f.groupby("station"):
        grid = part.set_index("timestamp")[["y_true", "y_pred"]].asfreq("h")
        actual = w[w.station == station].set_index("timestamp")
        index = part.timestamp
        pd.testing.assert_index_equal(actual.index, pd.DatetimeIndex(index))
        counts = grid.y_true.rolling(24, min_periods=1).count().loc[index]
        np.testing.assert_array_equal(actual.n_paired_hours, counts)
        np.testing.assert_array_equal(actual.is_valid, counts >= 18)
        np.testing.assert_allclose(actual[["y_true_24h", "y_pred_24h"]],
                                   grid.rolling(24, min_periods=18).mean().loc[index],
                                   equal_nan=True, atol=1e-10, rtol=1e-12)


def summary(f, w):
    good = w[w.is_valid]
    return {"hourly": scores(f.y_true, f.y_pred),
            "rolling": scores(good.y_true_24h, good.y_pred_24h),
            "coverage": dict(total_anchor_hours=len(w), valid_windows=len(good),
                             invalid_windows=len(w)-len(good), coverage_ratio=len(good)/len(w))}


def groups(f, hourly):
    rows = []
    for name, key in (("station", f.station), ("hour", f.timestamp.dt.hour),
                      ("month", f.timestamp.dt.strftime("%Y-%m"))):
        for value, part in f.groupby(key):
            rows.append(dict(group=name, value=str(value), n_samples=len(part),
                             mean_error=(part.y_pred-part.y_true).mean(),
                             **evaluate_regression(part.y_true, part.y_pred)))
    result = pd.DataFrame(rows)
    for _, part in result.groupby("group"):
        require(part.n_samples.sum() == len(f), "Grup sayısı")
        for k in ("mae", "mse"):
            np.testing.assert_allclose(np.average(part[k], weights=part.n_samples), hourly[k], rtol=1e-12)
    return result


def comparison(metrics):
    rows = []
    for s, record in metrics.items():
        for scale in ("hourly", "rolling"):
            v, t = [record[k][scale] for k in ("validation", "test")]
            row = dict(scenario=s, scale=scale, rmse_delta=t["rmse"]-v["rmse"],
                       rmse_change_pct=100*(t["rmse"]/v["rmse"]-1),
                       accuracy_delta_pp=100*(t["accuracy"]-v["accuracy"]))
            for split, values in (("validation", v), ("test", t)):
                row.update({split+"_"+k: a for k, a in values.items() if np.isscalar(a)})
            rows.append(row)
    return pd.DataFrame(rows)

PLOTS = ("validation_test_rmse", "validation_test_accuracy", "hourly_confusion_matrices",
         "rolling_confusion_matrices", "class_scores", "station_errors", "actual_vs_predicted",
         "residual_distribution", "test_time_series")
UNIT = "PM₂.₅ (µg/m³)"


def plots(directory, frames, metrics, errors):
    import matplotlib.pyplot as plt
    import matplotlib.dates as dates

    def panels():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained", sharey=True)
        for ax, title in zip(axes, LABELS):
            ax.set_title(title)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.18)
        return fig, axes

    def save(fig, i):
        fig.savefig(directory / f"{i:02}_{PLOTS[i-1]}.png", dpi=300)
        plt.close(fig)

    for i, key in enumerate(("rmse", "accuracy"), 1):
        fig, axes = panels()
        for ax, scale, title in zip(axes, ("hourly", "rolling"), ("Saatlik", "24 saatlik ortalama")):
            ax.set_title(title)
            for j, split in enumerate(("validation", "test")):
                values = [metrics[s][split][scale][key]*(100 if i == 2 else 1) for s in SC]
                bars = ax.bar(np.arange(2)+.34*(j-.5), values, .32, color=COLORS, alpha=.52 if not j else 1,
                              hatch="//" if not j else None)
                ax.bar_label(bars, fmt="%.2f", padding=3)
            ax.set_xticks([0, 1], LABELS)
            if i == 2:
                ax.set_ylim(0, 102)
            else:
                ax.margins(y=.18)
        if i == 2:
            axes[0].axhline(80, color="#982f32", ls="--", lw=1)
        axes[0].set_ylabel("RMSE (µg/m³)" if i == 1 else "Seviye doğruluğu (%)")
        fig.suptitle("Taralı sütunlar validation, düz sütunlar test sonuçlarını gösterir")
        save(fig, i)

    for i, scale in enumerate(("hourly", "rolling"), 3):
        fig, axes = panels()
        mats = [np.array(metrics[s]["test"][scale]["confusion_matrix"]) for s in SC]
        top = np.max(mats)
        for ax, mat in zip(axes, mats):
            ax.grid(False)
            im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=top)
            for (r, c), n in np.ndenumerate(mat):
                ax.text(c, r, str(n), ha="center", va="center", color="white" if n > top*.5 else "black")
            ax.set_xlabel("Tahmin edilen seviye")
        axes[0].set_ylabel("Gerçek seviye")
        fig.colorbar(im, ax=axes, label="Gözlem sayısı")
        fig.suptitle("Saatlik" if i == 3 else "24 saatlik ortalama")
        save(fig, i)

    fig, axes = panels()
    for ax, s in zip(axes, SC):
        classes = metrics[s]["test"]["hourly"]["per_class"]
        for j, k in enumerate(("precision", "recall", "f1")):
            ax.bar(np.arange(6)+.26*(j-1), [classes[n][k] for n in range(6)], .25,
                   label=k.upper(), color=(COLORS+["#397b64"])[j])
        ax.set(xlabel="Saatlik seviye", ylim=(0, 1.17))
        ax.legend(ncol=3, fontsize=9)
    axes[0].set_ylabel("Skor")
    save(fig, 5)

    fig, axes = panels()
    for ax, key in zip(axes, ("rmse", "mae")):
        for j, s in enumerate(SC):
            g = errors[s].query("group == 'station'")
            ax.barh(np.arange(len(g))+.36*(j-.5), g[key], .35, color=COLORS[j], label=LABELS[j])
            ax.set_yticks(np.arange(len(g)), g.value)
        ax.set(title=key.upper(), xlabel="Hata (µg/m³)", xlim=(0, max(e.query("group == 'station'").rmse.max()
                                                                         for e in errors.values())*1.25))
    axes[1].legend(loc="lower right")
    save(fig, 6)

    top = max(f[["y_true", "y_pred"]].max().max() for f in frames.values())
    residuals = [f.y_pred-f.y_true for f in frames.values()]
    bins = np.histogram_bin_edges(np.concatenate(residuals), bins=120)
    for i in (7, 8, 9):
        fig, axes = panels()
        for j, s in enumerate(SC):
            ax, f, color = axes[j], frames[s], COLORS[j]
            if i == 7:
                ax.scatter(f.y_true, f.y_pred, s=3, alpha=.15, color=color, linewidths=0)
                ax.plot([0, top], [0, top], "--", color="#222222")
                ax.set(xlabel="Gerçek "+UNIT, xlim=(0, top), ylim=(0, top), aspect="equal")
                axes[0].set_ylabel("Tahmin "+UNIT)
            elif i == 8:
                ax.hist(residuals[j], bins=bins, color=color)
                ax.axvline(0, ls="--", color="black", lw=1)
                ax.set_xlabel("Tahmin − gerçek (µg/m³)")
                axes[0].set_ylabel("Gözlem sayısı")
            else:
                station = f.station.min()
                sample = f[f.station == station].set_index("timestamp").reindex(HOURS[:168])
                ax.plot(sample.index, sample.y_true, color="#292929", label="Gerçek")
                ax.plot(sample.index, sample.y_pred, color=color, label="Tahmin")
                ax.xaxis.set_major_formatter(dates.DateFormatter("%d.%m"))
                ax.set_xlabel(f"{station} · Temmuz 2016")
                axes[0].set_ylabel(UNIT)
                ax.legend()
        save(fig, i)


def info(path):
    return dict(sha256=inference._sha256(path), bytes=path.stat().st_size)


def inventory(directory, exclude):
    return {p.name: info(p) for p in directory.iterdir() if p.name != exclude}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")


def predict(model, x, base):
    start = perf_counter()
    batch = model.predict_batch(x)
    seconds = perf_counter()-start
    raw = batch.pm25_raw.to_numpy()
    require(len(raw) == len(base) and np.isfinite(raw).all(), "Tahmin")
    clipped = np.clip(raw, 0., None)
    np.testing.assert_array_equal(clipped, batch.pm25_clip_zero)
    return base.assign(y_pred_raw=raw), base.assign(y_pred=clipped), dict(
        prediction_seconds=seconds, seconds_per_observation=seconds/len(raw))


def report(out, config, verify=False):
    metrics, errors, frames = {}, {}, {}
    for s, entry in config["scenarios"].items():
        stem = entry["run_id"]+"_test"
        f = frames[s] = read_csv(out / (stem+".csv"))
        raw = read_csv(out / (stem+"_raw.csv"))
        require(list(f) == BASE+["y_pred"] and list(raw) == BASE+["y_pred_raw"], "CSV")
        validate(f, N)
        pd.testing.assert_frame_equal(f, ordered(f), check_exact=True)
        for other in (raw, frames["S1"]):
            pd.testing.assert_frame_equal(f[BASE], other[BASE], check_exact=True)
        require(np.isfinite(raw.y_pred_raw).all(), "Ham tahmin")
        np.testing.assert_array_equal(f.y_pred, np.clip(raw.y_pred_raw, 0., None))
        v = validation(entry)
        vw = windows(v, "validation")
        path = out / f"random_forest_{s}_test_24h.csv"
        if verify:
            w = read_csv(path)
            pd.testing.assert_frame_equal(w[KEY], f[KEY], check_exact=True)
            require(w.split.eq("test").all(), "Rolling split")
            reference(f, w)
            reference(v, vw)
        else:
            w = windows(f, "test")
            w.to_csv(path, index=False)
        if s == "S1":
            first = w.drop(columns="y_pred_24h")
        else:
            pd.testing.assert_frame_equal(first, w.drop(columns="y_pred_24h"), check_exact=True)
        metrics[s] = dict(validation=summary(v, vw), test=summary(f, w),
                          clipped_count=int((raw.y_pred_raw < 0).sum()))
        errors[s] = groups(f, metrics[s]["test"]["hourly"])
    compact = {"final_test_comparison.csv": comparison(metrics)}
    compact.update({f"random_forest_{s}_test_error_groups.csv": errors[s] for s in SC})
    for name, table in compact.items():
        if verify:
            saved = pd.read_csv(out/name, float_precision="round_trip")
            pd.testing.assert_frame_equal(saved, table, check_exact=True, check_dtype=False)
        else:
            table.to_csv(out/name, index=False)
    path = out/"final_test_metrics.json"
    payload = dict(**STATUS, scenarios=metrics)
    if verify:
        require(json.loads(path.read_bytes()) == json.loads(json.dumps(payload)), "Metrikler")
    else:
        write_json(path, payload)
    return frames, metrics, errors, [*compact, path.name]


def filenames(config):
    return [e["run_id"]+"_test.csv" for e in config["scenarios"].values()]


def verify_zip(out, archive, names):
    with ZipFile(archive) as z:
        require(z.namelist() == names, "ZIP")
        for name in names:
            require(z.read(name) == (out/name).read_bytes(), name)


def verify(config):
    src = json.loads((OUT/"final_test_sources.json").read_bytes())
    figs = json.loads((FIG/"figure_sources.json").read_bytes())
    require(src == {**src, **STATUS, "protocol": config, "config": info(CONFIG),
                    "selection": info(Path(inference._SELECTION_PATH)), "zip": info(ZIP),
                    "files": inventory(OUT, "final_test_sources.json")}, "Kaynak kaydı")
    require(figs == dict(src, figures=inventory(FIG, "figure_sources.json"),
                         sources=info(OUT/"final_test_sources.json")), "Grafik kaydı")
    require(sorted(p.name for p in FIG.glob("*.png")) ==
            [f"{i:02}_{k}.png" for i, k in enumerate(PLOTS, 1)], "PNG")
    verify_zip(OUT, ZIP, filenames(config))
    _, metrics, _, compact = report(OUT, config, True)
    for name in compact:
        require(info(FIG/name) == info(OUT/name), name)
    for s in SC:
        require(src["coverage"][s] == metrics[s]["test"]["coverage"], s)


def evaluate(config):
    for path in (OUT, FIG, ZIP):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    predictors, source = check(config)
    base, features = load_test(config["test_parquet_sha256"], predictors)
    with TemporaryDirectory(dir=OUT.parent) as work:
        out, fig, archive = [Path(work)/n for n in ("data", "fig", ZIP.name)]
        out.mkdir()
        fig.mkdir()
        for s, model in predictors.items():
            raw, frame, timing = predict(model, features[s], base)
            source["models"][s].update(timing)
            raw.to_csv(out/(model.run_id+"_test_raw.csv"), index=False)
            frame.to_csv(out/(model.run_id+"_test.csv"), index=False)
        frames, metrics, errors, compact = report(out, config)
        plots(fig, frames, metrics, errors)
        for name in compact:
            (fig/name).write_bytes((out/name).read_bytes())
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            for name in filenames(config):
                z.write(out/name, name)
        verify_zip(out, archive, filenames(config))
        source.update(STATUS, protocol=config, config=info(CONFIG), selection=info(Path(inference._SELECTION_PATH)),
                      python=platform.python_version(), versions={k: version(k) for k in
                      ("numpy", "pandas", "scikit-learn", "pyarrow", "joblib", "matplotlib", "scipy")},
                      coverage={s: metrics[s]["test"]["coverage"] for s in SC},
                      files=inventory(out, ""), zip=info(archive))
        write_json(out/"final_test_sources.json", source)
        write_json(fig/"figure_sources.json", dict(source, figures=inventory(fig, ""),
                                                   sources=info(out/"final_test_sources.json")))
        moved = []
        try:
            for path, dest in ((archive, ZIP), (fig, FIG), (out, OUT)):
                path.rename(dest)
                moved.append((path, dest))
        except OSError:
            for path, dest in reversed(moved):
                dest.rename(path)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["check", "evaluate", "verify"], default="check")
    mode = parser.parse_args(argv).mode
    {"check": check, "evaluate": evaluate, "verify": verify}[mode](protocol())
    print(mode, "OK")


if __name__ == "__main__":
    main()
