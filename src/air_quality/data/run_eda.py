"""Phase 3 descriptive EDA of the canonical air-quality observation layer."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from air_quality.data.audit_data import COLUMNS, MEASUREMENTS, ROOT, STATIONS, TARGET, UNITS, md_table


REPORTS = ROOT / "docs" / "preprocessing"
FIGURES = ROOT / "results" / "figures" / "preprocessing"
KEY = ["station", "datetime"]
HIGH = "pm25_high_iqr_candidate"
REVERSAL = "pm25_gt_pm10"
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
PM_UNIT = UNITS[TARGET]
PM_LABEL = f"PM2.5 ({PM_UNIT})"
BLUE = "#176788"
ORANGE = "#a95124"
NAVY = "#143347"
MUTED = "#4c6472"
GRID = "#dce5ea"
WEATHER_BINS = {
    "TEMP": ("Air temperature", [-np.inf, 0, 10, 20, 30, np.inf], ["<0", "0–<10", "10–<20", "20–<30", "≥30"]),
    "WSPM": ("Wind speed", [-np.inf, 1, 2, 3, 4, np.inf], ["<1", "1–<2", "2–<3", "3–<4", "≥4"]),
    "PRES": ("Pressure", [-np.inf, 995, 1005, 1015, 1025, np.inf], ["<995", "995–<1005", "1005–<1015", "1015–<1025", "≥1025"]),
    "DEWP": ("Dew point", [-np.inf, -10, 0, 10, 20, np.inf], ["<−10", "−10–<0", "0–<10", "10–<20", "≥20"]),
    "RAIN": ("Rainfall", [-np.inf, 0, 1, 5, np.inf], ["0", "(0, 1]", "(1, 5]", ">5"]),
}
CHARTS = {
    "distribution": "01_pm25_distribution.png",
    "stations": "02_pm25_by_station.png",
    "time": "03_daily_monthly_pm25.png",
    "seasons": "04_seasonal_yearly_pm25.png",
    "correlation": "05_measurement_correlations.png",
    "missing": "06_missingness_by_column_and_station.png",
    "high": "07_high_pm25_patterns.png",
    "consistency": "08_pm25_pm10_consistency.png",
    "weather": "09_pm25_and_meteorology.png",
}


def load_inputs():
    interim = ROOT / "data" / "interim"
    observations = pd.read_csv(
        interim / "observations.csv", usecols=[*COLUMNS, "datetime", "target_observed"],
        dtype={**dict.fromkeys(MEASUREMENTS, "float64"), "target_observed": "int8"},
        keep_default_na=False, na_values=["NA"],
    )
    quality = pd.read_csv(
        interim / "quality_flags.csv", usecols=[*KEY, HIGH, REVERSAL, "raw_missing_cell_count"],
        dtype={HIGH: "Int8", REVERSAL: "Int8", "raw_missing_cell_count": "int8"},
        keep_default_na=False, na_values=[""],
    )
    profile = json.loads((REPORTS / "data_profile.json").read_text(encoding="utf-8"))
    fence = profile["pm25_target"]["iqr_screen"]["upper_fence"]

    if not observations[KEY].equals(quality[KEY]) or observations.duplicated(KEY).any():
        raise ValueError("Observation and QA CSVs must have the same unique station/datetime keys in order")
    if len(observations) != profile["overall"]["rows"] or set(observations["station"]) != set(STATIONS):
        raise ValueError("Observation counts or station labels differ from the audited inputs")
    observations["datetime"] = pd.to_datetime(observations["datetime"], format="%Y-%m-%d %H:%M", errors="raise")
    missing_by_row = observations[list(COLUMNS)].isna().sum(axis=1)
    if not np.array_equal(missing_by_row, quality["raw_missing_cell_count"]):
        raise ValueError("Observation missingness differs from the QA metadata")

    target = observations[TARGET]
    observed = target.notna()
    paired = observed & observations["PM10"].notna()
    if not np.array_equal(observations["target_observed"], observed):
        raise ValueError("PM2.5 values do not match the target eligibility indicator")
    for field, eligible, evaluated in (
        (HIGH, observed, target.gt(fence)),
        (REVERSAL, paired, target.gt(observations["PM10"])),
    ):
        flag = quality[field]
        if not np.array_equal(flag.notna(), eligible) or not np.array_equal(flag[eligible], evaluated[eligible]):
            raise ValueError(f"{field} differs from the documented audit rule")

    return observations, quality, fence


def describe_measurements(observations):
    stats = observations[list(MEASUREMENTS)].describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]).T
    return stats.rename(columns={"25%": "q1", "50%": "median", "75%": "q3", "95%": "p95", "99%": "p99"})


def group_pm25(observations, quality):
    # Group labels are used only to aggregate descriptive outputs.
    reporting = pd.DataFrame({"pm25": observations[TARGET], "high": quality[HIGH], "reversal": quality[REVERSAL]})
    time = observations["datetime"].dt
    season = time.month.mod(12).floordiv(3).map(dict(enumerate(SEASONS)))
    keys = {
        "station": observations["station"],
        "day": time.normalize(),
        "month": time.to_period("M"),
        "season": season,
        "year": time.year,
    }
    tables = {
        group: reporting.groupby(key, sort=True).agg(
            total=("pm25", "size"), observed=("pm25", "count"), mean=("pm25", "mean"), median=("pm25", "median"),
            high_count=("high", "sum"), high_n=("high", "count"),
            reversal_count=("reversal", "sum"), paired=("reversal", "count"),
        )
        for group, key in keys.items()
    }
    tables["season"] = tables["season"].reindex(SEASONS)
    for table in tables.values():
        table["high_pct"] = table["high_count"].div(table["high_n"].replace(0, np.nan)).mul(100)
        table["reversal_pct"] = table["reversal_count"].div(table["paired"].replace(0, np.nan)).mul(100)
    return tables


def analyze_relationships(observations, quality):
    numerical = observations[list(MEASUREMENTS)]
    correlations = numerical.corr(method="pearson", min_periods=2)
    present = numerical.notna().to_numpy(dtype=np.int64)
    pair_counts = pd.DataFrame(present.T @ present, index=MEASUREMENTS, columns=MEASUREMENTS)
    weather = {}
    for column, (_name, edges, labels) in WEATHER_BINS.items():
        bins = pd.cut(observations[column], edges, labels=labels, right=column == "RAIN")
        groups = observations[TARGET].groupby(bins, observed=False)
        table = groups.agg(total="size", observed="count", median="median")
        table[["q1", "q3"]] = groups.quantile([0.25, 0.75]).unstack().to_numpy()
        weather[column] = table

    flagged = quality[REVERSAL].eq(1).to_numpy(dtype=bool, na_value=False)
    paired = quality[REVERSAL].notna()
    differences = (observations.loc[flagged, TARGET] - observations.loc[flagged, "PM10"])
    return correlations, pair_counts, weather, {
        "paired": int(paired.sum()),
        "flagged": int(flagged.sum()),
        "overlap": int((quality[HIGH].eq(1) & quality[REVERSAL].eq(1)).sum()),
        "median_gap": differences.median(),
        "p95_gap": differences.quantile(0.95),
        "max_gap": differences.max(),
        "within_5": int(differences.le(5).sum()),
    }


def percentage(count, total):
    return 100 * count / total if total else np.nan


def missing_tables(observations):
    mask = observations[list(COLUMNS)].isna()
    counts = mask.sum().sort_values(ascending=False, kind="stable")
    station_counts = mask.groupby(observations["station"], sort=True).sum().reindex(columns=counts.index)
    station_rows = observations["station"].value_counts(sort=False).reindex(station_counts.index)
    return counts, station_counts, station_rows


def write_summary(observations, stats, groups, correlations, pairs, weather, consistency, missing):
    rows = []
    total = len(observations)

    def record(section, group, variable, n_used, n_total, metrics):
        rows.extend((section, group, variable, metric, value, unit, n_used, n_total)
                    for metric, (value, unit) in metrics.items())

    record("overview", "all", TARGET, int(stats.loc[TARGET, "count"]), total, {
        "station_count": (len(STATIONS), "stations"), "station_hour_count": (total, "rows"),
        "observed_count": (stats.loc[TARGET, "count"], "rows"),
        "missing_count": (total - stats.loc[TARGET, "count"], "rows"),
        "rows_with_any_source_missing": (observations[list(COLUMNS)].isna().any(axis=1).sum(), "rows"),
    })
    for variable, metrics in stats.iterrows():
        record("descriptive", "all", variable, int(metrics["count"]), total, {
            name: (value, "rows" if name == "count" else UNITS[variable]) for name, value in metrics.items()
        })

    for kind, table in groups.items():
        for key, entry in table.iterrows():
            label = key.date().isoformat() if kind == "day" else str(key)
            n_observed, n_total = int(entry["observed"]), int(entry["total"])
            record(f"pm25_{kind}", label, TARGET, n_observed, n_total, {
                "mean": (entry["mean"], PM_UNIT), "median": (entry["median"], PM_UNIT),
                "missing_count": (n_total - n_observed, "rows"),
            })
            record(f"qa_high_{kind}", label, TARGET, int(entry["high_n"]), n_total, {
                "flag_count": (entry["high_count"], "rows"), "flag_rate": (entry["high_pct"], "%"),
            })
            if kind != "day":
                record(f"qa_consistency_{kind}", label, "PM2.5 > PM10", int(entry["paired"]), n_total, {
                    "flag_count": (entry["reversal_count"], "rows"), "flag_rate": (entry["reversal_pct"], "%"),
                })

    for i, left in enumerate(MEASUREMENTS):
        for right in MEASUREMENTS[i:]:
            record("pairwise_pearson", left, right, int(pairs.loc[left, right]), total, {
                "pearson_r": (correlations.loc[left, right], "dimensionless"),
            })
    counts, station_counts, station_rows = missing
    for station, count_by_col, denominator in [("all", counts, total), *(
        (station, row, int(station_rows.loc[station])) for station, row in station_counts.iterrows()
    )]:
        for col, count in count_by_col.items():
            record("missingness", station, col, int(denominator - count), denominator, {
                "missing_count": (count, "cells"), "missing_rate": (percentage(count, denominator), "%"),
            })

    record("qa_consistency", "all", "PM2.5 > PM10", consistency["paired"], total, {
        "flag_count": (consistency["flagged"], "rows"),
        "flag_rate": (percentage(consistency["flagged"], consistency["paired"]), "%"),
        "high_flag_overlap_count": (consistency["overlap"], "rows"),
    })
    record("qa_consistency", "flagged_only", "PM2.5 minus PM10", consistency["flagged"], consistency["paired"], {
        "median_positive_gap": (consistency["median_gap"], PM_UNIT), "p95_positive_gap": (consistency["p95_gap"], PM_UNIT),
        "max_positive_gap": (consistency["max_gap"], PM_UNIT), "positive_gaps_at_most_5": (consistency["within_5"], "rows"),
    })
    for column, table in weather.items():
        for label, entry in table.iterrows():
            record("meteorology_bins", label, column, int(entry["observed"]), int(entry["total"]), {
                field: (entry[field], PM_UNIT) for field in ("median", "q1", "q3")
            })

    columns = ["section", "group", "variable", "statistic", "value", "unit", "n_used", "n_total"]
    pd.DataFrame.from_records(rows, columns=columns).to_csv(REPORTS / "eda_summary.csv", index=False, float_format="%.10g")


def figure_style():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "axes.edgecolor": "#90a6b2",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": NAVY,
        "axes.labelcolor": NAVY, "font.size": 11, "text.color": NAVY, "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": GRID, "axes.axisbelow": True, "figure.dpi": 120, "savefig.dpi": 155,
    })


def save_chart(fig, name):
    fig.savefig(FIGURES / CHARTS[name], facecolor="white")
    plt.close(fig)


def pm_boxplot(ax, series, labels):
    ax.boxplot(
        series, orientation="horizontal", tick_labels=labels, patch_artist=True, widths=0.56,
        medianprops={"color": NAVY, "linewidth": 1.8}, boxprops={"facecolor": "#b6d9e6", "edgecolor": BLUE},
        whiskerprops={"color": BLUE}, capprops={"color": BLUE},
        flierprops={"marker": ".", "markerfacecolor": BLUE, "markeredgecolor": "none", "markersize": 2.5, "alpha": 0.20},
    )
    ax.set(xlabel=PM_LABEL, xlim=(0, max(values.max() for values in series) * 1.025))
    ax.grid(axis="x")


def plot_distribution(observations, stats, fence):
    values = observations[TARGET].dropna().to_numpy()
    upper_edge = int(np.ceil(values.max() / 20)) * 20
    fig, (hist, box) = plt.subplots(1, 2, figsize=(13.3, 4.5), layout="constrained", width_ratios=[1.25, 1])
    fig.suptitle("Distribution of observed hourly PM2.5", fontsize=18, fontweight="bold")
    hist.hist(values, bins=np.arange(0, upper_edge + 20, 20), log=True, color=BLUE, edgecolor="white", linewidth=0.5)
    hist.axvline(stats.loc[TARGET, "median"], color=NAVY, linewidth=1.5, label="Median")
    hist.axvline(fence, color=ORANGE, linestyle="--", linewidth=1.6, label="Audit upper fence")
    hist.set(title="Histogram · 20 µg/m³ bins", xlabel=PM_LABEL, ylabel="Observed readings (log scale)", xlim=(0, upper_edge * 1.025))
    hist.grid(axis="y")
    hist.legend(frameon=False)
    pm_boxplot(box, [values], ["All stations"])
    box.axvline(fence, color=ORANGE, linestyle="--", linewidth=1.4)
    box.set_title("Boxplot · all observed readings")
    save_chart(fig, "distribution")


def plot_stations(observations, stations):
    names = stations.sort_values(["median", "mean"]).index.tolist()
    grouped = observations[TARGET].groupby(observations["station"], sort=False)
    ordered = [grouped.get_group(name).dropna().to_numpy() for name in names]
    fig, ax = plt.subplots(figsize=(11.3, 6.4), layout="constrained")
    fig.suptitle("Hourly PM2.5 distributions by station", fontsize=18, fontweight="bold")
    pm_boxplot(ax, ordered, names)
    ax.scatter(stations.loc[names, "mean"], np.arange(1, len(names) + 1), s=29, color=ORANGE, label="Mean", zorder=4)
    ax.set_ylabel("Monitoring station")
    ax.legend(frameon=False, loc="lower right")
    save_chart(fig, "stations")


def format_time_axis(ax, monthly_dates):
    ticks = monthly_dates[::6]
    if ticks[-1] != monthly_dates[-1]:
        ticks = ticks.append(monthly_dates[-1:])
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", rotation=25)


def plot_time(groups):
    fig, axes = plt.subplots(2, 1, figsize=(13.3, 7.5), sharex=True, layout="constrained", height_ratios=[1.35, 1])
    fig.suptitle("Daily and monthly PM2.5 across all stations", fontsize=18, fontweight="bold")
    daily, monthly = groups["day"], groups["month"]
    monthly_dates = monthly.index.to_timestamp()
    axes[0].plot(daily.index, daily["mean"], color=BLUE, linewidth=0.85)
    axes[1].plot(monthly_dates, monthly["mean"], color=BLUE, linewidth=1.75, marker="o", markersize=2.8)
    for ax, title in zip(axes, ["Daily mean", "Calendar-month mean"]):
        ax.set(title=title, ylabel=f"Mean ({PM_UNIT})", ylim=(0, None))
        ax.grid(axis="y")
    format_time_axis(axes[1], monthly_dates)
    pad = pd.Timedelta(days=10)
    axes[1].set(xlabel="Recorded date", xlim=(daily.index.min() - pad, daily.index.max() + pad))
    save_chart(fig, "time")


def plot_seasons_and_years(groups):
    fig, (season, year) = plt.subplots(1, 2, figsize=(12.8, 4.9), layout="constrained")
    fig.suptitle("Seasonal and calendar-year PM2.5", fontsize=18, fontweight="bold")
    seasonal, yearly = groups["season"], groups["year"]
    ymax = max(seasonal["mean"].max(), yearly["mean"].max()) * 1.22
    for ax, table, title in [(season, seasonal, "Meteorological season"), (year, yearly, "Calendar year")]:
        x = np.arange(len(table))
        labels = [str(label) for label in table.index]
        partial = np.zeros(len(table), dtype=bool)
        if ax is year:
            expected_days = pd.to_datetime([f"{label}-12-31" for label in labels]).day_of_year
            partial = table["total"].to_numpy() < expected_days * 24 * len(STATIONS)
            labels = [f"{label}\npartial" if edge else label for label, edge in zip(labels, partial)]
        mean_bars = ax.bar(x - 0.18, table["mean"], width=0.36, color=BLUE, label="Mean")
        median_bars = ax.bar(x + 0.18, table["median"], width=0.36, color="#d5966e", label="Median")
        for index in np.flatnonzero(partial):
            for bars in (mean_bars, median_bars):
                bars[index].set_alpha(0.45)
                bars[index].set_hatch("//")
        ax.set(title=title, ylabel=PM_LABEL, ylim=(0, ymax))
        ax.set_xticks(x, labels)
        ax.grid(axis="y")
    season.legend(frameon=False, ncols=2, loc="upper right")
    save_chart(fig, "seasons")


def plot_correlations(correlations):
    labels = correlations.columns
    values = correlations.to_numpy()
    fig, ax = plt.subplots(figsize=(10.2, 8.5), layout="constrained")
    fig.suptitle("Pearson correlations of air-quality and weather measurements", fontsize=16, fontweight="bold")
    image = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title("Each cell uses observed pairs for its two measurements", fontsize=11, fontweight="normal", pad=10)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(value) > 0.59 else NAVY)
    fig.colorbar(image, ax=ax, shrink=0.79, label="Pearson r (dimensionless)")
    save_chart(fig, "correlation")


def plot_missingness(missing, total):
    counts, station_counts, station_rows = missing
    overall = counts.div(total).mul(100)
    rates = station_counts.div(station_rows, axis=0).mul(100)
    fig, (bar, heat) = plt.subplots(2, 1, figsize=(15.7, 8.3), layout="constrained", height_ratios=[1, 3.25])
    fig.suptitle("Missing values in the original observation fields", fontsize=18, fontweight="bold")
    x = np.arange(len(overall))
    bar.bar(x, overall, color=BLUE, width=0.72)
    bar.set(title="Overall missingness", ylabel="Missing (%)", ylim=(0, overall.max() * 1.28), xlim=(-0.5, len(overall)-0.5))
    bar.set_xticks(x, overall.index, fontsize=8.5)
    bar.grid(axis="y")
    for index, value in enumerate(overall):
        if value > 0:
            bar.annotate(f"{value:.2f}", (index, value), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    vmax = rates.to_numpy().max()
    image = heat.imshow(rates, aspect="auto", cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
    heat.set_title("Missing percentage within each station")
    heat.set_xticks(x, rates.columns, rotation=35, ha="right")
    heat.set_yticks(np.arange(len(rates)), rates.index)
    values = rates.to_numpy()
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        heat.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                  color="white" if value > vmax * 0.56 else NAVY)
    fig.colorbar(image, ax=[bar, heat], shrink=0.79, label="Missing values (%)")
    save_chart(fig, "missing")


def station_rate_bars(ax, table, column, title, label):
    rates = table[column].sort_values()
    ax.barh(rates.index, rates, color=BLUE, height=0.66)
    ax.set(xlabel=label, title=title, xlim=(0, rates.max() * 1.24))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.grid(axis="x")
    for index, rate in enumerate(rates):
        ax.annotate(f"{rate:.2f}%", (rate, index), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)


def plot_high_patterns(groups, fence):
    fig, (stations, months) = plt.subplots(1, 2, figsize=(14.3, 5.8), layout="constrained", width_ratios=[1, 1.6])
    fig.suptitle(f"High PM2.5 readings above {fence:g} {PM_UNIT}", fontsize=18, fontweight="bold")
    station_rate_bars(stations, groups["station"], "high_pct", "Rate by station", "Share of observed PM2.5")
    monthly = groups["month"]
    date = monthly.index.to_timestamp()
    months.plot(date, monthly["high_pct"], marker="o", markersize=3.2, linewidth=1.6, color=ORANGE)
    months.set(title="Rate by calendar month", ylabel="Share of observed PM2.5", xlabel="Recorded month", ylim=(0, None))
    months.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    months.grid(axis="y")
    format_time_axis(months, date)
    pad = pd.Timedelta(days=15)
    months.set_xlim(date.min() - pad, date.max() + pad)
    save_chart(fig, "high")


def plot_consistency(observations, quality, station_table):
    paired = quality[REVERSAL].notna()
    pm10 = observations.loc[paired, "PM10"].to_numpy()
    pm25 = observations.loc[paired, TARGET].to_numpy()
    high = np.ceil(max(pm10.max(), pm25.max()) / 100) * 100
    fig, (scatter, stations) = plt.subplots(1, 2, figsize=(13.6, 5.9), layout="constrained", width_ratios=[1.24, 1])
    fig.suptitle("PM2.5 and PM10 consistency across observed pairs", fontsize=18, fontweight="bold")
    image = scatter.hexbin(pm10, pm25, gridsize=55, bins="log", mincnt=1, cmap="cividis", extent=(0, high, 0, high), linewidths=0)
    scatter.plot([0, high], [0, high], color=ORANGE, linestyle="--", linewidth=1.4, label="Equal concentrations")
    scatter.set(title="All paired measurements", xlabel=f"PM10 ({UNITS['PM10']})", ylabel=PM_LABEL,
                xlim=(0, high * 1.02), ylim=(0, high * 1.02))
    scatter.set_aspect("equal", adjustable="box")
    scatter.legend(frameon=False, loc="upper left")
    fig.colorbar(image, ax=scatter, shrink=0.84, label="Paired readings per hexagon (log scale)")
    station_rate_bars(stations, station_table, "reversal_pct", "PM2.5 > PM10 by station", "Share of observed pairs")
    save_chart(fig, "consistency")


def plot_weather(weather):
    fig = plt.figure(figsize=(14.0, 7.2), layout="constrained")
    grid = fig.add_gridspec(2, 6)
    positions = [grid[0, :2], grid[0, 2:4], grid[0, 4:], grid[1, :3], grid[1, 3:]]
    fig.suptitle("PM2.5 across observed weather conditions", fontsize=18, fontweight="bold")
    ymax = max(table["q3"].max() for table in weather.values()) * 1.12
    for (column, table), position in zip(weather.items(), positions):
        ax = fig.add_subplot(position)
        name, *_ = WEATHER_BINS[column]
        x = np.arange(len(table))
        median = table["median"].to_numpy()
        iqr = [median - table["q1"].to_numpy(), table["q3"].to_numpy() - median]
        ax.errorbar(x, median, yerr=iqr, marker="o", color=BLUE, ecolor="#7faab9", capsize=4.5, linestyle="none", linewidth=1.65)
        ax.set_xticks(x, table.index, fontsize=9)
        ax.set(title=name, xlabel=f"{name} ({UNITS[column]})", ylabel=PM_LABEL, ylim=(0, ymax))
        ax.grid(axis="y")
    save_chart(fig, "weather")


def chart_link(name, alt):
    return f"![{alt}](../../results/figures/preprocessing/{CHARTS[name]})"


def write_report(observations, stats, groups, correlations, pairs, weather, consistency, missing, fence):
    target = stats.loc[TARGET]
    n = len(observations)
    observed = int(target["count"])
    start, end = observations["datetime"].min(), observations["datetime"].max()
    peak = observations.loc[observations[TARGET].idxmax()]
    stations = groups["station"].sort_values("mean", ascending=False)
    top, bottom = stations.iloc[0], stations.iloc[-1]
    daily, monthly, seasonal, yearly = (groups[key] for key in ("day", "month", "season", "year"))
    max_day, max_month = daily["mean"].idxmax(), monthly["mean"].idxmax()
    day_peak, month_peak = daily.loc[max_day], monthly.loc[max_month]
    highest_season, lowest_season = seasonal["mean"].idxmax(), seasonal["mean"].idxmin()
    corr = correlations.loc[TARGET].drop(TARGET)
    corr_top, corr_bottom = corr.idxmax(), corr.idxmin()
    counts, missing_station, station_rows = missing
    missing_station_rate = missing_station.div(station_rows, axis=0).mul(100)
    worst_station, worst_column = missing_station_rate.stack().idxmax()
    target_missing = missing_station_rate[TARGET]
    total_missing = int(counts.sum())
    high_count = int(monthly["high_count"].sum())
    high_month = monthly["high_pct"].idxmax()
    high_season = seasonal["high_pct"].idxmax()
    high_station, low_station = stations["high_pct"].idxmax(), stations["high_pct"].idxmin()
    max_reversal_station = stations["reversal_pct"].idxmax()
    temp, wind, pressure, dew, rain = (weather[col] for col in ("TEMP", "WSPM", "PRES", "DEWP", "RAIN"))

    yearly_rows = []
    full_year_means = []
    for year, entry in yearly.iterrows():
        covered_days = int(entry["total"]) // (len(STATIONS) * 24)
        full_year = covered_days == pd.Timestamp(year=int(year), month=12, day=31).day_of_year
        if full_year:
            full_year_means.append(f"{entry['mean']:.2f} in {year}")
        yearly_rows.append((year, f"{covered_days:,}", "Full" if full_year else "Partial", f"{int(entry['observed']):,}",
                            f"{entry['mean']:.2f}", f"{entry['median']:.2f}"))

    sections = [
        "# Phase 3. Exploratory data analysis",
        "**BLM4143 Artificial Intelligence** · Air Quality Level Prediction Using PM2.5 Estimation",
        f"The observation layer contains **{n:,} station-hours** from **{len(stations)} stations** between "
        f"**{start:%Y-%m-%d %H:%M}** and **{end:%Y-%m-%d %H:%M}**, using the recorded timestamps. "
        f"**{observed:,} ({percentage(observed, n):.2f}%)** have observed PM2.5 and **{n-observed:,} "
        f"({percentage(n-observed, n):.2f}%)** have missing PM2.5. The QA sidecar matched all observation keys one-to-one.",
        "Inputs were [observations.csv](../../data/interim/observations.csv) and [quality_flags.csv](../../data/interim/quality_flags.csv). "
        "Definitions and prior checks come from the [Phase 1 audit](01_data_audit.md), [Phase 2A decision plan](02_cleaning_decision_plan.md), "
        "and [observation layer validation](03_observation_layer_validation.md).",
        "## Descriptive statistics",
        "Statistics use all observed values for each of the 11 original numerical measurements. The standard deviation "
        "is the sample standard deviation. Quantiles use linear interpolation. The observed count varies by measurement.",
        md_table(["Measurement", "Unit", "Observed", "Mean", "SD", "Min", "Median", "P95", "Max"], [
            (column, UNITS[column], f"{int(row['count']):,}", *(f"{row[col]:,.2f}" for col in ("mean", "std", "min", "median", "p95", "max")))
            for column, row in stats.iterrows()
        ]),
        "## PM2.5 distribution",
        f"Hourly PM2.5 is right-skewed. The mean is **{target['mean']:.2f} {PM_UNIT}** and the median is **{target['median']:g} {PM_UNIT}**. "
        f"The middle half lies between **{target['q1']:g} and {target['q3']:g} {PM_UNIT}**. The 95th and 99th percentiles are "
        f"**{target['p95']:g}** and **{target['p99']:g} {PM_UNIT}**, respectively. The maximum is **{target['max']:g} {PM_UNIT}** at "
        f"{peak['station']} on {peak['datetime']:%Y-%m-%d %H:%M} (source `No` {peak['No']:,}).",
        chart_link("distribution", "Observed hourly PM2.5 histogram and overall boxplot"),
        "The log-count histogram makes the sparse upper tail visible. The boxplot uses 1.5 × IQR whiskers and displays "
        "all points outside them. Both panels use the full observed range and exclude only missing PM2.5 from the statistic.",
        "## Station comparisons",
        f"**{top.name}** has the highest observed mean (**{top['mean']:.2f} {PM_UNIT}**) and **{bottom.name}** has the lowest "
        f"(**{bottom['mean']:.2f} {PM_UNIT}**). Station medians range from **{stations['median'].min():g} to {stations['median'].max():g} {PM_UNIT}**. "
        "Each station contributes 35,064 scheduled rows with its own observed denominator.",
        md_table(["Station", "Observed PM2.5", "Missing PM2.5", f"Mean ({PM_UNIT})", f"Median ({PM_UNIT})"], [
            (station, f"{int(entry['observed']):,}", f"{int(entry['total'] - entry['observed']):,}",
             f"{entry['mean']:.2f}", f"{entry['median']:.2f}") for station, entry in stations.iterrows()
        ]),
        chart_link("stations", "Boxplots of all observed PM2.5 readings at the 12 stations"),
        "Station boxes overlap substantially and the upper tails extend well beyond the middle half. The mean markers "
        "show how high readings pull station averages toward the upper tail. Whiskers use station-specific quartiles.",
        "## Temporal and seasonal patterns",
        f"Daily and monthly means pool available station-hours in each period. Every observed station-hour gets equal weight. "
        f"The **{len(daily):,} daily** and **{len(monthly)} monthly** summaries retain each period's observed and scheduled counts. "
        f"Daily coverage ranges from **{int(daily['observed'].min()):,} to {int(daily['observed'].max()):,}** observed values "
        f"out of **{int(daily['total'].max()):,}** scheduled station-hours. Missing readings can change which stations contribute to a period.",
        chart_link("time", "Daily and calendar-month means for PM2.5 from March 2013 through February 2017"),
        f"Daily means show brief peaks that the monthly means smooth over. The highest daily mean is **{day_peak['mean']:.2f} {PM_UNIT}** "
        f"on **{max_day:%Y-%m-%d}** ({int(day_peak['observed']):,}/{int(day_peak['total']):,} observed). The highest monthly mean is "
        f"**{month_peak['mean']:.2f} {PM_UNIT}** in **{max_month}** ({int(month_peak['observed']):,}/{int(month_peak['total']):,} observed).",
        "Seasonal groups pool recorded months across all years. Winter is December–February, spring is March–May, summer is "
        "June–August, and autumn is September–November. Calendar-year summaries cover the available months in each year.",
        md_table(["Season", "Observed PM2.5", f"Mean ({PM_UNIT})", f"Median ({PM_UNIT})"], [
            (season, f"{int(entry['observed']):,}", f"{entry['mean']:.2f}", f"{entry['median']:.2f}")
            for season, entry in seasonal.iterrows()
        ]),
        md_table(["Year", "Days covered", "Calendar coverage", "Observed PM2.5", f"Mean ({PM_UNIT})", f"Median ({PM_UNIT})"], yearly_rows),
        chart_link("seasons", "PM2.5 seasonal and annual means and medians, with partial edge years marked"),
        f"**{highest_season}** has the highest pooled mean (**{seasonal.loc[highest_season, 'mean']:.2f} {PM_UNIT}**) and "
        f"**{lowest_season}** the lowest (**{seasonal.loc[lowest_season, 'mean']:.2f} {PM_UNIT}**). "
        f"The full-calendar-year means decline from {', '.join(full_year_means[:-1])}, to {full_year_means[-1]} (all in {PM_UNIT}). "
        "The hatched bars indicate the partial years at either end of the dataset.",
        "## Correlation analysis",
        "Pearson coefficients use pairwise complete observations at the same station-hour. Each coefficient uses its own "
        "count of rows where both measurements are observed. The calculation is pooled across stations and periods.",
        md_table(["Measurement paired with PM2.5", "Observed pairs", "Pearson r"], [
            (name, f"{pairs.loc[TARGET, name]:,}", f"{value:+.3f}") for name, value in corr.items()
        ]),
        chart_link("correlation", "Pairwise Pearson correlation heatmap of PM2.5 and original numeric measurements"),
        f"PM2.5 has its strongest positive observed association with **{corr_top} (r = {corr[corr_top]:+.3f})** and "
        f"its most negative with **{corr_bottom} (r = {corr[corr_bottom]:+.3f})** in this set. Shared seasonality, station differences, "
        "and contemporaneous conditions can affect the coefficients. These are pooled descriptive associations.",
        "## Missing data",
        f"The 18 source fields contain **{total_missing:,} missing cells ({percentage(total_missing, n * len(COLUMNS)):.2f}%)**. "
        f"**{counts.index[0]}** has the highest overall missingness (**{counts.iloc[0]:,} values, {percentage(counts.iloc[0], n):.2f}%**). "
        f"The largest station-column rate is **{worst_column} at {worst_station}** "
        f"(**{missing_station.loc[worst_station, worst_column]:,} values, {missing_station_rate.loc[worst_station, worst_column]:.2f}%**).",
        chart_link("missing", "Overall missing percentages and a station-by-field missingness heatmap"),
        f"The heatmap shows that missingness varies by station and field. PM2.5 missingness spans "
        f"**{target_missing.min():.2f}%** at {target_missing.idxmin()} to **{target_missing.max():.2f}%** at {target_missing.idxmax()}. "
        "Overall column rates divide by all station-hours. Each station cell divides by that station's scheduled rows. "
        "The Phase 2A run analysis provides outage durations behind these rates.",
        "## High PM2.5 and consistency flags",
        f"The documented pooled IQR fence of **{fence:g} {PM_UNIT}** marks **{high_count:,} observed readings "
        f"({percentage(high_count, observed):.2f}%)** as high candidates. Group rates divide by observed PM2.5. "
        "The threshold is an audit convention for describing the upper tail.",
        md_table(["Season", "High candidates", "Observed PM2.5", "High rate"], [
            (season, f"{int(entry['high_count']):,}", f"{int(entry['high_n']):,}", f"{entry['high_pct']:.2f}%")
            for season, entry in seasonal.iterrows()
        ]),
        chart_link("high", "High PM2.5 candidate rates by station and calendar month"),
        f"High readings are concentrated in time. **{high_season}** has the highest rate (**{seasonal.loc[high_season, 'high_pct']:.2f}%**) "
        f"and accounts for **{percentage(seasonal.loc[high_season, 'high_count'], high_count):.2f}%** of all candidates. "
        f"The peak month by rate is **{high_month}** with **{int(monthly.loc[high_month, 'high_count']):,} of "
        f"{int(monthly.loc[high_month, 'high_n']):,}** observed readings (**{monthly.loc[high_month, 'high_pct']:.2f}%**). "
        f"Station rates range from **{stations.loc[low_station, 'high_pct']:.2f}%** at {low_station} to "
        f"**{stations.loc[high_station, 'high_pct']:.2f}%** at {high_station}. This comparison describes concentration across groups.",
        f"PM2.5 exceeds PM10 in **{consistency['flagged']:,} of {consistency['paired']:,} observed pairs "
        f"({percentage(consistency['flagged'], consistency['paired']):.2f}%)**. Both audit flags are present in "
        f"**{consistency['overlap']:,}** rows. Among the reversals the median positive gap is **{consistency['median_gap']:g} {PM_UNIT}**, "
        f"the 95th percentile is **{consistency['p95_gap']:g} {PM_UNIT}**, and **{consistency['within_5']:,} "
        f"({percentage(consistency['within_5'], consistency['flagged']):.2f}%)** have a gap of at most 5 {PM_UNIT}.",
        chart_link("consistency", "Density of observed PM2.5 and PM10 pairs and reversal rates by station"),
        f"The region above the equality line represents PM2.5 greater than PM10. **{max_reversal_station}** has the highest station reversal rate "
        f"(**{stations.loc[max_reversal_station, 'reversal_pct']:.2f}%**). A reversal is a review flag. Establishing a cause or "
        "confirming an error would require evidence about the paired source measurements. Rows missing either measurement are outside the paired denominator.",
        "## PM2.5 and meteorology",
        "The chart groups observed PM2.5 by fixed weather ranges at the same station-hour. A row contributes to a panel when both "
        "PM2.5 and that weather variable are observed. Dots show medians and bars span the 25th to 75th percentiles of PM2.5 within each bin. "
        "The bars show spread among readings. The CSV gives the observed and eligible counts for each bin.",
        chart_link("weather", "PM2.5 medians and interquartile ranges by observed weather measurement bins"),
        f"Median PM2.5 is **{wind['median'].iloc[0]:g} {PM_UNIT}** below 1 m/s and **{wind['median'].iloc[-1]:g} {PM_UNIT}** "
        f"at 4 m/s or above ({int(wind['observed'].iloc[0]):,} and {int(wind['observed'].iloc[-1]):,} observed pairs). "
        f"It is **{temp['median'].iloc[0]:g} {PM_UNIT}** below 0 °C and **{temp['median'].iloc[-1]:g} {PM_UNIT}** at 30 °C or above. "
        f"For zero rainfall the median is **{rain['median'].iloc[0]:g} {PM_UNIT}**, versus **{rain['median'].iloc[-1]:g} {PM_UNIT}** "
        f"above 5 mm ({int(rain['observed'].iloc[0]):,} versus {int(rain['observed'].iloc[-1]):,} observed pairs). "
        f"Pressure-bin medians span **{pressure['median'].min():g}–{pressure['median'].max():g} {PM_UNIT}**, and dew-point-bin medians "
        f"span **{dew['median'].min():g}–{dew['median'].max():g} {PM_UNIT}**. The bins pool different stations, seasons, and background conditions.",
        "## Limitations and modeling-team handoff",
        "- Missingness is concentrated in some station-variable combinations and outages. Observed-only summaries describe the available "
        "readings, and coverage varies by period and across pairs.\n"
        "- The data contain repeated hourly observations at the same stations. The temporal and pooled weather patterns support descriptive "
        "comparisons without causal attribution. Calendar coverage differs in the first and last years.\n"
        "- Coordinate evaluation coverage with Emre. Track how often each evaluation period has a real label and report coverage by station, "
        "calendar period, and predictor-missingness status. Report prediction errors across the observed concentration range when an evaluation plan is approved.\n"
        "- Base future feature and model choices on the approved chronological training and validation workflow and on what is available at "
        "prediction time. Reserve the full-period statistics, correlations, and IQR fence here for descriptive reporting. Keep the QA sidecar "
        "and the `target_observed` eligibility indicator outside model inputs.",
        "## Reproduce the analysis",
        "Run `python -B -m air_quality.data.run_eda` from the project root with PYTHONPATH set to src in a Python environment with Pandas, Matplotlib (3.10 or newer), and NumPy. "
        f"This execution used Pandas {pd.__version__}, Matplotlib {matplotlib.__version__}, and NumPy {np.__version__}.",
        "[eda_summary.csv](eda_summary.csv) is a long-format table indexed by `section`, `group`, `variable`, and `statistic`. "
        "`n_used` is the available reading, observed-pair, or evaluated-flag count relevant to the statistic. `n_total` is the size "
        "of the corresponding reference group. Missingness rates use `n_total`, whereas QA flag rates use `n_used`.",
    ]
    (REPORTS / "04_eda_report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    observations, quality, fence = load_inputs()
    stats = describe_measurements(observations)
    groups = group_pm25(observations, quality)
    correlations, pairs, weather, consistency = analyze_relationships(observations, quality)
    missing = missing_tables(observations)

    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_style()
    plot_distribution(observations, stats, fence)
    plot_stations(observations, groups["station"])
    plot_time(groups)
    plot_seasons_and_years(groups)
    plot_correlations(correlations)
    plot_missingness(missing, len(observations))
    plot_high_patterns(groups, fence)
    plot_consistency(observations, quality, groups["station"])
    plot_weather(weather)
    write_summary(observations, stats, groups, correlations, pairs, weather, consistency, missing)
    write_report(observations, stats, groups, correlations, pairs, weather, consistency, missing, fence)
    print(f"Analyzed {len(observations):,} station-hours and wrote an EDA report, a summary CSV, and {len(CHARTS)} PNG charts.")


if __name__ == "__main__":
    main()
