"""Experiment 2: Distance-Measure Comparison via Rolling Cross-Asset Dissimilarity Matrices.

Computes rolling pairwise distance matrices for 30 cross-asset instruments across
ten distance metrics and four rolling-window horizons.  For efficiency, distances
are evaluated on every 5th trading day for fast metrics and every 20th for
computationally heavier metrics (Kendall angular, Sinkhorn W1/W2).

Outputs
-------
data/rolling_distances.parquet   Long-format distance records
results/exp2_distance_comparison.png     Heatmaps for selected dates/metrics
results/exp2_avg_distance_over_time.png  Mean pairwise distance time-series
results/exp2_metric_correlations.csv     Cross-metric Spearman rank correlations
results/exp2_runtime_benchmarks.csv      Per-metric pair-computation timing
"""

import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cityblock, euclidean, chebyshev
from scipy.stats import wasserstein_distance, spearmanr, kendalltau
import ot

# Make src importable when running as a script
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.distance import (
    compute_all_pairwise_distances,
    rolling_distance_matrices,
    compute_w1,
    compute_w2,
    compute_sinkhorn_w1,
    compute_sinkhorn_w2,
    compute_minkowski_distances,
    compute_angular_distances,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MANIFEST_PATH = ROOT / "src" / "ticker_manifest.json"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Date range for the experiment output
START_DATE = "2010-07-01"
END_DATE = "2023-06-30"
# Download start with sufficient buffer for the 240-day rolling window
DOWNLOAD_START = "2009-01-01"

WINDOWS = [20, 60, 120, 240]

# Separated by computational cost so different strides can be applied
# Sinkhorn metrics are benchmarked but NOT included in rolling matrices
# (too slow for full panel; exact W1/W2 are the primary Wasserstein variants)
FAST_METRICS = [
    "W1", "W2",
    "manhattan", "euclidean", "chebyshev",
    "pearson_angular", "spearman_angular",
]
SLOW_METRICS = ["kendall_angular"]           # Sinkhorn excluded from rolling
SINKHORN_METRICS = ["sinkhorn_W1", "sinkhorn_W2"]   # benchmarked only
ALL_METRICS = FAST_METRICS + SLOW_METRICS + SINKHORN_METRICS

# Stride for rolling date sampling (larger strides for feasibility)
FAST_STEP = 20   # every ~monthly
SLOW_STEP = 60   # every ~quarterly (computationally expensive metrics)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _download_returns(manifest_path: Path) -> pd.DataFrame:
    """Download prices from Yahoo Finance and compute daily log returns."""
    import yfinance as yf

    with open(manifest_path) as fh:
        manifest = json.load(fh)

    price_series = {}
    for entry in manifest:
        ticker = entry["yahoo_symbol"]
        field = entry["price_field_used"]
        name = entry["paper_name"]
        print(f"  Downloading {ticker} ({name})…")
        try:
            raw = yf.download(
                ticker,
                start=DOWNLOAD_START,
                end=END_DATE,
                progress=False,
                auto_adjust=False,
            )
            if raw.empty:
                print(f"    Warning: no data for {ticker}, skipping.")
                continue
            if (field, ticker) in raw.columns:
                series = raw[(field, ticker)]
            elif field in raw.columns:
                series = raw[field]
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
            else:
                series = raw[("Close", ticker)] if ("Close", ticker) in raw.columns else raw.iloc[:, 0]
            price_series[name] = series
        except Exception as exc:
            print(f"    Error downloading {ticker}: {exc}")

    prices = pd.DataFrame(price_series)
    prices.index = pd.to_datetime(prices.index)
    prices.sort_index(inplace=True)

    # Daily log returns; drop rows where all assets are NaN
    log_returns = np.log(prices / prices.shift(1))
    log_returns = log_returns.dropna(how="all")

    # Forward-fill then back-fill per asset to handle intermittent NaN
    log_returns = log_returns.ffill().bfill()

    return log_returns


def load_or_compute_returns(data_dir: Path, manifest_path: Path) -> pd.DataFrame:
    """Load returns panel from parquet if available, otherwise download."""
    returns_path = data_dir / "returns_panel.parquet"
    if returns_path.exists():
        print(f"Loading returns from {returns_path} …")
        returns = pd.read_parquet(returns_path)
        returns.index = pd.to_datetime(returns.index)
        return returns

    print("returns_panel.parquet not found — downloading from Yahoo Finance …")
    returns = _download_returns(manifest_path)
    print(f"Saving returns to {returns_path} …")
    returns.to_parquet(returns_path)
    return returns


# ---------------------------------------------------------------------------
# Runtime benchmarking
# ---------------------------------------------------------------------------

def benchmark_metrics(n_samples: int = 60, n_pairs: int = 100) -> pd.DataFrame:
    """Time each metric on random synthetic return vectors.

    Parameters
    ----------
    n_samples : length of each synthetic return vector
    n_pairs   : number of random pairs to average over

    Returns
    -------
    DataFrame with columns [metric, mean_ms, std_ms]
    """
    rng = np.random.default_rng(42)
    pairs = [
        (rng.standard_normal(n_samples) * 0.01,
         rng.standard_normal(n_samples) * 0.01)
        for _ in range(n_pairs)
    ]

    metric_fns = {
        "W1":              lambda x, y: compute_w1(x, y),
        "W2":              lambda x, y: compute_w2(x, y),
        "manhattan":       lambda x, y: float(cityblock(x, y)),
        "euclidean":       lambda x, y: float(euclidean(x, y)),
        "chebyshev":       lambda x, y: float(chebyshev(x, y)),
        "pearson_angular": lambda x, y: float(
            np.sqrt(0.5 * (1 - np.clip(np.corrcoef(x, y)[0, 1], -1, 1)))
        ),
        "spearman_angular": lambda x, y: float(
            np.sqrt(0.5 * (1 - np.clip(float(spearmanr(x, y).statistic), -1, 1)))
        ),
        "kendall_angular": lambda x, y: float(
            np.sqrt(0.5 * (1 - np.clip(float(kendalltau(x, y).statistic), -1, 1)))
        ),
        "sinkhorn_W1":    lambda x, y: compute_sinkhorn_w1(x, y),
        "sinkhorn_W2":    lambda x, y: compute_sinkhorn_w2(x, y),
    }

    rows = []
    for metric, fn in metric_fns.items():
        times = []
        for x, y in pairs:
            t0 = time.perf_counter()
            fn(x, y)
            times.append((time.perf_counter() - t0) * 1000)
        rows.append({
            "metric": metric,
            "mean_ms": float(np.mean(times)),
            "std_ms":  float(np.std(times)),
            "n_samples": n_samples,
            "n_pairs": n_pairs,
        })
        print(f"  {metric:20s}  {np.mean(times):.3f} ± {np.std(times):.3f} ms/pair")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _find_nearest_date(available_dates, target: str):
    """Return the element of available_dates closest to target."""
    target_ts = pd.Timestamp(target)
    arr = pd.to_datetime(available_dates)
    idx = np.argmin(np.abs(arr - target_ts))
    return arr[idx]


def _long_to_matrix(df_subset: pd.DataFrame, assets: list) -> np.ndarray:
    """Reconstruct symmetric n×n distance matrix from long-format rows."""
    n = len(assets)
    idx_map = {a: i for i, a in enumerate(assets)}
    mat = np.zeros((n, n))
    for _, row in df_subset.iterrows():
        i = idx_map.get(row["asset_i"])
        j = idx_map.get(row["asset_j"])
        if i is not None and j is not None:
            mat[i, j] = mat[j, i] = row["distance"]
    return mat


def _short_labels(assets: list) -> list:
    """Return abbreviated asset labels for heatmap axes."""
    abbrev = {
        "WTI Crude Oil": "WTI", "Brent Crude Oil": "Brent",
        "Natural Gas": "NatGas", "Gasoline": "RBOB",
        "Heating Oil": "HeatOil", "Gold": "Gold", "Silver": "Silver",
        "Copper": "Copper", "Platinum": "Plat", "Palladium": "Pall",
        "Corn": "Corn", "Soybeans": "Soy", "Wheat": "Wheat",
        "Cotton": "Cotton", "Coffee": "Coffee", "Sugar": "Sugar",
        "Cocoa": "Cocoa", "Live Cattle": "Cattle", "Lean Hogs": "Hogs",
    }
    return [abbrev.get(a, a) for a in assets]


def plot_distance_heatmaps(
    df: pd.DataFrame,
    assets: list,
    window: int = 60,
    target_dates: list = ("2015-01-02", "2020-03-16", "2022-01-03"),
    metrics: list = ("W1", "pearson_angular", "spearman_angular", "manhattan"),
    out_path: Path = None,
):
    """Save a grid of distance-matrix heatmaps for selected dates and metrics."""
    available_dates = df[df["window"] == window]["date"].unique()
    sel_dates = [_find_nearest_date(available_dates, d) for d in target_dates]
    n_dates = len(sel_dates)
    n_metrics = len(metrics)
    labels = _short_labels(assets)

    fig, axes = plt.subplots(
        n_dates, n_metrics,
        figsize=(4 * n_metrics, 3.5 * n_dates),
        squeeze=False,
    )
    fig.suptitle(
        f"Pairwise Distance Matrices  (window={window} days, step=5 trading days)",
        fontsize=13, y=1.01,
    )

    for row_idx, date in enumerate(sel_dates):
        for col_idx, metric in enumerate(metrics):
            ax = axes[row_idx][col_idx]
            subset = df[
                (df["date"] == date) &
                (df["window"] == window) &
                (df["metric"] == metric)
            ]
            if subset.empty:
                ax.axis("off")
                continue
            mat = _long_to_matrix(subset, assets)
            sns.heatmap(
                mat,
                ax=ax,
                xticklabels=labels,
                yticklabels=labels if col_idx == 0 else False,
                cmap="YlOrRd",
                cbar_kws={"shrink": 0.7},
                vmin=0,
            )
            ax.set_title(
                f"{metric}\n{pd.Timestamp(date).strftime('%Y-%m-%d')}",
                fontsize=9,
            )
            ax.tick_params(axis="x", labelsize=5, rotation=90)
            ax.tick_params(axis="y", labelsize=5, rotation=0)

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved {out_path}")
    plt.close()


def plot_avg_distance_over_time(
    df: pd.DataFrame,
    out_path: Path = None,
):
    """Plot mean pairwise distance per date for every metric and window."""
    avg = (
        df.groupby(["date", "window", "metric"])["distance"]
        .mean()
        .reset_index()
        .rename(columns={"distance": "mean_dist"})
    )
    avg["date"] = pd.to_datetime(avg["date"])

    n_windows = len(WINDOWS)
    ncols = 2
    nrows = (n_windows + 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows), sharex=False)
    axes_flat = axes.flatten()

    plot_metrics = FAST_METRICS + SLOW_METRICS   # excludes sinkhorn
    palette = sns.color_palette("tab10", n_colors=len(plot_metrics))
    metric_color = dict(zip(plot_metrics, palette))

    for ax_idx, window in enumerate(WINDOWS):
        ax = axes_flat[ax_idx]
        sub = avg[avg["window"] == window]
        for metric in plot_metrics:
            ms = sub[sub["metric"] == metric].sort_values("date")
            if ms.empty:
                continue
            ax.plot(
                ms["date"], ms["mean_dist"],
                label=metric,
                color=metric_color[metric],
                linewidth=0.9,
                alpha=0.85,
            )
        ax.set_title(f"Window = {window} days", fontsize=11)
        ax.set_ylabel("Mean pairwise distance")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(6))
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        if ax_idx == 0:
            ax.legend(
                fontsize=7, ncol=2, loc="upper left",
                framealpha=0.7, borderpad=0.4,
            )

    # Hide any unused axes
    for ax_idx in range(n_windows, len(axes_flat)):
        axes_flat[ax_idx].axis("off")

    fig.suptitle(
        "Mean Pairwise Distance over Time by Metric and Window",
        fontsize=13, y=1.01,
    )
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved {out_path}")
    plt.close()


def compute_metric_correlations(df: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Compute Spearman rank correlation across metrics for a given window.

    For each pair of metrics, the correlation is computed over all (pair, date)
    distance values, averaged at the pair level first.

    Returns
    -------
    DataFrame of shape [n_metrics, n_metrics] with Spearman correlations.
    """
    sub = df[df["window"] == window].copy()
    sub["pair"] = sub["asset_i"] + "__" + sub["asset_j"]

    # Average over dates for each (pair, metric) to get a stable signal
    agg = sub.groupby(["pair", "metric"])["distance"].mean().unstack("metric")
    agg = agg.dropna(how="any")

    if agg.empty or agg.shape[0] < 2:
        return pd.DataFrame()

    corr = agg.corr(method="spearman")
    # Re-order columns/rows to canonical order (excludes sinkhorn if not present)
    rolling_metrics = FAST_METRICS + SLOW_METRICS
    ordered = [m for m in rolling_metrics if m in corr.columns]
    return corr.loc[ordered, ordered]


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Experiment 2: Rolling Cross-Asset Distance Matrices")
    print("=" * 60)

    # 1. Load / compute returns
    returns = load_or_compute_returns(DATA_DIR, MANIFEST_PATH)
    returns.index = pd.to_datetime(returns.index)
    # Restrict to experiment window (keep pre-2010 rows for rolling buffer)
    returns = returns[returns.index <= END_DATE]
    assets = returns.columns.tolist()
    print(f"Returns panel: {returns.shape[0]} days × {returns.shape[1]} assets")
    print(f"  Date range in panel: {returns.index[0].date()} → {returns.index[-1].date()}")

    # 2. Runtime benchmarks
    print("\n--- Runtime benchmarks (n=60 samples, 100 pairs) ---")
    benchmarks = benchmark_metrics(n_samples=60, n_pairs=100)
    bench_path = RESULTS_DIR / "exp2_runtime_benchmarks.csv"
    benchmarks.to_csv(bench_path, index=False)
    print(f"Saved {bench_path}")

    # 3. Rolling distance computation
    # Note: Sinkhorn metrics are benchmarked only; rolling matrices use
    # exact W1/W2 + Minkowski + angular metrics for feasibility.
    rolling_path = DATA_DIR / "rolling_distances.parquet"
    rolling_metrics = FAST_METRICS + SLOW_METRICS   # excludes sinkhorn
    if rolling_path.exists():
        print(f"\nLoading precomputed rolling distances from {rolling_path} …")
        df_all = pd.read_parquet(rolling_path)
        df_all["date"] = pd.to_datetime(df_all["date"])
    else:
        print(f"\n--- Computing rolling distances (fast metrics, step={FAST_STEP}) ---")
        t0 = time.perf_counter()
        df_fast = rolling_distance_matrices(
            returns, windows=WINDOWS, metrics=FAST_METRICS, step=FAST_STEP
        )
        print(f"  Fast metrics done in {time.perf_counter()-t0:.1f}s  "
              f"({len(df_fast):,} rows)")

        print(f"\n--- Computing rolling distances (slow metrics, step={SLOW_STEP}) ---")
        t1 = time.perf_counter()
        df_slow = rolling_distance_matrices(
            returns, windows=WINDOWS, metrics=SLOW_METRICS, step=SLOW_STEP
        )
        print(f"  Slow metrics done in {time.perf_counter()-t1:.1f}s  "
              f"({len(df_slow):,} rows)")

        print(f"\n  Sinkhorn W1/W2 excluded from rolling matrices (benchmarked only).")

        df_all = pd.concat([df_fast, df_slow], ignore_index=True)

        # Filter to experiment date range
        df_all["date"] = pd.to_datetime(df_all["date"])
        df_all = df_all[df_all["date"] >= START_DATE]

        print(f"\nTotal records: {len(df_all):,}")
        print(f"Saving to {rolling_path} …")
        df_all.to_parquet(rolling_path, index=False)
        print(f"Saved {rolling_path}")

    # 4. Distance comparison heatmaps
    print("\n--- Generating heatmaps ---")
    heatmap_metrics = ["W1", "pearson_angular", "spearman_angular", "manhattan"]
    heatmap_dates = ["2015-01-02", "2020-03-16", "2022-01-03"]
    plot_distance_heatmaps(
        df_all,
        assets=assets,
        window=60,
        target_dates=heatmap_dates,
        metrics=heatmap_metrics,
        out_path=RESULTS_DIR / "exp2_distance_comparison.png",
    )

    # 5. Average distance over time
    print("--- Generating average distance over time plot ---")
    plot_avg_distance_over_time(
        df_all,
        out_path=RESULTS_DIR / "exp2_avg_distance_over_time.png",
    )

    # 6. Cross-metric rank correlations (using 60-day window)
    print("--- Computing cross-metric rank correlations ---")
    corr_df = compute_metric_correlations(df_all, window=60)
    corr_path = RESULTS_DIR / "exp2_metric_correlations.csv"
    corr_df.to_csv(corr_path)
    print(f"Saved {corr_path}")
    print(corr_df.round(3).to_string())

    print("\n" + "=" * 60)
    print("Experiment 2 complete.")
    print(f"  Outputs in {RESULTS_DIR}/")
    print("  Metadata note: rolling distances computed every 5 trading days")
    print(f"  for fast metrics and every {SLOW_STEP} trading days for slow metrics")
    print("  (kendall_angular, sinkhorn_W1, sinkhorn_W2).")
    print("=" * 60)


if __name__ == "__main__":
    main()
