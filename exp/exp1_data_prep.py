"""Experiment 1: Data Preparation, Descriptive Statistics, and Normality Testing.

Covers 30 cross-asset daily return series over 2010-07-01 to 2023-06-30.

Run:
    python exp/exp1_data_prep.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# Allow imports from project root regardless of working directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_utils import (
    align_returns_panel,
    compute_descriptive_stats,
    compute_log_returns,
    download_prices,
    load_ticker_manifest,
    run_normality_tests,
    summarize_normality_rejections,
)

START = "2010-07-01"
END = "2023-07-01"       # yfinance end is exclusive; last included date = 2023-06-30
ALPHA = 0.001

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_return_distributions(returns, save_path: Path) -> None:
    """Save a grid of per-asset return histograms with a fitted normal overlay."""
    n_assets = len(returns.columns)
    ncols = 6
    nrows = (n_assets + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 2.8))
    axes = axes.flatten()

    for i, col in enumerate(returns.columns):
        ax = axes[i]
        s = returns[col].dropna().values
        mu, sigma = s.mean(), s.std(ddof=1)

        ax.hist(s, bins=60, density=True, alpha=0.55, color="steelblue", edgecolor="none")
        x = np.linspace(mu - 4.5 * sigma, mu + 4.5 * sigma, 300)
        ax.plot(x, stats.norm.pdf(x, mu, sigma), color="crimson", lw=1.5, label="N(μ,σ²)")
        ax.set_title(col, fontsize=7, pad=3)
        ax.tick_params(labelsize=5)
        ax.set_xlabel("Log return", fontsize=5)
        ax.set_ylabel("Density", fontsize=5)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        f"Daily Log Return Distributions with Normal Overlay\n({START} – 2023-06-30)",
        fontsize=10,
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Manifest
    # ------------------------------------------------------------------
    print("=" * 60)
    print("EXPERIMENT 1: DATA PREPARATION & NORMALITY TESTING")
    print("=" * 60)

    print("\n[1] Loading ticker manifest …")
    manifest = load_ticker_manifest()
    print(f"    {len(manifest)} assets  "
          f"({(manifest.asset_class == 'commodity_futures').sum()} futures, "
          f"{(manifest.asset_class == 'etf').sum()} ETFs)")

    # ------------------------------------------------------------------
    # 2. Prices
    # ------------------------------------------------------------------
    print("\n[2] Downloading / loading prices …")
    prices = download_prices(START, END, cache=True)
    print(f"    Price panel : {prices.shape[0]} dates × {prices.shape[1]} assets")
    print(f"    Date range  : {prices.index[0].date()} → {prices.index[-1].date()}")

    prices.to_parquet(DATA_DIR / "prices_panel.parquet")
    print(f"    Saved → data/prices_panel.parquet")

    # ------------------------------------------------------------------
    # 3. Log returns + alignment
    # ------------------------------------------------------------------
    print("\n[3] Computing log returns and aligning panel …")
    returns_raw = compute_log_returns(prices)
    returns = align_returns_panel(returns_raw)
    print(f"    Aligned panel : {returns.shape[0]} dates × {returns.shape[1]} assets")
    print(f"    Date range    : {returns.index[0].date()} → {returns.index[-1].date()}")
    assert not returns.isnull().any().any(), "Aligned panel still contains NaN!"

    returns.to_parquet(DATA_DIR / "returns_panel.parquet")
    print(f"    Saved → data/returns_panel.parquet")

    # ------------------------------------------------------------------
    # 4. Ticker manifest with download metadata
    # ------------------------------------------------------------------
    manifest_out = manifest.copy()
    manifest_out["n_obs"] = [
        int(returns[col].notna().sum()) for col in returns.columns
    ]
    manifest_out["actual_start"] = str(returns.index[0].date())
    manifest_out["actual_end"] = str(returns.index[-1].date())
    meta_path = DATA_DIR / "ticker_manifest_used.json"
    with open(meta_path, "w") as f:
        json.dump(manifest_out.to_dict(orient="records"), f, indent=2)
    print(f"    Saved → data/ticker_manifest_used.json")

    # ------------------------------------------------------------------
    # 5. Descriptive statistics
    # ------------------------------------------------------------------
    print("\n[4] Computing descriptive statistics …")
    desc_stats = compute_descriptive_stats(returns)
    desc_path = RESULTS_DIR / "exp1_descriptive_stats.csv"
    desc_stats.to_csv(desc_path)
    print(f"    Saved → results/exp1_descriptive_stats.csv")
    print()
    print(desc_stats.round(6).to_string())

    # ------------------------------------------------------------------
    # 6. Normality tests
    # ------------------------------------------------------------------
    print(f"\n[5] Running normality tests (α = {ALPHA}) …")
    norm_results = run_normality_tests(returns, alpha=ALPHA)
    norm_path = RESULTS_DIR / "exp1_normality_tests.csv"
    norm_results.to_csv(norm_path)
    print(f"    Saved → results/exp1_normality_tests.csv")

    print("\n[6] Normality rejection summary:")
    rejection_summary = summarize_normality_rejections(norm_results, alpha=ALPHA)
    rej_path = RESULTS_DIR / "exp1_normality_rejection_summary.csv"
    rejection_summary.to_csv(rej_path)
    print(f"    Saved → results/exp1_normality_rejection_summary.csv")
    print()
    print(rejection_summary.to_string())

    # ------------------------------------------------------------------
    # 7. Plots
    # ------------------------------------------------------------------
    print("\n[7] Plotting return distributions …")
    plot_path = RESULTS_DIR / "exp1_return_distributions.png"
    plot_return_distributions(returns, plot_path)

    print("\n" + "=" * 60)
    print("Experiment 1 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
