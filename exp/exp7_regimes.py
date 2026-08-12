"""
Experiment 7 – Regime-conditional robustness analysis.

Regimes
-------
- Pandemic Shock : 2020-01-01 – 2020-12-31
- Reflation      : 2021-01-01 – 2021-12-31
- QT Cycle       : 2022-01-01 – 2023-06-30
- Full OOS       : 2020-01-01 – 2023-06-30

Strategies include all four benchmarks from Exp 6 plus optionally
the top HRP variants from Exp 5.
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.portfolio_utils import (
    OOS_END, OOS_START,
    compute_metrics,
    equal_weight,
    load_returns_panel,
    mv_min_risk_weights,
    mv_sharpe_weights,
    risk_parity_weights,
    run_rolling_backtest,
)
from src.regime_analysis import (
    REGIMES,
    full_regime_table,
    plot_regime_heatmap,
    regime_metrics,
    slice_regime,
)
from src.hrp import compute_distance_matrix, hrp_weights

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

COV_WINDOW = 60


# ---------------------------------------------------------------------------
# Strategy weight functions (same as Exp 6)
# ---------------------------------------------------------------------------

def make_ew_fn(n: int):
    w = equal_weight(n)
    def _fn(t): return w
    return _fn


def make_rp_fn():
    def _fn(trailing: pd.DataFrame) -> np.ndarray:
        cov = np.cov(trailing.values.T).astype(np.float64)
        cov = (cov + cov.T) / 2
        return risk_parity_weights(cov)
    return _fn


def make_mv_minrisk_fn():
    def _fn(trailing: pd.DataFrame) -> np.ndarray:
        cov = np.cov(trailing.values.T).astype(np.float64)
        cov = (cov + cov.T) / 2
        return mv_min_risk_weights(cov)
    return _fn


def make_mv_sharpe_fn():
    def _fn(trailing: pd.DataFrame) -> np.ndarray:
        arr = trailing.values.astype(np.float64)
        cov = np.cov(arr.T)
        cov = (cov + cov.T) / 2
        mu = arr.mean(axis=0)
        return mv_sharpe_weights(cov, mu)
    return _fn


def make_hrp_fn(metric: str = "W1", window: int = 60, linkage: str = "average"):
    """Returns an HRP weight function for the given configuration."""
    def _fn(trailing: pd.DataFrame) -> np.ndarray:
        arr = trailing.values.astype(np.float64)
        D = compute_distance_matrix(arr, metric)
        return hrp_weights(arr, D, linkage_method=linkage, objective="MinRisk")
    return _fn


# ---------------------------------------------------------------------------
# Regime stats per strategy × regime
# ---------------------------------------------------------------------------

def regime_stats_df(
    strategy_returns: dict,
    metrics: list = ("Sharpe", "MaxDD", "Sortino"),
) -> pd.DataFrame:
    """
    Build a DataFrame: rows = strategies,
    cols = MultiIndex (metric, regime_label).
    """
    frames = []
    for m in metrics:
        df = regime_metrics(strategy_returns, metric=m)
        df.columns.name = "Regime"
        frames.append(df)
    return pd.concat(frames, axis=1, keys=list(metrics))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(include_hrp: bool = True) -> None:
    logger.info("=== Experiment 7: Regime Analysis ===")
    returns_df = load_returns_panel()
    logger.info("Returns panel: %s → %s  (%d assets)",
                returns_df.index[0].date(), returns_df.index[-1].date(),
                returns_df.shape[1])

    n = returns_df.shape[1]

    # ── Benchmark strategies ───────────────────────────────────────────────
    benchmark_fns = {
        "Equal_Weight": make_ew_fn(n),
        "Risk_Parity":  make_rp_fn(),
        "MV_Sharpe":    make_mv_sharpe_fn(),
        "MV_MinRisk":   make_mv_minrisk_fn(),
    }

    strategy_returns: dict = {}

    for name, fn in benchmark_fns.items():
        logger.info("Running backtest: %s …", name)
        port_rets, w_df = run_rolling_backtest(
            returns_df, fn, window=COV_WINDOW,
            start_date=OOS_START, end_date=OOS_END,
            log_failures=True,
        )
        strategy_returns[name] = port_rets
        w_df.to_parquet(RESULTS / f"exp7_{name.lower()}_weights.parquet")

    # ── HRP strategies (best variants) ─────────────────────────────────────
    if include_hrp:
        hrp_cfgs = [
            ("HRP_W1_w60",   "W1",             60),
            ("HRP_W2_w60",   "W2",             60),
            ("HRP_W1_w240",  "W1",            240),
            ("HRP_Pearson",  "Pearson_angular", 60),
        ]
        for label, metric, window in hrp_cfgs:
            logger.info("Running HRP backtest: %s …", label)
            fn = make_hrp_fn(metric=metric, window=window)
            port_rets, w_df = run_rolling_backtest(
                returns_df, fn, window=window,
                start_date=OOS_START, end_date=OOS_END,
                log_failures=True,
            )
            strategy_returns[label] = port_rets
            w_df.to_parquet(RESULTS / f"exp7_{label.lower()}_weights.parquet")

    # ── Regime performance table ───────────────────────────────────────────
    logger.info("Computing regime metrics …")
    regime_df = regime_stats_df(strategy_returns)
    out_csv = RESULTS / "exp7_regime_performance.csv"
    regime_df.to_csv(out_csv)
    logger.info("Saved %s", out_csv)
    print("\n=== Exp 7 – Regime Performance ===")
    print(regime_df.round(3).to_string())

    # ── Heatmaps ────────────────────────────────────────────────────────────
    # Sharpe heatmap
    sharpe_df = regime_metrics(strategy_returns, metric="Sharpe")
    # Rename columns to remove newlines for nicer display
    sharpe_df.columns = [c.replace("\n", " ") for c in sharpe_df.columns]
    plot_regime_heatmap(
        sharpe_df,
        title="Exp 7 – Sharpe Ratio by Strategy and Regime",
        outpath=str(RESULTS / "exp7_regime_heatmap_sharpe.png"),
        fmt=".2f",
        cmap="RdYlGn",
        center=0.0,
    )

    # Max Drawdown heatmap (negative values → RdYlGn reversed)
    maxdd_df = regime_metrics(strategy_returns, metric="MaxDD")
    maxdd_df.columns = [c.replace("\n", " ") for c in maxdd_df.columns]
    plot_regime_heatmap(
        maxdd_df,
        title="Exp 7 – Max Drawdown by Strategy and Regime",
        outpath=str(RESULTS / "exp7_regime_heatmap_maxdd.png"),
        fmt=".2f",
        cmap="RdYlGn_r",
        center=-0.10,
    )

    # Sortino heatmap
    sortino_df = regime_metrics(strategy_returns, metric="Sortino")
    sortino_df.columns = [c.replace("\n", " ") for c in sortino_df.columns]
    plot_regime_heatmap(
        sortino_df,
        title="Exp 7 – Sortino Ratio by Strategy and Regime",
        outpath=str(RESULTS / "exp7_regime_heatmap_sortino.png"),
        fmt=".2f",
        cmap="RdYlGn",
        center=0.0,
    )

    # ── Per-regime cumulative return plot ───────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=False)
    regime_display = {
        "Pandemic Shock": ("2020-01-01", "2020-12-31"),
        "Reflation":      ("2021-01-01", "2021-12-31"),
        "QT Cycle":       ("2022-01-01", "2023-06-30"),
        "Full OOS":       ("2020-01-01", "2023-06-30"),
    }
    styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), "-", "--", "-.", ":"]
    for ax, (rname, (rs, re)) in zip(axes.flat, regime_display.items()):
        for (strat, rets), ls in zip(strategy_returns.items(), styles):
            sliced = slice_regime(rets, rs, re)
            if sliced.empty:
                continue
            cum = (1 + sliced).cumprod()
            ax.plot(cum.index, cum.values, label=strat, linestyle=ls, linewidth=1.2)
        ax.axhline(1.0, color="gray", linewidth=0.6, linestyle="--")
        ax.set_title(rname, fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2)

    plt.suptitle("Exp 7 – Cumulative Returns by Regime", fontsize=13, y=1.01)
    plt.tight_layout()
    fig_path = RESULTS / "exp7_regime_cumulative_returns.png"
    plt.savefig(str(fig_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", fig_path)

    logger.info("=== Experiment 7 complete ===")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Experiment 7 – Regime Analysis")
    parser.add_argument("--no-hrp", action="store_true",
                        help="Skip HRP strategy computation (faster)")
    args = parser.parse_args()
    main(include_hrp=not args.no_hrp)
