"""
Experiment 6 – Benchmark portfolio comparison.

Strategies
----------
1. Equal Weight (1/N)
2. Risk Parity (ERC)
3. MV-Sharpe   (rolling 60-day Σ and μ, maximize Sharpe)
4. MV-MinRisk  (rolling 60-day Σ, minimize variance)

Period : 2020-01-01 to 2023-06-30, daily rebalancing
Window : 60 trading days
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

COV_WINDOW = 60


# ---------------------------------------------------------------------------
# Weight-function factories
# ---------------------------------------------------------------------------

def make_ew_fn(n: int):
    w = equal_weight(n)
    def _fn(trailing: pd.DataFrame) -> np.ndarray:
        return w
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


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_cumulative_returns(strategy_returns: dict, outpath: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    for (label, s), ls in zip(strategy_returns.items(), styles * 5):
        cum = (1 + s).cumprod()
        ax.plot(cum.index, cum.values, label=label, linestyle=ls, linewidth=1.6)
    ax.axhline(1.0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_title("Exp 6 – Benchmark Cumulative Returns (OOS: 2020–2023)", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Cumulative Return (log-returns compounded)")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", outpath)


def plot_drawdowns(strategy_returns: dict, outpath: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    for (label, s), ls in zip(strategy_returns.items(), styles * 5):
        cum = (1 + s).cumprod()
        peak = cum.cummax()
        dd = (cum - peak) / peak * 100
        ax.fill_between(dd.index, dd.values, 0, alpha=0.25)
        ax.plot(dd.index, dd.values, label=label, linestyle=ls, linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Exp 6 – Drawdown Comparison (%)", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", outpath)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> dict:
    logger.info("=== Experiment 6: Benchmark Portfolio Comparison ===")
    returns_df = load_returns_panel()
    logger.info("Returns panel: %s → %s  (%d assets)",
                returns_df.index[0].date(), returns_df.index[-1].date(),
                returns_df.shape[1])

    n = returns_df.shape[1]
    strategies = {
        "Equal_Weight": make_ew_fn(n),
        "Risk_Parity":  make_rp_fn(),
        "MV_Sharpe":    make_mv_sharpe_fn(),
        "MV_MinRisk":   make_mv_minrisk_fn(),
    }

    strategy_returns: dict = {}
    strategy_weights: dict = {}

    for name, fn in strategies.items():
        logger.info("Running backtest: %s …", name)
        port_rets, w_df = run_rolling_backtest(
            returns_df, fn, window=COV_WINDOW,
            start_date=OOS_START, end_date=OOS_END,
            log_failures=True,
        )
        strategy_returns[name] = port_rets
        strategy_weights[name] = w_df

        # Save daily weights
        w_out = RESULTS / f"exp6_{name.lower()}_weights.parquet"
        w_df.to_parquet(w_out)
        logger.info("  → %d OOS days, saved weights to %s", len(port_rets), w_out)

    # ── Performance table ──────────────────────────────────────────────────
    perf_rows = {}
    for name, rets in strategy_returns.items():
        perf_rows[name] = compute_metrics(rets)

    perf_df = pd.DataFrame(perf_rows).T.round(4)
    out_csv = RESULTS / "exp6_benchmark_performance.csv"
    perf_df.to_csv(out_csv)
    logger.info("Saved %s", out_csv)
    print("\n=== Exp 6 – Benchmark Performance ===")
    print(perf_df.to_string())

    # ── Plots ──────────────────────────────────────────────────────────────
    plot_cumulative_returns(
        strategy_returns,
        str(RESULTS / "exp6_benchmark_cumulative_returns.png"),
    )
    plot_drawdowns(
        strategy_returns,
        str(RESULTS / "exp6_benchmark_drawdowns.png"),
    )

    logger.info("=== Experiment 6 complete ===")
    return strategy_returns


if __name__ == "__main__":
    main()
