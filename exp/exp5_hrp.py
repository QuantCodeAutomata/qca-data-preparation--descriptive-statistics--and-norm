"""
Experiment 5 – HRP Portfolio with Wasserstein and comparator distances.

Core grid (always run)
  W1, W2  ×  windows[20,60,120,240]  ×  linkages[single,complete,average]
  ×  MinRisk  =  24 configs
Metric comparison (always run)
  All 8 metrics  ×  window=60  ×  linkage=average  ×  MinRisk
Full grid (--full flag)
  All 8 metrics  ×  4 windows  ×  3 linkages  ×  3 objectives  =  288 configs
"""

import argparse
import logging
import sys
import time
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hrp import LINKAGES, METRICS, OBJECTIVES, compute_distance_matrix, hrp_weights
from src.portfolio_utils import (
    OOS_END, OOS_START,
    compute_metrics,
    equal_weight,
    load_returns_panel,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

WINDOWS = [20, 60, 120, 240]


# ---------------------------------------------------------------------------
# Backtest engine for HRP (pre-computes distance matrices per (metric, window))
# ---------------------------------------------------------------------------

def hrp_backtest_group(
    returns_df: pd.DataFrame,
    metric: str,
    window: int,
    linkage: str,
    objective: str,
    oos_start: str = OOS_START,
    oos_end: str = OOS_END,
    precomputed_dist: dict = None,
) -> tuple:
    """
    Run one HRP configuration.  Returns (portfolio_returns, weights_df).
    If *precomputed_dist* is provided (date -> ndarray), distance computation
    is skipped (only linkage/objective vary across calls sharing the same
    metric+window).
    """
    n = returns_df.shape[1]
    all_dates = returns_df.index
    oos_mask = (all_dates >= pd.Timestamp(oos_start)) & \
               (all_dates <= pd.Timestamp(oos_end))
    oos_dates = all_dates[oos_mask]

    port_rets, w_rows = [], []
    current_w = np.ones(n) / n

    for date in oos_dates:
        iloc = returns_df.index.get_loc(date)
        if iloc < window:
            port_rets.append(float(current_w @ returns_df.iloc[iloc].values))
            w_rows.append(current_w.copy())
            continue

        trailing = returns_df.iloc[iloc - window: iloc].values

        if precomputed_dist is not None and date in precomputed_dist:
            D = precomputed_dist[date]
        else:
            D = compute_distance_matrix(trailing, metric)

        try:
            w = hrp_weights(trailing, D, linkage_method=linkage, objective=objective)
            if w is None or not np.isfinite(w).all():
                raise ValueError("invalid weights")
            current_w = w
        except Exception as exc:
            logger.debug("HRP failed %s %d %s %s at %s: %s",
                         metric, window, linkage, objective, date, exc)

        r = float(current_w @ returns_df.loc[date].values)
        port_rets.append(r)
        w_rows.append(current_w.copy())

    idx = pd.DatetimeIndex(oos_dates)
    port_series = pd.Series(port_rets, index=idx, name="portfolio")
    weights_df = pd.DataFrame(w_rows, index=idx, columns=returns_df.columns)
    return port_series, weights_df


def run_grid(returns_df: pd.DataFrame, configs: list) -> pd.DataFrame:
    """
    Run all configs in *configs* list (each is a dict with keys
    metric, window, linkage, objective).  Returns performance DataFrame.
    """
    # Group by (metric, window) to share precomputed distance matrices
    from collections import defaultdict
    groups = defaultdict(list)
    for cfg in configs:
        groups[(cfg["metric"], cfg["window"])].append(cfg)

    records = []
    n_groups = len(groups)
    all_dates = returns_df.index
    oos_mask = (all_dates >= pd.Timestamp(OOS_START)) & \
               (all_dates <= pd.Timestamp(OOS_END))
    oos_dates = all_dates[oos_mask]

    for g_idx, ((metric, window), group_cfgs) in enumerate(groups.items()):
        logger.info(
            "[%d/%d] Pre-computing distance matrices: metric=%s window=%d …",
            g_idx + 1, n_groups, metric, window,
        )
        t0 = time.time()
        precomputed: dict = {}
        for date in oos_dates:
            iloc = returns_df.index.get_loc(date)
            if iloc < window:
                continue
            trailing = returns_df.iloc[iloc - window: iloc].values
            precomputed[date] = compute_distance_matrix(trailing, metric)
        logger.info("  → %d matrices in %.1fs", len(precomputed), time.time() - t0)

        for cfg in group_cfgs:
            label = f"{cfg['metric']}_w{cfg['window']}_{cfg['linkage']}_{cfg['objective']}"
            logger.info("  Running backtest: %s", label)
            port_rets, _ = hrp_backtest_group(
                returns_df,
                metric=cfg["metric"],
                window=cfg["window"],
                linkage=cfg["linkage"],
                objective=cfg["objective"],
                precomputed_dist=precomputed,
            )
            m = compute_metrics(port_rets)
            m.update(cfg)
            m["label"] = label
            records.append(m)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Configuration builders
# ---------------------------------------------------------------------------

def core_configs() -> list:
    """24 core configs: W1+W2 × 4 windows × 3 linkages × MinRisk."""
    cfgs = []
    for metric in ["W1", "W2"]:
        for window in WINDOWS:
            for linkage in LINKAGES:
                cfgs.append(dict(metric=metric, window=window,
                                 linkage=linkage, objective="MinRisk"))
    return cfgs


def metric_comparison_configs() -> list:
    """All 8 metrics × window=60 × average × MinRisk."""
    cfgs = []
    for metric in METRICS:
        cfgs.append(dict(metric=metric, window=60,
                         linkage="average", objective="MinRisk"))
    return cfgs


def full_configs() -> list:
    """288 configs: 8 × 4 × 3 × 3."""
    cfgs = []
    for metric, window, linkage, objective in product(METRICS, WINDOWS, LINKAGES, OBJECTIVES):
        cfgs.append(dict(metric=metric, window=window,
                         linkage=linkage, objective=objective))
    return cfgs


# ---------------------------------------------------------------------------
# Equal-weight benchmark
# ---------------------------------------------------------------------------

def equal_weight_returns(returns_df: pd.DataFrame) -> pd.Series:
    n = returns_df.shape[1]
    w = equal_weight(n)
    oos = returns_df.loc[OOS_START:OOS_END]
    return oos.dot(w).rename("EW")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_cumulative(port_series_dict: dict, outpath: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for label, s in port_series_dict.items():
        cum = (1 + s).cumprod()
        ax.plot(cum.index, cum.values, label=label, linewidth=1.4)
    ax.axhline(1.0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title("Exp 5 – Cumulative Returns: HRP variants vs Equal Weight", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Cumulative Return")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", outpath)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(full: bool = False) -> None:
    logger.info("=== Experiment 5: HRP Portfolio ===")
    returns_df = load_returns_panel()
    logger.info("Returns panel: %s → %s  (%d assets, %d days)",
                returns_df.index[0].date(), returns_df.index[-1].date(),
                returns_df.shape[1], returns_df.shape[0])

    # Build config list
    cfgs = core_configs()
    # add metric comparison (avoid duplicates with core)
    existing = {(c["metric"], c["window"], c["linkage"], c["objective"]) for c in cfgs}
    for c in metric_comparison_configs():
        key = (c["metric"], c["window"], c["linkage"], c["objective"])
        if key not in existing:
            cfgs.append(c)
            existing.add(key)

    if full:
        logger.info("Running FULL grid (288 configs) …")
        cfgs = full_configs()
    else:
        logger.info("Running core + metric-comparison grid (%d configs) …", len(cfgs))

    results_df = run_grid(returns_df, cfgs)

    out_csv = RESULTS / "exp5_hrp_performance.csv"
    results_df.to_csv(out_csv, index=False)
    logger.info("Saved %s", out_csv)

    # ── Cumulative return plot ──────────────────────────────────────────────
    ew_rets = equal_weight_returns(returns_df)

    # Pick W1 and W2 best configs (by Sharpe) from 240-window average-MinRisk
    plot_series = {"Equal_Weight": ew_rets}

    for metric in ["W1", "W2"]:
        for window in [60, 240]:
            label = f"{metric}_w{window}_avg_MR"
            cfg_key = (metric, window, "average", "MinRisk")
            port_rets, _ = hrp_backtest_group(
                returns_df, metric=metric, window=window,
                linkage="average", objective="MinRisk",
            )
            plot_series[label] = port_rets

    # Add Pearson_angular for reference
    for metric in ["Pearson_angular", "Spearman_angular"]:
        port_rets, _ = hrp_backtest_group(
            returns_df, metric=metric, window=60,
            linkage="average", objective="MinRisk",
        )
        plot_series[f"{metric}_w60_avg_MR"] = port_rets

    plot_cumulative(
        plot_series,
        str(RESULTS / "exp5_hrp_cumulative_returns.png"),
    )

    # ── Summary print ──────────────────────────────────────────────────────
    summary_cols = ["label", "metric", "window", "linkage", "objective",
                    "Sharpe", "Sortino", "MaxDD", "UPI", "Ann_Ret", "Ann_Vol"]
    summary_cols = [c for c in summary_cols if c in results_df.columns]
    top = results_df.sort_values("Sharpe", ascending=False).head(10)
    print("\n=== Top-10 HRP configs by Sharpe ===")
    print(top[summary_cols].to_string(index=False))

    logger.info("=== Experiment 5 complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment 5 – HRP Portfolio")
    parser.add_argument("--full", action="store_true",
                        help="Run full 288-config grid (slow)")
    args = parser.parse_args()
    main(full=args.full)
