"""
Regime-conditional portfolio performance analysis.

Regimes
-------
- Pandemic Shock : 2020-01-01 – 2020-12-31
- Reflation      : 2021-01-01 – 2021-12-31
- QT Cycle       : 2022-01-01 – 2023-06-30
- Full OOS       : 2020-01-01 – 2023-06-30
"""

from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.portfolio_utils import compute_metrics, max_drawdown, sharpe_ratio, sortino_ratio

REGIMES: Dict[str, Tuple[str, str]] = {
    "Pandemic\nShock":  ("2020-01-01", "2020-12-31"),
    "Reflation":        ("2021-01-01", "2021-12-31"),
    "QT Cycle":         ("2022-01-01", "2023-06-30"),
    "Full OOS":         ("2020-01-01", "2023-06-30"),
}

REGIME_KEYS = list(REGIMES.keys())


def slice_regime(returns: pd.Series, start: str, end: str) -> pd.Series:
    """Slice a return series to [start, end] inclusive."""
    mask = (returns.index >= pd.Timestamp(start)) & \
           (returns.index <= pd.Timestamp(end))
    return returns.loc[mask]


def regime_metrics(
    strategy_returns: Dict[str, pd.Series],
    metric: str = "Sharpe",
) -> pd.DataFrame:
    """
    Build a (strategies × regimes) DataFrame of a chosen metric.

    Parameters
    ----------
    strategy_returns : dict {name: pd.Series of daily returns}
    metric           : 'Sharpe' | 'MaxDD' | 'Sortino'

    Returns
    -------
    pd.DataFrame  shape (n_strategies, n_regimes)
    """
    fn = {"Sharpe": sharpe_ratio, "MaxDD": max_drawdown, "Sortino": sortino_ratio}[metric]

    rows = {}
    for name, rets in strategy_returns.items():
        row = {}
        for regime_name, (start, end) in REGIMES.items():
            sliced = slice_regime(rets, start, end)
            row[regime_name] = fn(sliced)
        rows[name] = row

    return pd.DataFrame(rows).T  # strategies as rows, regimes as columns


def full_regime_table(
    strategy_returns: Dict[str, pd.Series],
) -> pd.DataFrame:
    """
    Build a multi-index DataFrame with all three metrics across all regimes.
    Rows: strategies, Columns: MultiIndex (metric, regime).
    """
    metrics = ["Sharpe", "MaxDD", "Sortino"]
    frames = {m: regime_metrics(strategy_returns, m) for m in metrics}
    combined = pd.concat(frames, axis=1)  # MultiIndex columns: (metric, regime)
    return combined


def plot_regime_heatmap(
    df: pd.DataFrame,
    title: str,
    outpath: str,
    fmt: str = ".2f",
    cmap: str = "RdYlGn",
    center: float = 0.0,
) -> None:
    """
    Plot a heatmap of (strategies × regimes) for a single metric.

    Parameters
    ----------
    df      : DataFrame with strategies as rows, regimes as columns
    title   : plot title
    outpath : file path to save PNG
    """
    fig, ax = plt.subplots(figsize=(max(8, len(df.columns) * 2), max(4, len(df) * 0.7)))
    sns.heatmap(
        df.astype(float),
        annot=True, fmt=fmt, cmap=cmap, center=center,
        linewidths=0.5, linecolor="white",
        ax=ax, cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
