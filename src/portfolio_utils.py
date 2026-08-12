"""
Portfolio analytics, benchmark strategies, and data loading utilities.

Performance metrics
-------------------
- sharpe_ratio, sortino_ratio, max_drawdown, upi, owr, compute_metrics

Benchmark weight functions
--------------------------
- equal_weight, risk_parity_weights, mv_min_risk_weights, mv_sharpe_weights

Backtest engine
---------------
- run_rolling_backtest  – no look-ahead, daily rebalance
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)

_MANIFEST = Path(__file__).parent / "ticker_manifest.json"
_PARQUET = Path(__file__).parent.parent / "data" / "returns_panel.parquet"

OOS_START = "2020-01-01"
OOS_END = "2023-06-30"
DOWNLOAD_START = "2010-07-01"
DOWNLOAD_END = "2023-06-30"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _download_returns() -> pd.DataFrame:
    """Download prices from Yahoo Finance and compute log-returns."""
    import yfinance as yf

    with open(_MANIFEST) as f:
        manifest = json.load(f)

    symbols = [t["yahoo_symbol"] for t in manifest]
    names = [t["paper_name"] for t in manifest]
    field_map = {t["yahoo_symbol"]: t["price_field_used"] for t in manifest}

    logger.info("Downloading %d tickers from Yahoo Finance …", len(symbols))
    raw = yf.download(
        symbols,
        start=DOWNLOAD_START,
        end=DOWNLOAD_END,
        auto_adjust=False,
        progress=False,
    )

    # Build price panel: prefer per-ticker price_field_used
    price_panels = []
    for sym, name in zip(symbols, names):
        field = field_map[sym]
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                px = raw[(field, sym)]
            else:
                px = raw[field]
        except KeyError:
            # fallback
            for alt in ("Adj Close", "Close"):
                try:
                    px = raw[(alt, sym)] if isinstance(raw.columns, pd.MultiIndex) else raw[alt]
                    break
                except KeyError:
                    continue
        px = px.rename(name).astype(np.float64)
        price_panels.append(px)

    prices = pd.concat(price_panels, axis=1)
    prices = prices.ffill().dropna(how="all")

    log_returns = np.log(prices / prices.shift(1)).dropna(how="all")
    # Drop rows where >25% of assets are missing
    log_returns = log_returns[log_returns.isna().mean(axis=1) < 0.25]
    log_returns = log_returns.fillna(0.0)
    return log_returns.astype(np.float64)


def load_returns_panel(force_download: bool = False) -> pd.DataFrame:
    """
    Load the returns panel, downloading and caching if necessary.

    Returns
    -------
    pd.DataFrame  shape (T, 30), daily log-returns, DatetimeIndex
    """
    if not force_download and _PARQUET.exists():
        logger.info("Loading returns panel from %s", _PARQUET)
        return pd.read_parquet(_PARQUET)

    logger.info("Returns panel not found; downloading from Yahoo Finance …")
    returns = _download_returns()
    _PARQUET.parent.mkdir(parents=True, exist_ok=True)
    returns.to_parquet(_PARQUET)
    logger.info("Saved to %s", _PARQUET)
    return returns


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def sharpe_ratio(returns: pd.Series, ann: int = 252) -> float:
    """Annualised Sharpe ratio (rf = 0)."""
    if returns.empty or returns.std() == 0:
        return np.nan
    return float(returns.mean() * ann / (returns.std() * np.sqrt(ann)))


def sortino_ratio(returns: pd.Series, ann: int = 252) -> float:
    """Annualised Sortino ratio (rf = 0)."""
    if returns.empty:
        return np.nan
    neg = returns[returns < 0]
    if neg.empty or neg.std() == 0:
        return np.nan
    dd = neg.std() * np.sqrt(ann)
    return float(returns.mean() * ann / dd)


def max_drawdown(returns: pd.Series) -> float:
    """Maximum drawdown (negative value, e.g. −0.35 for 35% drawdown)."""
    if returns.empty:
        return np.nan
    cum = (1.0 + returns).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    return float(dd.min())


def upi(returns: pd.Series, ann: int = 252) -> float:
    """Ulcer Performance Index = annualised_return / ulcer_index."""
    if returns.empty:
        return np.nan
    cum = (1.0 + returns).cumprod()
    peak = cum.cummax()
    drawdown_pct = ((cum - peak) / peak) * 100.0
    ulcer_idx = float(np.sqrt(np.mean(drawdown_pct ** 2)))
    if ulcer_idx < 1e-10:
        return np.nan
    ann_ret = float((cum.iloc[-1]) ** (ann / len(returns)) - 1.0)
    return ann_ret / ulcer_idx


def owr(returns: pd.Series) -> float:
    """
    Outlier Win Ratio: count(outlier gains) / count(outlier losses).
    Outlier = |r| > 2 * std(r).
    """
    if returns.empty:
        return np.nan
    threshold = 2.0 * returns.std()
    wins = (returns > threshold).sum()
    losses = (returns < -threshold).sum()
    if losses == 0:
        return np.nan
    return float(wins / losses)


def compute_metrics(returns: pd.Series) -> Dict[str, float]:
    """Return dict of all performance metrics."""
    return {
        "Sharpe":  sharpe_ratio(returns),
        "Sortino": sortino_ratio(returns),
        "MaxDD":   max_drawdown(returns),
        "UPI":     upi(returns),
        "OWR":     owr(returns),
        "Ann_Ret": float(returns.mean() * 252),
        "Ann_Vol": float(returns.std() * np.sqrt(252)),
    }


# ---------------------------------------------------------------------------
# Weight functions for benchmark strategies
# ---------------------------------------------------------------------------

def equal_weight(n: int) -> np.ndarray:
    """1/N weights."""
    return np.ones(n, dtype=np.float64) / n


def risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    """
    Risk Parity (ERC) weights via the log-barrier (Spinu 2013) formulation.

    Minimises  0.5 * w @ Cov @ w − (1/n) * Σ log(w_i)
    over w > 0, then normalises to sum(w) = 1.  This is a strictly
    convex unconstrained programme whose unique solution yields equal
    risk contributions.
    """
    n = cov.shape[0]

    def objective(w):
        if np.any(w <= 0):
            return 1e20
        return 0.5 * float(w @ cov @ w) - (1.0 / n) * float(np.sum(np.log(w)))

    def gradient(w):
        return (cov @ w) - 1.0 / (n * w)

    # Inverse-volatility initialisation (better than equal-weight for ERC)
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    w0 = (1.0 / vol) / np.sum(1.0 / vol)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(
            objective, w0, jac=gradient, method="L-BFGS-B",
            bounds=[(1e-10, None)] * n,
            options={"maxiter": 5000, "ftol": 1e-16, "gtol": 1e-10},
        )

    if res.success or (res.x > 0).all():
        w = np.clip(res.x, 0, None)
        if w.sum() > 1e-10:
            return w / w.sum()

    logger.debug("Risk Parity opt failed (fun=%.2e); fallback 1/N", res.fun)
    return np.ones(n) / n


def mv_min_risk_weights(cov: np.ndarray) -> np.ndarray:
    """MV Min-Risk weights via cvxpy CLARABEL."""
    import cvxpy as cp

    n = cov.shape[0]
    Sigma = cov.astype(np.float64)
    w = cp.Variable(n)
    prob = cp.Problem(
        cp.Minimize(cp.quad_form(w, Sigma)),
        [cp.sum(w) == 1, w >= 0],
    )
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
        if prob.status in ("optimal", "optimal_inaccurate") and w.value is not None:
            wv = np.clip(w.value, 0, None)
            return wv / wv.sum()
    except Exception as exc:
        logger.debug("MV-MinRisk failed: %s", exc)
    return np.ones(n) / n


def mv_sharpe_weights(cov: np.ndarray, mu: np.ndarray, rf: float = 0.0) -> np.ndarray:
    """
    MV Max-Sharpe weights via cvxpy CLARABEL (Tobin separation).

    Solves: min 0.5 y @ Sigma @ y  s.t.  y @ (mu-rf) = 1, y >= 0
    Then w = y / sum(y).
    Falls back to 1/N if mu <= rf everywhere or optimization fails.
    """
    import cvxpy as cp

    n = cov.shape[0]
    excess = (mu - rf).astype(np.float64)

    if np.all(excess <= 0):
        logger.debug("All excess returns non-positive; fallback 1/N for MV-Sharpe")
        return np.ones(n) / n

    Sigma = cov.astype(np.float64)
    y = cp.Variable(n)
    prob = cp.Problem(
        cp.Minimize(cp.quad_form(y, Sigma)),
        [y @ excess == 1, y >= 0],
    )
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
        if prob.status in ("optimal", "optimal_inaccurate") and y.value is not None:
            yv = np.clip(y.value, 0, None)
            if yv.sum() > 1e-10:
                return yv / yv.sum()
    except Exception as exc:
        logger.debug("MV-Sharpe failed: %s", exc)
    return np.ones(n) / n


# ---------------------------------------------------------------------------
# Generic rolling backtest engine
# ---------------------------------------------------------------------------

def run_rolling_backtest(
    returns_df: pd.DataFrame,
    weight_fn: Callable[[pd.DataFrame], np.ndarray],
    window: int = 60,
    start_date: str = OOS_START,
    end_date: str = OOS_END,
    prev_weights: Optional[np.ndarray] = None,
    log_failures: bool = False,
) -> tuple:
    """
    Run a daily-rebalancing rolling backtest.

    Parameters
    ----------
    returns_df   : (T, n) DataFrame of daily log-returns
    weight_fn    : callable(trailing_returns_df) → ndarray(n,)
    window       : look-back window in trading days
    start_date   : first date weights are computed (applied to t+1 return)
    end_date     : last date of realised portfolio return
    prev_weights : initial weights if optimisation fails on first day

    Returns
    -------
    port_returns : pd.Series  – daily portfolio returns
    weights_df   : pd.DataFrame – daily weights (on the day they are *applied*)
    """
    n = returns_df.shape[1]
    w0 = prev_weights if prev_weights is not None else np.ones(n) / n

    all_dates = returns_df.index
    oos_mask = (all_dates >= pd.Timestamp(start_date)) & \
               (all_dates <= pd.Timestamp(end_date))
    oos_dates = all_dates[oos_mask]

    port_ret_list = []
    w_list = []
    current_w = w0.copy()

    for date in oos_dates:
        iloc = returns_df.index.get_loc(date)
        if iloc < window:
            # not enough history
            port_ret_list.append((date, float(current_w @ returns_df.iloc[iloc].values)))
            w_list.append(current_w.copy())
            continue

        trailing = returns_df.iloc[iloc - window: iloc]
        try:
            new_w = weight_fn(trailing)
            if new_w is None or np.any(np.isnan(new_w)) or not np.isfinite(new_w).all():
                raise ValueError("Weight function returned invalid weights")
            current_w = new_w
        except Exception as exc:
            if log_failures:
                logger.warning("Weight fn failed at %s: %s; keeping prior weights", date, exc)

        r = float(current_w @ returns_df.loc[date].values)
        port_ret_list.append((date, r))
        w_list.append(current_w.copy())

    if not port_ret_list:
        return pd.Series(dtype=float), pd.DataFrame(dtype=float)

    dates_out, rets_out = zip(*port_ret_list)
    port_returns = pd.Series(rets_out, index=pd.DatetimeIndex(dates_out), name="portfolio")
    weights_df = pd.DataFrame(
        w_list, index=pd.DatetimeIndex(dates_out),
        columns=returns_df.columns,
    )
    return port_returns, weights_df
