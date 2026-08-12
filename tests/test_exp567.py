"""
Tests for Experiments 5, 6, and 7.

Covers:
  - HRP weight validity (sum-to-one, non-negative)
  - Risk parity equal risk contributions
  - MV-MinRisk weight validity
  - Performance metric formulae
  - Regime date filtering
  - Backtest coverage of full OOS period
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hrp import (
    LINKAGES,
    METRICS,
    OBJECTIVES,
    compute_distance_matrix,
    hrp_weights,
)
from src.portfolio_utils import (
    OOS_END,
    OOS_START,
    compute_metrics,
    equal_weight,
    max_drawdown,
    mv_min_risk_weights,
    mv_sharpe_weights,
    risk_parity_weights,
    run_rolling_backtest,
    sharpe_ratio,
    sortino_ratio,
)
from src.regime_analysis import REGIMES, slice_regime


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

np.random.seed(42)
N_ASSETS = 10
N_DAYS = 120

_RETURNS = np.random.randn(N_DAYS, N_ASSETS) * 0.01
_RETURNS_DF = pd.DataFrame(
    _RETURNS,
    index=pd.date_range("2019-01-01", periods=N_DAYS, freq="B"),
    columns=[f"A{i}" for i in range(N_ASSETS)],
)
_COV = np.cov(_RETURNS.T).astype(np.float64)


# ---------------------------------------------------------------------------
# HRP weight tests (Exp 5)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("metric", ["W1", "W2", "Pearson_angular"])
@pytest.mark.parametrize("linkage", ["average", "single"])
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_hrp_weights_sum_to_one(metric, linkage, objective):
    """HRP weights must sum to 1 (within float tolerance)."""
    D = compute_distance_matrix(_RETURNS, metric)
    w = hrp_weights(_RETURNS, D, linkage_method=linkage, objective=objective)
    assert abs(w.sum() - 1.0) < 1e-6, f"Weights sum = {w.sum()}"


@pytest.mark.parametrize("metric", ["W1", "W2", "Pearson_angular", "Manhattan"])
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_hrp_weights_nonnegative(metric, objective):
    """All HRP weights must be ≥ 0."""
    D = compute_distance_matrix(_RETURNS, metric)
    w = hrp_weights(_RETURNS, D, objective=objective)
    assert np.all(w >= -1e-9), f"Negative weight found: min={w.min()}"


def test_hrp_weights_shape():
    """Weight vector has correct shape."""
    D = compute_distance_matrix(_RETURNS, "Euclidean")
    w = hrp_weights(_RETURNS, D)
    assert w.shape == (N_ASSETS,)


@pytest.mark.parametrize("metric", METRICS)
def test_distance_matrix_symmetric_zero_diag(metric):
    """Distance matrix is symmetric with zero diagonal."""
    D = compute_distance_matrix(_RETURNS[:60], metric)
    assert D.shape == (N_ASSETS, N_ASSETS), "Wrong shape"
    assert np.allclose(D, D.T, atol=1e-10), "Not symmetric"
    assert np.allclose(np.diag(D), 0.0, atol=1e-10), "Non-zero diagonal"
    assert np.all(D >= -1e-10), "Negative distance"


# ---------------------------------------------------------------------------
# Risk Parity tests (Exp 6)
# ---------------------------------------------------------------------------

def test_risk_parity_equal_risk_contributions():
    """Risk contributions should be approximately equal across all assets."""
    w = risk_parity_weights(_COV)
    rc = w * (_COV @ w)
    rc_norm = rc / rc.sum()
    target = 1.0 / N_ASSETS
    assert np.allclose(rc_norm, target, atol=1e-2), \
        f"RC not equal: max deviation {np.abs(rc_norm - target).max():.4f}"


def test_risk_parity_weights_sum_to_one():
    w = risk_parity_weights(_COV)
    assert abs(w.sum() - 1.0) < 1e-6


def test_risk_parity_weights_nonnegative():
    w = risk_parity_weights(_COV)
    assert np.all(w >= -1e-9)


# ---------------------------------------------------------------------------
# MV-MinRisk tests (Exp 6)
# ---------------------------------------------------------------------------

def test_mv_min_risk_weights_valid():
    """MV-MinRisk weights sum to 1, are ≥ 0, and contain no NaN."""
    w = mv_min_risk_weights(_COV)
    assert not np.any(np.isnan(w)), "NaN in MV-MinRisk weights"
    assert np.all(w >= -1e-9)
    assert abs(w.sum() - 1.0) < 1e-6


def test_mv_min_risk_lower_variance_than_ew():
    """MV-MinRisk portfolio variance ≤ equal-weight portfolio variance."""
    w_mr = mv_min_risk_weights(_COV)
    w_ew = equal_weight(N_ASSETS)
    var_mr = float(w_mr @ _COV @ w_mr)
    var_ew = float(w_ew @ _COV @ w_ew)
    assert var_mr <= var_ew + 1e-8, \
        f"MV-MinRisk variance {var_mr:.6f} > EW variance {var_ew:.6f}"


def test_mv_sharpe_weights_valid():
    mu = _RETURNS.mean(axis=0)
    w = mv_sharpe_weights(_COV, mu)
    assert not np.any(np.isnan(w))
    assert np.all(w >= -1e-9)
    assert abs(w.sum() - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Performance metric tests (Exp 5/6)
# ---------------------------------------------------------------------------

def test_sharpe_ratio_formula():
    """Verify annualisation: Sharpe = (mean * 252) / (std * sqrt(252))."""
    rets = pd.Series(np.random.randn(500) * 0.01)
    expected = (rets.mean() * 252) / (rets.std() * np.sqrt(252))
    computed = sharpe_ratio(rets)
    assert abs(computed - expected) < 1e-10, \
        f"Sharpe mismatch: expected {expected:.6f}, got {computed:.6f}"


def test_sortino_ratio_uses_downside_std():
    """Sortino denominator uses only negative-return std."""
    rets = pd.Series([-0.02, 0.03, -0.01, 0.05, -0.015])
    neg = rets[rets < 0]
    expected = (rets.mean() * 252) / (neg.std() * np.sqrt(252))
    computed = sortino_ratio(rets)
    assert abs(computed - expected) < 1e-10


def test_max_drawdown_negative():
    """Max drawdown must be ≤ 0."""
    rets = pd.Series(np.random.randn(300) * 0.01)
    mdd = max_drawdown(rets)
    assert mdd <= 1e-10, f"Max drawdown is positive: {mdd}"


def test_max_drawdown_known_value():
    """Hand-computed drawdown for a simple sequence."""
    # cum = [1, 1.1, 0.99, 1.05, 0.9, 1.0]  → peak at 1.1, trough 0.9 → DD = (0.9-1.1)/1.1
    prices = np.array([1.0, 1.1, 0.99, 1.05, 0.9, 1.0])
    rets = pd.Series(np.diff(prices) / prices[:-1])
    mdd = max_drawdown(rets)
    expected_dd = (0.9 - 1.1) / 1.1
    assert abs(mdd - expected_dd) < 1e-6, f"Expected {expected_dd:.4f}, got {mdd:.4f}"


def test_compute_metrics_keys():
    """compute_metrics returns all expected keys."""
    rets = pd.Series(np.random.randn(300) * 0.01)
    m = compute_metrics(rets)
    for key in ("Sharpe", "Sortino", "MaxDD", "UPI", "OWR", "Ann_Ret", "Ann_Vol"):
        assert key in m, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# Regime date boundary tests (Exp 7)
# ---------------------------------------------------------------------------

def test_regime_date_boundaries():
    """slice_regime returns only dates within [start, end] inclusive."""
    rets = pd.Series(
        np.random.randn(1000) * 0.01,
        index=pd.date_range("2019-01-01", periods=1000, freq="B"),
    )
    start, end = "2020-03-15", "2020-09-30"
    sliced = slice_regime(rets, start, end)
    assert sliced.index.min() >= pd.Timestamp(start)
    assert sliced.index.max() <= pd.Timestamp(end)


def test_regime_keys_in_regimes_dict():
    """REGIMES dict contains the four expected regime names."""
    expected_snippets = ["Pandemic", "Reflation", "QT", "Full"]
    for snippet in expected_snippets:
        found = any(snippet in k for k in REGIMES)
        assert found, f"Regime containing '{snippet}' not found in REGIMES"


def test_regime_dates_nonoverlapping_exclusive():
    """Pandemic, Reflation, and QT regimes are non-overlapping."""
    date_ranges = []
    for name, (start, end) in REGIMES.items():
        if "Full" in name:
            continue
        date_ranges.append((pd.Timestamp(start), pd.Timestamp(end), name))

    for i in range(len(date_ranges)):
        for j in range(i + 1, len(date_ranges)):
            s1, e1, n1 = date_ranges[i]
            s2, e2, n2 = date_ranges[j]
            overlap = max(0, (min(e1, e2) - max(s1, s2)).days)
            assert overlap <= 0, \
                f"Regimes '{n1}' and '{n2}' overlap by {overlap} days"


# ---------------------------------------------------------------------------
# Backtest coverage tests (Exp 6)
# ---------------------------------------------------------------------------

def test_benchmark_strategies_cover_full_oos():
    """run_rolling_backtest returns returns for the full OOS period."""
    small_df = _RETURNS_DF.copy()
    # Extend to cover OOS period with synthetic data
    oos_dates = pd.date_range(OOS_START, OOS_END, freq="B")
    extra = pd.DataFrame(
        np.random.randn(len(oos_dates), N_ASSETS) * 0.01,
        index=oos_dates,
        columns=_RETURNS_DF.columns,
    )
    full_df = pd.concat([small_df, extra]).sort_index()
    full_df = full_df[~full_df.index.duplicated()]

    w_const = equal_weight(N_ASSETS)
    port_rets, _ = run_rolling_backtest(
        full_df,
        weight_fn=lambda t: w_const,
        window=20,
        start_date=OOS_START,
        end_date=OOS_END,
    )
    assert not port_rets.empty, "Backtest returned empty series"
    assert port_rets.index.min() >= pd.Timestamp(OOS_START)
    assert port_rets.index.max() <= pd.Timestamp(OOS_END)


def test_backtest_no_lookahead():
    """
    With a constant weight function, portfolio returns equal
    the dot product of prior weights × next-day returns.
    """
    np.random.seed(0)
    oos_idx = pd.date_range("2020-01-02", periods=30, freq="B")
    hist_idx = pd.date_range("2019-09-01", periods=80, freq="B")
    all_idx = hist_idx.append(oos_idx)
    df = pd.DataFrame(
        np.random.randn(len(all_idx), 5) * 0.01,
        index=all_idx,
        columns=list("ABCDE"),
    )
    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    port_rets, _ = run_rolling_backtest(
        df, lambda t: w, window=20,
        start_date="2020-01-01", end_date="2020-03-31",
    )
    # manually compute
    for date, pr in port_rets.items():
        expected = float(w @ df.loc[date].values)
        assert abs(pr - expected) < 1e-12, \
            f"Look-ahead bias at {date}: got {pr}, expected {expected}"


def test_equal_weight_correct_value():
    """equal_weight(n) returns 1/n for all elements."""
    for n in [1, 5, 30]:
        w = equal_weight(n)
        assert w.shape == (n,)
        assert np.allclose(w, 1.0 / n)
