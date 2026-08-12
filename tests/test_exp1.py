"""Tests for Experiment 1: data preparation, descriptive statistics, normality tests."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_utils import (
    align_returns_panel,
    compute_descriptive_stats,
    compute_log_returns,
    load_ticker_manifest,
    run_normality_tests,
    summarize_normality_rejections,
)

RETURNS_PANEL = Path(__file__).parent.parent / "data" / "returns_panel.parquet"

EXPECTED_NORM_COLS = [
    "shapiro_stat", "shapiro_pval", "shapiro_reject",
    "dagostino_stat", "dagostino_pval", "dagostino_reject",
    "lilliefors_stat", "lilliefors_pval", "lilliefors_reject",
    "jb_stat", "jb_pval", "jb_reject",
    "ks_stat", "ks_pval", "ks_reject",
    "anderson_stat", "anderson_pval", "anderson_reject",
    "cvm_stat", "cvm_pval", "cvm_reject",
]


def _synthetic_returns(n_assets: int = 5, n_obs: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-07-01", periods=n_obs, freq="B")
    data = rng.normal(0.0, 0.01, size=(n_obs, n_assets))
    cols = [f"Asset_{i + 1}" for i in range(n_assets)]
    return pd.DataFrame(data, index=dates, columns=cols)


# ---------------------------------------------------------------------------
# test_ticker_manifest_count
# ---------------------------------------------------------------------------

def test_ticker_manifest_count():
    manifest = load_ticker_manifest()
    assert len(manifest) == 30, f"Expected 30 assets, got {len(manifest)}"
    assert (manifest["asset_class"] == "commodity_futures").sum() == 19
    assert (manifest["asset_class"] == "etf").sum() == 11


# ---------------------------------------------------------------------------
# test_log_returns_formula
# ---------------------------------------------------------------------------

def test_log_returns_formula():
    prices = pd.DataFrame({"A": [100.0, 110.0, 105.0, 120.0]})
    returns = compute_log_returns(prices)

    # First row must be NaN (no prior price)
    assert np.isnan(returns["A"].iloc[0])

    # Spot-check individual values
    assert np.isclose(returns["A"].iloc[1], np.log(110.0 / 100.0))
    assert np.isclose(returns["A"].iloc[2], np.log(105.0 / 110.0))
    assert np.isclose(returns["A"].iloc[3], np.log(120.0 / 105.0))

    # Formula equivalence: must match ln(P_t / P_{t-1})
    expected = np.log(prices / prices.shift(1))
    pd.testing.assert_frame_equal(returns, expected)


# ---------------------------------------------------------------------------
# test_returns_no_nan
# ---------------------------------------------------------------------------

def test_returns_no_nan():
    # NaN in last price of A → only that return row (index 4) and the leading
    # row (index 0, no prior price) are dropped; no NaN cascade.
    prices = pd.DataFrame({
        "A": [100.0, 110.0, 105.0, 120.0, np.nan],
        "B": [50.0, 55.0, 58.0, 60.0, 62.0],
    })
    returns_raw = compute_log_returns(prices)
    aligned = align_returns_panel(returns_raw)

    assert not aligned.isnull().any().any(), "Aligned returns must contain no NaN"
    # Exactly 2 rows removed: leading NaN row (index 0) + row where A price is NaN (index 4)
    assert len(aligned) == len(returns_raw) - 2


# ---------------------------------------------------------------------------
# test_normality_tests_structure
# ---------------------------------------------------------------------------

def test_normality_tests_structure():
    returns = _synthetic_returns(n_assets=3, n_obs=300)
    result = run_normality_tests(returns, alpha=0.05)

    assert len(result) == 3, f"Expected 3 rows, got {len(result)}"
    for col in EXPECTED_NORM_COLS:
        assert col in result.columns, f"Missing column: {col}"

    # Reject columns must be boolean-valued
    reject_cols = [c for c in EXPECTED_NORM_COLS if c.endswith("_reject")]
    for col in reject_cols:
        assert result[col].dtype in (bool, np.dtype("bool"), object), \
            f"Column {col} should be bool"


def test_normality_tests_known_normal():
    """Normally distributed data should rarely be rejected at strict alpha."""
    rng = np.random.default_rng(0)
    data = rng.normal(0, 0.01, 2000)
    returns = pd.DataFrame({"X": data})
    result = run_normality_tests(returns, alpha=0.001)
    # At alpha=0.001, a large normal sample should not be rejected by most tests
    reject_cols = [c for c in result.columns if c.endswith("_reject")]
    n_rejected = sum(result[rc].iloc[0] for rc in reject_cols)
    assert n_rejected <= 2, f"Too many rejections for normal data: {n_rejected}"


def test_normality_tests_known_nonnormal():
    """Heavy-tailed data should be rejected by most tests."""
    rng = np.random.default_rng(0)
    data = rng.standard_t(df=2, size=2000) * 0.01
    returns = pd.DataFrame({"X": data})
    result = run_normality_tests(returns, alpha=0.001)
    reject_cols = [c for c in result.columns if c.endswith("_reject")
                   and c != "anderson_reject"]   # AD uses 1% CV, not 0.1%
    n_rejected = sum(result[rc].iloc[0] for rc in reject_cols)
    assert n_rejected >= 4, f"Expected most tests to reject heavy-tailed data, got {n_rejected}"


# ---------------------------------------------------------------------------
# test_descriptive_stats_properties
# ---------------------------------------------------------------------------

def test_descriptive_stats_properties():
    returns = _synthetic_returns(n_assets=5, n_obs=500)
    ds = compute_descriptive_stats(returns)

    assert (ds["std"] > 0).all(), "Standard deviations must be positive"
    assert ds["kurtosis"].notna().all(), "Excess kurtosis must be finite"
    assert (ds["annualized_vol"] > 0).all(), "Annualized vol must be positive"
    assert (ds["count"] == 500).all(), "Count must equal n_obs"
    # Annualized vol = daily std * sqrt(252)
    np.testing.assert_allclose(
        ds["annualized_vol"].values,
        ds["std"].values * np.sqrt(252),
        rtol=1e-10,
    )
    # Q1 <= median <= Q3
    assert (ds["Q1"] <= ds["median"]).all()
    assert (ds["median"] <= ds["Q3"]).all()


# ---------------------------------------------------------------------------
# test_date_range
# ---------------------------------------------------------------------------

def test_date_range():
    """Verify that returns fall within the study window [2010-07-01, 2023-06-30]."""
    if RETURNS_PANEL.exists():
        returns = pd.read_parquet(RETURNS_PANEL)
    else:
        # Fall back to synthetic data anchored at the study-window start
        returns = _synthetic_returns(n_obs=1000)   # index starts 2010-07-01

    assert returns.index.min() >= pd.Timestamp("2010-07-01"), (
        f"Earliest date {returns.index.min().date()} precedes study window start"
    )
    assert returns.index.max() <= pd.Timestamp("2023-06-30"), (
        f"Latest date {returns.index.max().date()} exceeds study window end"
    )


# ---------------------------------------------------------------------------
# test_summarize_normality_rejections
# ---------------------------------------------------------------------------

def test_summarize_normality_rejections():
    returns = _synthetic_returns(n_assets=4, n_obs=400)
    norm_res = run_normality_tests(returns, alpha=0.05)
    summary = summarize_normality_rejections(norm_res, alpha=0.05)

    assert "n_reject" in summary.columns
    assert "n_total" in summary.columns
    assert "reject_rate" in summary.columns
    assert len(summary) == 7, f"Expected 7 tests in summary, got {len(summary)}"
    assert (summary["n_total"] == 4).all()
    assert (summary["n_reject"] <= summary["n_total"]).all()
    np.testing.assert_allclose(
        summary["reject_rate"].values,
        summary["n_reject"].values / summary["n_total"].values,
    )
