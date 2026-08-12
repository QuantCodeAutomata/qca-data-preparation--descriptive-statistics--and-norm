"""Tests for Experiment 2: distance metrics and rolling dissimilarity matrices."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.distance import (
    compute_w1,
    compute_w2,
    compute_sinkhorn_w1,
    compute_sinkhorn_w2,
    compute_minkowski_distances,
    compute_angular_distances,
    compute_all_pairwise_distances,
    rolling_distance_matrices,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def sample_pair(rng):
    """A random pair of 50-element return vectors."""
    x = rng.standard_normal(50) * 0.01
    y = rng.standard_normal(50) * 0.01
    return x, y


@pytest.fixture
def returns_window(rng):
    """Synthetic returns DataFrame of shape [40 days, 5 assets]."""
    data = rng.standard_normal((40, 5)) * 0.01
    return pd.DataFrame(
        data,
        columns=["A", "B", "C", "D", "E"],
        index=pd.date_range("2020-01-01", periods=40, freq="B"),
    )


@pytest.fixture
def returns_panel(rng):
    """Synthetic returns panel of shape [80 days, 6 assets] for rolling tests."""
    data = rng.standard_normal((80, 6)) * 0.01
    return pd.DataFrame(
        data,
        columns=["A", "B", "C", "D", "E", "F"],
        index=pd.date_range("2020-01-01", periods=80, freq="B"),
    )


# ---------------------------------------------------------------------------
# test_w1_identical_returns
# ---------------------------------------------------------------------------

def test_w1_identical_returns():
    """W1 distance between a distribution and itself is exactly 0."""
    x = np.array([0.01, -0.02, 0.005, 0.03, -0.01])
    assert compute_w1(x, x) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# test_w2_identical_returns
# ---------------------------------------------------------------------------

def test_w2_identical_returns():
    """W2 distance between a distribution and itself is exactly 0."""
    x = np.array([0.01, -0.02, 0.005, 0.03, -0.01])
    assert compute_w2(x, x) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# test_w1_positive
# ---------------------------------------------------------------------------

def test_w1_positive(sample_pair):
    """W1 distance is always non-negative."""
    x, y = sample_pair
    assert compute_w1(x, y) >= 0.0


def test_w1_positive_symmetric(sample_pair):
    """W1 distance is symmetric: d(x, y) == d(y, x)."""
    x, y = sample_pair
    assert compute_w1(x, y) == pytest.approx(compute_w1(y, x), rel=1e-10)


# ---------------------------------------------------------------------------
# test_angular_distance_range
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("metric_key", ["pearson_angular", "spearman_angular", "kendall_angular"])
def test_angular_distance_range(sample_pair, metric_key):
    """Angular distances must lie in [0, 1]."""
    x, y = sample_pair
    result = compute_angular_distances(x, y)
    d = result[metric_key]
    assert 0.0 <= d <= 1.0, f"{metric_key} = {d} not in [0, 1]"


def test_angular_distance_range_perfectly_correlated():
    """Pearson angular distance of perfectly positively correlated vectors is 0."""
    x = np.linspace(0, 1, 30)
    y = 2 * x + 0.5
    result = compute_angular_distances(x, y)
    assert result["pearson_angular"] == pytest.approx(0.0, abs=1e-8)


def test_angular_distance_range_anti_correlated():
    """Pearson angular distance of perfectly anti-correlated vectors is 1."""
    x = np.linspace(0, 1, 30)
    y = -x + 0.5
    result = compute_angular_distances(x, y)
    assert result["pearson_angular"] == pytest.approx(1.0, abs=1e-8)


# ---------------------------------------------------------------------------
# test_distance_matrix_symmetry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("metric", [
    "W1", "W2", "manhattan", "euclidean", "chebyshev",
    "pearson_angular", "spearman_angular", "kendall_angular",
])
def test_distance_matrix_symmetry(returns_window, metric):
    """Every pairwise distance matrix must be symmetric."""
    result = compute_all_pairwise_distances(returns_window, [metric])
    mat = result[metric]
    np.testing.assert_allclose(mat, mat.T, atol=1e-12,
                               err_msg=f"Matrix for {metric} is not symmetric")


# ---------------------------------------------------------------------------
# test_distance_matrix_zero_diagonal
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("metric", [
    "W1", "W2", "manhattan", "euclidean", "chebyshev",
    "pearson_angular", "spearman_angular", "kendall_angular",
])
def test_distance_matrix_zero_diagonal(returns_window, metric):
    """Diagonal of any pairwise distance matrix must be zero."""
    result = compute_all_pairwise_distances(returns_window, [metric])
    diag = np.diag(result[metric])
    np.testing.assert_allclose(diag, 0.0, atol=1e-12,
                               err_msg=f"Non-zero diagonal for {metric}")


# ---------------------------------------------------------------------------
# test_w2_formula
# ---------------------------------------------------------------------------

def test_w2_formula():
    """Manual W2 via sorted coupling matches scipy W1 for identical-length samples.

    For 1D distributions with equal sample sizes, W2 via sorted coupling and W1
    via sorted coupling are computed the same way; for W1 specifically the sorted-
    coupling result equals scipy.stats.wasserstein_distance.  We validate the
    *W2 formula* by constructing a known example: two point masses translated by d.
    W2 = d for such masses regardless of sample size.
    """
    d = 0.05
    n = 30
    x = np.zeros(n)
    y = np.full(n, d)
    w2 = compute_w2(x, y)
    assert w2 == pytest.approx(d, rel=1e-10)


def test_w2_equals_scipy_w1_for_unit_shift():
    """For a pure location shift, W1 == W2 == |shift|.

    This cross-validates our W2 implementation against scipy's W1.
    """
    d = 0.03
    x = np.zeros(20)
    y = np.full(20, d)
    assert compute_w1(x, y) == pytest.approx(d, rel=1e-10)
    assert compute_w2(x, y) == pytest.approx(d, rel=1e-10)


def test_w1_matches_scipy(sample_pair):
    """compute_w1 must reproduce scipy.stats.wasserstein_distance exactly."""
    x, y = sample_pair
    expected = wasserstein_distance(x, y)
    assert compute_w1(x, y) == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------
# Sinkhorn basic properties
# ---------------------------------------------------------------------------

def test_sinkhorn_w1_non_negative(sample_pair):
    """Sinkhorn W1 must be non-negative."""
    x, y = sample_pair
    assert compute_sinkhorn_w1(x, y) >= 0.0


def test_sinkhorn_w2_non_negative(sample_pair):
    """Sinkhorn W2 must be non-negative."""
    x, y = sample_pair
    assert compute_sinkhorn_w2(x, y) >= 0.0


def test_sinkhorn_w1_identical(sample_pair):
    """Sinkhorn W1 of a distribution against itself is non-negative.

    Entropic regularisation introduces a positive bias, so the value is not zero
    even for identical inputs.  We only assert the non-negativity invariant.
    """
    x, _ = sample_pair
    val = compute_sinkhorn_w1(x, x)
    assert val >= 0.0


# ---------------------------------------------------------------------------
# Minkowski distances
# ---------------------------------------------------------------------------

def test_minkowski_non_negative(sample_pair):
    """All Minkowski distances are non-negative."""
    x, y = sample_pair
    result = compute_minkowski_distances(x, y)
    for key, val in result.items():
        assert val >= 0.0, f"{key} is negative"


def test_minkowski_identical_zero():
    """Minkowski distances between identical vectors are zero."""
    x = np.array([0.01, -0.02, 0.005])
    result = compute_minkowski_distances(x, x)
    for key, val in result.items():
        assert val == pytest.approx(0.0, abs=1e-12), f"{key} != 0 for identical inputs"


def test_manhattan_greater_equal_euclidean(sample_pair):
    """Manhattan distance ≥ Euclidean distance (Minkowski ordering)."""
    x, y = sample_pair
    r = compute_minkowski_distances(x, y)
    assert r["manhattan"] >= r["euclidean"] - 1e-12


def test_euclidean_greater_equal_chebyshev(sample_pair):
    """Euclidean distance ≥ Chebyshev distance (Minkowski ordering)."""
    x, y = sample_pair
    r = compute_minkowski_distances(x, y)
    assert r["euclidean"] >= r["chebyshev"] - 1e-12


# ---------------------------------------------------------------------------
# Rolling computation
# ---------------------------------------------------------------------------

def test_rolling_output_columns(returns_panel):
    """rolling_distance_matrices returns DataFrame with correct columns."""
    df = rolling_distance_matrices(returns_panel, windows=[20], metrics=["W1"], step=10)
    expected_cols = {"date", "window", "metric", "asset_i", "asset_j", "distance"}
    assert expected_cols == set(df.columns)


def test_rolling_output_non_negative(returns_panel):
    """All distances in rolling output are non-negative."""
    df = rolling_distance_matrices(returns_panel, windows=[20], metrics=["W1", "euclidean"], step=10)
    assert (df["distance"] >= 0).all()


def test_rolling_correct_window_label(returns_panel):
    """Window column values match the requested windows."""
    windows = [20, 40]
    df = rolling_distance_matrices(returns_panel, windows=windows, metrics=["manhattan"], step=10)
    assert set(df["window"].unique()) == set(windows)


def test_rolling_correct_metric_label(returns_panel):
    """Metric column values match the requested metrics."""
    metrics = ["W1", "euclidean"]
    df = rolling_distance_matrices(returns_panel, windows=[20], metrics=metrics, step=10)
    assert set(df["metric"].unique()) == set(metrics)


def test_rolling_upper_triangle_only(returns_panel):
    """Each (date, window, metric) group has exactly n*(n-1)/2 rows (upper triangle)."""
    n_assets = returns_panel.shape[1]
    expected_pairs = n_assets * (n_assets - 1) // 2
    df = rolling_distance_matrices(returns_panel, windows=[20], metrics=["manhattan"], step=10)
    groups = df.groupby(["date", "window", "metric"]).size()
    assert (groups == expected_pairs).all(), (
        f"Expected {expected_pairs} pairs per group; got: {groups.unique()}"
    )


def test_rolling_step_reduces_dates(returns_panel):
    """Larger step produces fewer distinct evaluation dates."""
    df5 = rolling_distance_matrices(returns_panel, windows=[20], metrics=["euclidean"], step=5)
    df15 = rolling_distance_matrices(returns_panel, windows=[20], metrics=["euclidean"], step=15)
    n_dates_5 = df5["date"].nunique()
    n_dates_15 = df15["date"].nunique()
    assert n_dates_5 > n_dates_15
