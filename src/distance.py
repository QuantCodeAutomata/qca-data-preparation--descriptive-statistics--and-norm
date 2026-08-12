"""Core distance computation module for cross-asset dissimilarity analysis."""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, spearmanr, kendalltau
from scipy.spatial.distance import cityblock, euclidean, chebyshev
import ot


def compute_w1(x: np.ndarray, y: np.ndarray) -> float:
    """Exact 1-Wasserstein distance between two empirical distributions."""
    return float(wasserstein_distance(x, y))


def compute_w2(x: np.ndarray, y: np.ndarray) -> float:
    """Exact 2-Wasserstein distance via sorted coupling.

    For equal-weight 1D empirical measures, sorting gives the optimal coupling.
    When lengths differ, quantile-interpolates to the longer grid.
    """
    xs = np.sort(x)
    ys = np.sort(y)
    if len(xs) != len(ys):
        n = max(len(xs), len(ys))
        t = np.linspace(0.0, 1.0, n)
        xs = np.interp(t, np.linspace(0.0, 1.0, len(xs)), xs)
        ys = np.interp(t, np.linspace(0.0, 1.0, len(ys)), ys)
    return float(np.sqrt(np.mean((xs - ys) ** 2)))


def compute_sinkhorn_w1(x: np.ndarray, y: np.ndarray, reg: float = 0.01) -> float:
    """Sinkhorn-regularised W1 (entropic OT with absolute-value cost)."""
    n, m = len(x), len(y)
    a = np.ones(n) / n
    b = np.ones(m) / m
    M = np.abs(x[:, None] - y[None, :])
    return float(ot.sinkhorn2(a, b, M, reg=reg))


def compute_sinkhorn_w2(x: np.ndarray, y: np.ndarray, reg: float = 0.01) -> float:
    """Sinkhorn-regularised W2 (entropic OT with squared-L2 cost).

    ot.sinkhorn2 returns the transport cost (W2^2 analogue); we take sqrt.
    """
    n, m = len(x), len(y)
    a = np.ones(n) / n
    b = np.ones(m) / m
    M = (x[:, None] - y[None, :]) ** 2
    val = float(ot.sinkhorn2(a, b, M, reg=reg))
    return float(np.sqrt(max(val, 0.0)))


def compute_minkowski_distances(x: np.ndarray, y: np.ndarray) -> dict:
    """Manhattan (L1), Euclidean (L2), and Chebyshev (L∞) distances."""
    return {
        "manhattan": float(cityblock(x, y)),
        "euclidean": float(euclidean(x, y)),
        "chebyshev": float(chebyshev(x, y)),
    }


def compute_angular_distances(x: np.ndarray, y: np.ndarray) -> dict:
    """Pearson, Spearman, and Kendall angular distances in [0, 1]."""
    rho_p = float(np.corrcoef(x, y)[0, 1])
    rho_p = np.clip(rho_p, -1.0, 1.0)

    rho_s = float(spearmanr(x, y).statistic)
    rho_s = np.clip(rho_s, -1.0, 1.0)

    rho_k = float(kendalltau(x, y).statistic)
    rho_k = np.clip(rho_k, -1.0, 1.0)

    return {
        "pearson_angular": float(np.sqrt(0.5 * (1.0 - rho_p))),
        "spearman_angular": float(np.sqrt(0.5 * (1.0 - rho_s))),
        "kendall_angular": float(np.sqrt(0.5 * (1.0 - rho_k))),
    }


# ---------------------------------------------------------------------------
# Pairwise matrix computation
# ---------------------------------------------------------------------------

_VALID_METRICS = {
    "W1", "W2", "sinkhorn_W1", "sinkhorn_W2",
    "manhattan", "euclidean", "chebyshev",
    "pearson_angular", "spearman_angular", "kendall_angular",
}


def _single_pair_distance(x: np.ndarray, y: np.ndarray, metric: str) -> float:
    """Dispatch a single metric computation for one asset pair."""
    if metric == "W1":
        return compute_w1(x, y)
    if metric == "W2":
        return compute_w2(x, y)
    if metric == "sinkhorn_W1":
        return compute_sinkhorn_w1(x, y)
    if metric == "sinkhorn_W2":
        return compute_sinkhorn_w2(x, y)
    if metric == "manhattan":
        return float(cityblock(x, y))
    if metric == "euclidean":
        return float(euclidean(x, y))
    if metric == "chebyshev":
        return float(chebyshev(x, y))
    if metric == "kendall_angular":
        rho_k = np.clip(float(kendalltau(x, y).statistic), -1.0, 1.0)
        return float(np.sqrt(0.5 * (1.0 - rho_k)))
    raise ValueError(f"Unknown metric: '{metric}'. Valid: {sorted(_VALID_METRICS)}")


def compute_all_pairwise_distances(
    returns_window: pd.DataFrame,
    metrics: list,
) -> dict:
    """Compute all pairwise distance matrices for a set of metrics.

    Parameters
    ----------
    returns_window : DataFrame of shape [n_days, n_assets]
        Window of log returns; rows are time, columns are assets.
    metrics : list of str
        Metric names drawn from ``_VALID_METRICS``.

    Returns
    -------
    dict
        Mapping metric name → symmetric np.ndarray of shape [n_assets, n_assets]
        with zeros on the diagonal.
    """
    arr = returns_window.values.astype(float)
    n_assets = arr.shape[1]
    result = {m: np.zeros((n_assets, n_assets)) for m in metrics}

    # --- vectorised precomputation for correlation-based metrics ---
    precomputed: set = set()

    if "pearson_angular" in metrics:
        corr_p = np.corrcoef(arr.T)
        np.clip(corr_p, -1.0, 1.0, out=corr_p)
        mat_p = np.sqrt(np.clip(0.5 * (1.0 - corr_p), 0.0, None))
        np.fill_diagonal(mat_p, 0.0)   # guard against float rounding on diagonal
        result["pearson_angular"] = mat_p
        precomputed.add("pearson_angular")

    if "spearman_angular" in metrics:
        raw = spearmanr(arr).statistic
        if np.ndim(raw) == 0:
            # Two-column edge case: build explicit 2×2 matrix
            v = float(raw)
            corr_s = np.array([[1.0, v], [v, 1.0]])
        else:
            corr_s = np.asarray(raw, dtype=float)
        np.clip(corr_s, -1.0, 1.0, out=corr_s)
        mat_s = np.sqrt(np.clip(0.5 * (1.0 - corr_s), 0.0, None))
        np.fill_diagonal(mat_s, 0.0)   # guard against float rounding on diagonal
        result["spearman_angular"] = mat_s
        precomputed.add("spearman_angular")

    # --- pairwise loop for remaining metrics ---
    pairwise_metrics = [m for m in metrics if m not in precomputed]
    if not pairwise_metrics:
        return result

    triu_i, triu_j = np.triu_indices(n_assets, k=1)
    for k in range(len(triu_i)):
        i, j = int(triu_i[k]), int(triu_j[k])
        x, y = arr[:, i], arr[:, j]
        for metric in pairwise_metrics:
            d = _single_pair_distance(x, y, metric)
            result[metric][i, j] = d
            result[metric][j, i] = d

    return result


# ---------------------------------------------------------------------------
# Rolling computation
# ---------------------------------------------------------------------------

def rolling_distance_matrices(
    returns: pd.DataFrame,
    windows: list,
    metrics: list,
    step: int = 5,
) -> pd.DataFrame:
    """Compute rolling cross-asset pairwise distance matrices.

    For computational efficiency, distances are evaluated only every ``step``
    trading days within each rolling window horizon.

    Parameters
    ----------
    returns : DataFrame of shape [n_dates, n_assets]
        Daily log-return panel; index is DatetimeIndex.
    windows : list of int
        Rolling window sizes in trading days.
    metrics : list of str
        Distance metrics to compute.
    step : int
        Stride between evaluated dates (default 5 ≈ weekly).

    Returns
    -------
    DataFrame
        Long-format with columns
        [date, window, metric, asset_i, asset_j, distance].
        Only upper-triangle pairs are included (asset_i < asset_j lexicographically
        by column position).
    """
    assets = returns.columns.tolist()
    n_assets = len(assets)
    triu_i, triu_j = np.triu_indices(n_assets, k=1)
    n_pairs = len(triu_i)
    asset_i_labels = [assets[i] for i in triu_i]
    asset_j_labels = [assets[j] for j in triu_j]

    records = []
    for window in windows:
        end_indices = range(window - 1, len(returns), step)
        for idx in end_indices:
            date = returns.index[idx]
            window_data = returns.iloc[idx - window + 1: idx + 1]
            dist_matrices = compute_all_pairwise_distances(window_data, metrics)
            for metric, mat in dist_matrices.items():
                vals = mat[triu_i, triu_j]
                records.extend(
                    (date, window, metric, asset_i_labels[k], asset_j_labels[k], float(vals[k]))
                    for k in range(n_pairs)
                )

    return pd.DataFrame(
        records,
        columns=["date", "window", "metric", "asset_i", "asset_j", "distance"],
    )
