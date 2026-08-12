"""
Hierarchical Risk Parity (HRP) implementation.

Supports three objectives (MinRisk, ERC, Sharpe) × eight distance metrics
× three linkage schemes.  Custom bisection is implemented from scratch
following de Prado (2016); skfolio-based HRP is also exposed.
"""

import logging
import warnings

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from scipy.stats import kendalltau, spearmanr, wasserstein_distance

logger = logging.getLogger(__name__)

METRICS = [
    "W1", "W2", "Manhattan", "Euclidean", "Chebyshev",
    "Pearson_angular", "Spearman_angular", "Kendall_angular",
]
LINKAGES = ["single", "complete", "average"]
OBJECTIVES = ["MinRisk", "ERC", "Sharpe"]


# ---------------------------------------------------------------------------
# Distance matrix computation
# ---------------------------------------------------------------------------

def _w2_pair(x: np.ndarray, y: np.ndarray) -> float:
    """2-Wasserstein distance between two 1-D empirical distributions."""
    xs = np.sort(x)
    ys = np.sort(y)
    return float(np.sqrt(np.mean((xs - ys) ** 2)))


def _angular(rho: float) -> float:
    rho = np.clip(rho, -1.0, 1.0)
    return float(np.sqrt(0.5 * (1.0 - rho)))


def compute_distance_matrix(returns_window: np.ndarray, metric: str) -> np.ndarray:
    """
    Compute an n×n pairwise distance matrix from a (T × n) returns window.

    Parameters
    ----------
    returns_window : ndarray of shape (T, n)
    metric : one of METRICS

    Returns
    -------
    D : ndarray of shape (n, n), symmetric with zero diagonal
    """
    T, n = returns_window.shape
    D = np.zeros((n, n), dtype=np.float64)

    if metric in ("Manhattan", "Euclidean", "Chebyshev"):
        from scipy.spatial.distance import cdist
        order = {"Manhattan": "cityblock", "Euclidean": "euclidean",
                 "Chebyshev": "chebyshev"}
        D = cdist(returns_window.T, returns_window.T, metric=order[metric])

    elif metric == "W1":
        for i in range(n):
            for j in range(i + 1, n):
                d = wasserstein_distance(returns_window[:, i], returns_window[:, j])
                D[i, j] = D[j, i] = d

    elif metric == "W2":
        for i in range(n):
            for j in range(i + 1, n):
                d = _w2_pair(returns_window[:, i], returns_window[:, j])
                D[i, j] = D[j, i] = d

    elif metric == "Pearson_angular":
        corr = np.corrcoef(returns_window.T)
        for i in range(n):
            for j in range(i + 1, n):
                d = _angular(corr[i, j])
                D[i, j] = D[j, i] = d

    elif metric == "Spearman_angular":
        for i in range(n):
            for j in range(i + 1, n):
                rho, _ = spearmanr(returns_window[:, i], returns_window[:, j])
                d = _angular(rho if not np.isnan(rho) else 0.0)
                D[i, j] = D[j, i] = d

    elif metric == "Kendall_angular":
        for i in range(n):
            for j in range(i + 1, n):
                tau, _ = kendalltau(returns_window[:, i], returns_window[:, j])
                d = _angular(tau if not np.isnan(tau) else 0.0)
                D[i, j] = D[j, i] = d

    else:
        raise ValueError(f"Unknown metric '{metric}'. Choose from {METRICS}.")

    # ensure symmetry and zero diagonal
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2.0
    return D


# ---------------------------------------------------------------------------
# HRP helpers
# ---------------------------------------------------------------------------

def _cluster_var(cov: np.ndarray, cluster: list) -> float:
    """Variance of the equal-weight portfolio within a cluster."""
    idx = np.array(cluster)
    c = cov[np.ix_(idx, idx)]
    w = np.ones(len(idx)) / len(idx)
    return float(w @ c @ w)


def _cluster_sharpe(cov: np.ndarray, mu: np.ndarray, cluster: list) -> float:
    """Sharpe of the equal-weight portfolio within a cluster (rf=0)."""
    var = _cluster_var(cov, cluster)
    if var <= 0:
        return 0.0
    mean_ret = float(np.mean(mu[np.array(cluster)]))
    return mean_ret / np.sqrt(var)


def _recursive_bisection_minrisk(cov: np.ndarray,
                                  sorted_idx: np.ndarray) -> np.ndarray:
    """
    Standard de Prado HRP recursive bisection (inverse cluster variance).

    Returns weights indexed by the *original* asset positions in sorted_idx.
    The returned array has length n = len(sorted_idx), where
    result[k] is the weight of asset sorted_idx[k].
    """
    n = len(sorted_idx)
    weights = np.ones(n, dtype=np.float64)
    clusters = [list(range(n))]   # positions within sorted_idx

    while clusters:
        new_clusters = []
        for cluster in clusters:
            if len(cluster) == 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]

            # real asset indices
            left_assets = [sorted_idx[k] for k in left]
            right_assets = [sorted_idx[k] for k in right]

            left_var = _cluster_var(cov, left_assets)
            right_var = _cluster_var(cov, right_assets)

            denom = left_var + right_var
            alpha = 1.0 - left_var / denom if denom > 0 else 0.5

            for k in left:
                weights[k] *= alpha
            for k in right:
                weights[k] *= (1.0 - alpha)

            if len(left) > 1:
                new_clusters.append(left)
            if len(right) > 1:
                new_clusters.append(right)
        clusters = new_clusters

    # re-map weights back to original asset indices
    w_out = np.zeros(cov.shape[0], dtype=np.float64)
    for pos, asset in enumerate(sorted_idx):
        w_out[asset] = weights[pos]
    w_out /= w_out.sum()
    return w_out


def _recursive_bisection_sharpe(cov: np.ndarray, mu: np.ndarray,
                                  sorted_idx: np.ndarray) -> np.ndarray:
    """
    Sharpe-modified HRP bisection.

    alpha = sharpe_right / (sharpe_left + sharpe_right)
    is the fraction allocated to the RIGHT sub-cluster.
    Falls back to MinRisk when Sharpe is undefined.
    """
    n = len(sorted_idx)
    weights = np.ones(n, dtype=np.float64)
    clusters = [list(range(n))]

    while clusters:
        new_clusters = []
        for cluster in clusters:
            if len(cluster) == 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]

            left_assets = [sorted_idx[k] for k in left]
            right_assets = [sorted_idx[k] for k in right]

            sl = _cluster_sharpe(cov, mu, left_assets)
            sr = _cluster_sharpe(cov, mu, right_assets)
            denom = abs(sl) + abs(sr)

            if denom > 1e-12:
                alpha_right = abs(sr) / denom   # fraction for right
            else:
                # fall back to MinRisk
                lv = _cluster_var(cov, left_assets)
                rv = _cluster_var(cov, right_assets)
                dv = lv + rv
                alpha_right = 1.0 - lv / dv if dv > 0 else 0.5

            alpha_left = 1.0 - alpha_right
            for k in left:
                weights[k] *= alpha_left
            for k in right:
                weights[k] *= alpha_right

            if len(left) > 1:
                new_clusters.append(left)
            if len(right) > 1:
                new_clusters.append(right)
        clusters = new_clusters

    w_out = np.zeros(cov.shape[0], dtype=np.float64)
    for pos, asset in enumerate(sorted_idx):
        w_out[asset] = weights[pos]
    w_out /= w_out.sum()
    return w_out


def _erc_weights(cov: np.ndarray) -> np.ndarray:
    """
    Equal Risk Contribution (ERC) weights via the log-barrier formulation.

    Minimises  0.5 * w @ Cov @ w − (1/n) * Σ log(w_i)  over w > 0,
    then normalises.  Unique convex solution → equal risk contributions.
    """
    n = cov.shape[0]

    def objective(w):
        if np.any(w <= 0):
            return 1e20
        return 0.5 * float(w @ cov @ w) - (1.0 / n) * float(np.sum(np.log(w)))

    def gradient(w):
        return (cov @ w) - 1.0 / (n * w)

    vol = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    w0 = (1.0 / vol) / np.sum(1.0 / vol)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = minimize(
            objective, w0, jac=gradient, method="L-BFGS-B",
            bounds=[(1e-10, None)] * n,
            options={"maxiter": 5000, "ftol": 1e-16, "gtol": 1e-10},
        )

    if result.success or (result.x > 0).all():
        w = np.clip(result.x, 0, None)
        if w.sum() > 1e-10:
            return w / w.sum()

    logger.debug("ERC optimization failed; falling back to 1/N")
    return np.ones(n) / n


# ---------------------------------------------------------------------------
# Quasi-diagonalisation via hierarchical clustering
# ---------------------------------------------------------------------------

def _quasi_diag(distance_matrix: np.ndarray,
                linkage_method: str = "average") -> np.ndarray:
    """
    Apply hierarchical clustering + optimal leaf ordering.

    Returns sorted_idx: 1-D array of asset indices in quasi-diagonal order.
    """
    n = distance_matrix.shape[0]
    if n == 1:
        return np.array([0])

    condensed = squareform(distance_matrix, checks=False)
    Z = linkage(condensed, method=linkage_method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            Z_ord = optimal_leaf_ordering(Z, condensed)
        except Exception:
            Z_ord = Z
    return leaves_list(Z_ord).astype(int)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def hrp_weights(
    returns_window: np.ndarray,
    distance_matrix: np.ndarray,
    linkage_method: str = "average",
    objective: str = "MinRisk",
) -> np.ndarray:
    """
    Compute HRP portfolio weights.

    Parameters
    ----------
    returns_window : ndarray (T, n)  – trailing daily log-returns
    distance_matrix : ndarray (n, n) – precomputed pairwise distances
    linkage_method : 'single' | 'complete' | 'average'
    objective : 'MinRisk' | 'ERC' | 'Sharpe'

    Returns
    -------
    w : ndarray (n,), sums to 1, all ≥ 0
    """
    n = returns_window.shape[1]
    cov = np.cov(returns_window.T).astype(np.float64)
    if n == 1:
        return np.array([1.0])

    # ensure PSD
    cov = (cov + cov.T) / 2.0
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() < 0:
        cov += (-eigvals.min() + 1e-8) * np.eye(n)

    sorted_idx = _quasi_diag(distance_matrix, linkage_method)

    if objective == "MinRisk":
        return _recursive_bisection_minrisk(cov, sorted_idx)

    elif objective == "ERC":
        return _erc_weights(cov)

    elif objective == "Sharpe":
        mu = returns_window.mean(axis=0).astype(np.float64)
        return _recursive_bisection_sharpe(cov, mu, sorted_idx)

    else:
        raise ValueError(f"Unknown objective '{objective}'. Choose from {OBJECTIVES}.")


def hrp_weights_skfolio(
    returns_window: np.ndarray,
    linkage_method: str = "average",
) -> np.ndarray:
    """
    Thin wrapper around skfolio HierarchicalRiskParity for cross-validation.
    Uses Pearson correlation distance and MinRisk objective internally.

    Returns
    -------
    w : ndarray (n,)
    """
    try:
        from skfolio.optimization import HierarchicalRiskParity
        from skfolio.cluster import HierarchicalClustering
        from skfolio.distance import PearsonDistance

        model = HierarchicalRiskParity(
            distance_estimator=PearsonDistance(),
            hierarchical_clustering_estimator=HierarchicalClustering(
                linkage_method=linkage_method
            ),
        )
        model.fit(returns_window)
        return np.array(model.weights_)
    except Exception as exc:
        logger.warning("skfolio HRP failed (%s); falling back to custom MinRisk.", exc)
        D = compute_distance_matrix(returns_window, "Pearson_angular")
        return hrp_weights(returns_window, D, linkage_method, "MinRisk")
