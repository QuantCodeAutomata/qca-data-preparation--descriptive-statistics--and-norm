"""Explainable-AI analysis module for Experiment 4.

Implements:
  - Global SHAP importance (TreeExplainer, multi-output aggregation)
  - Permutation importance (sklearn)
  - LIME local importance (aggregated over 20 test instances × 30 outputs)
  - Triangulated ranking across all three methods
  - WTI-related feature extraction
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeRegressor

# ── SHAP ──────────────────────────────────────────────────────────────────────

def compute_shap_importance(
    model: DecisionTreeRegressor,
    X_test: np.ndarray,
    feature_names: Sequence[str],
) -> pd.Series:
    """Global SHAP feature importance (mean |SHAP| over test instances and outputs).

    For a multi-output DecisionTreeRegressor, shap_values is a 3-D array
    of shape (n_samples, n_features, n_outputs).  We aggregate by taking
    the mean over samples of the mean over outputs of the absolute SHAP value.

    Returns
    -------
    pd.Series indexed by feature_names, sorted descending.
    """
    explainer = shap.TreeExplainer(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sv = explainer.shap_values(X_test)          # (n_samples, n_features, n_outputs)

    if isinstance(sv, list):
        # Older SHAP: list of (n_samples, n_features) arrays – one per output
        mean_abs = np.mean(np.stack([np.abs(v) for v in sv], axis=-1), axis=-1)
    else:
        # (n_samples, n_features, n_outputs)
        mean_abs = np.mean(np.abs(sv), axis=-1)     # (n_samples, n_features)

    global_importance = np.mean(mean_abs, axis=0)   # (n_features,)
    return (
        pd.Series(global_importance, index=list(feature_names), name="shap_importance")
        .sort_values(ascending=False)
    )


def shap_values_array(
    model: DecisionTreeRegressor,
    X_test: np.ndarray,
) -> np.ndarray:
    """Return raw SHAP array averaged over outputs, shape (n_samples, n_features)."""
    explainer = shap.TreeExplainer(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sv = explainer.shap_values(X_test)

    if isinstance(sv, list):
        return np.mean(np.stack([np.abs(v) for v in sv], axis=-1), axis=-1)
    return np.mean(np.abs(sv), axis=-1)


# ── Permutation importance ─────────────────────────────────────────────────────

def compute_perm_importance(
    model: DecisionTreeRegressor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: Sequence[str],
    n_repeats: int = 5,
    random_state: int = 0,
) -> pd.DataFrame:
    """Permutation importance ranked by mean degradation in neg-RMSE.

    Returns
    -------
    pd.DataFrame with columns ['importance_mean', 'importance_std'],
    index = feature_names, sorted by importance_mean descending.
    """
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    df = pd.DataFrame(
        {
            "importance_mean": result.importances_mean,
            "importance_std":  result.importances_std,
        },
        index=list(feature_names),
    ).sort_values("importance_mean", ascending=False)
    df.index.name = "feature"
    return df


# ── LIME ──────────────────────────────────────────────────────────────────────

def compute_lime_importance(
    model: DecisionTreeRegressor,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: Sequence[str],
    n_outputs: int,
    n_instances: int = 20,
    num_samples: int = 500,
    random_state: int = 0,
) -> pd.Series:
    """Aggregate LIME feature importance over random test instances and outputs.

    For each (instance, output) pair a LIME linear model is fitted and the
    absolute weights are accumulated.  The final score is the average |weight|
    over all (instance, output) pairs.

    Returns
    -------
    pd.Series indexed by feature_names, sorted descending.
    """
    from lime.lime_tabular import LimeTabularExplainer  # local import for speed

    n_features = len(feature_names)
    feat_names  = list(feature_names)

    lime_exp = LimeTabularExplainer(
        X_train,
        feature_names=feat_names,
        mode="regression",
        random_state=random_state,
    )

    rng          = np.random.default_rng(random_state)
    test_indices = rng.choice(
        len(X_test), size=min(n_instances, len(X_test)), replace=False
    )

    weights  = np.zeros(n_features, dtype=np.float64)
    n_calls  = 0

    for t_idx in test_indices:
        x_row = X_test[t_idx]

        for out_idx in range(n_outputs):
            def _predict(X_: np.ndarray, _o: int = out_idx) -> np.ndarray:
                return model.predict(X_)[:, _o]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exp = lime_exp.explain_instance(
                    x_row,
                    _predict,
                    num_features=n_features,
                    num_samples=num_samples,
                    labels=(0,),
                )

            for feat_idx, w in exp.local_exp[0]:
                weights[feat_idx] += abs(w)

            n_calls += 1

    if n_calls > 0:
        weights /= n_calls

    return (
        pd.Series(weights, index=feat_names, name="lime_importance")
        .sort_values(ascending=False)
    )


# ── Triangulated ranking ───────────────────────────────────────────────────────

def triangulate_rankings(
    shap_series:  pd.Series,
    perm_series:  pd.Series,
    lime_series:  pd.Series,
) -> pd.DataFrame:
    """Build a combined rank table from three importance Series.

    Each Series is ranked (rank 1 = most important).  The average rank is
    computed and features are sorted by it.

    Parameters
    ----------
    shap_series   : pd.Series – global SHAP importance (higher = more important)
    perm_series   : pd.Series – permutation importance_mean (higher = more important)
    lime_series   : pd.Series – LIME average |weight| (higher = more important)

    Returns
    -------
    pd.DataFrame with columns shap_rank, perm_rank, lime_rank, avg_rank,
    sorted by avg_rank ascending.
    """
    # Union of indices (some methods might cover slightly different feature sets)
    all_features = list(
        dict.fromkeys(
            list(shap_series.index)
            + list(perm_series.index)
            + list(lime_series.index)
        )
    )

    def _rank(s: pd.Series) -> pd.Series:
        return s.reindex(all_features).fillna(0.0).rank(ascending=False, method="average")

    shap_rank = _rank(shap_series).rename("shap_rank")
    perm_rank = _rank(perm_series).rename("perm_rank")
    lime_rank = _rank(lime_series).rename("lime_rank")

    df = pd.concat([shap_rank, perm_rank, lime_rank], axis=1)
    df["avg_rank"] = df[["shap_rank", "perm_rank", "lime_rank"]].mean(axis=1)
    df.index.name = "feature"
    return df.sort_values("avg_rank")


# ── WTI-related feature extraction ────────────────────────────────────────────

def get_wti_features(feature_names: Sequence[str]) -> list[str]:
    """Return feature names that involve WTI Crude Oil or Brent Crude Oil."""
    keywords = ("WTI Crude Oil", "Brent Crude Oil")
    return [f for f in feature_names if any(k in f for k in keywords)]


def wti_feature_analysis(
    feature_names: Sequence[str],
    shap_series:  pd.Series,
    perm_series:  pd.Series,
    lime_series:  pd.Series,
) -> pd.DataFrame:
    """Subset the triangulated ranking to WTI/Brent-related pairs."""
    tri = triangulate_rankings(shap_series, perm_series, lime_series)
    wti_feats = get_wti_features(feature_names)
    available = [f for f in wti_feats if f in tri.index]
    return tri.loc[available].copy()
