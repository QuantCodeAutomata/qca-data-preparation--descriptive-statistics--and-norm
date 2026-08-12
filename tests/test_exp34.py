"""Tests for Experiments 3 and 4 (features, forecasting, XAI).

All tests use synthetic data so no network downloads are needed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

# ── Project root on path ───────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.features import (
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
    TEST_START,
    TEST_END,
    _bb_width,
    _rsi,
    asset_names,
    build_Xy,
    compute_raw_features,
    compute_rolling_dist_features,
    compute_technical_features,
    pair_names,
    split_Xy,
)
from src.forecasting import rmse, mae, run_optuna_study
from src.xai import (
    compute_perm_importance,
    compute_shap_importance,
    get_wti_features,
    triangulate_rankings,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_returns(n_days: int = 300, n_assets: int = 30, seed: int = 42) -> pd.DataFrame:
    """Synthetic daily log-returns for testing."""
    rng   = np.random.default_rng(seed)
    dates = pd.bdate_range("2009-01-02", periods=n_days)
    data  = rng.normal(0.0, 0.01, (n_days, n_assets))
    names = asset_names()[:n_assets]
    return pd.DataFrame(data, index=dates, columns=names, dtype=np.float64)


def _make_returns_with_full_history(seed: int = 0) -> pd.DataFrame:
    """Returns panel spanning the full train/val/test range for split tests."""
    rng   = np.random.default_rng(seed)
    dates = pd.bdate_range("2009-01-02", "2023-06-30")
    n     = len(dates)
    data  = rng.normal(0.0, 0.01, (n, 30))
    names = asset_names()
    return pd.DataFrame(data, index=dates, columns=names, dtype=np.float64)


# ── Test 1: Raw feature shape ─────────────────────────────────────────────────

def test_raw_features_shape():
    """Raw features must have shape (T, 30) and names prefixed with 'ret_'."""
    returns_df     = _make_returns(n_days=100, n_assets=30)
    X, feat_names  = compute_raw_features(returns_df)

    assert X.shape == (100, 30), f"Expected (100, 30), got {X.shape}"
    assert len(feat_names) == 30
    assert all(n.startswith("ret_") for n in feat_names)
    assert X.dtypes.unique().tolist() == [np.float64]


def test_raw_features_values_match_returns():
    """Raw feature values at each date must equal the corresponding return."""
    returns_df    = _make_returns(n_days=50)
    X, feat_names = compute_raw_features(returns_df)

    col0_ret  = returns_df.iloc[:, 0].values
    col0_feat = X.iloc[:, 0].values
    np.testing.assert_array_almost_equal(col0_ret, col0_feat)


# ── Test 2: Technical indicators – RSI bounds ─────────────────────────────────

def test_technical_indicators_rsi_bounds():
    """RSI values must lie within [0, 100] wherever non-NaN."""
    returns_df = _make_returns(n_days=200)
    s          = returns_df.iloc[:, 0]
    rsi_vals   = _rsi(s, period=14).dropna()

    assert len(rsi_vals) > 0, "No valid RSI values produced"
    assert rsi_vals.min() >= 0.0,   f"RSI below 0: {rsi_vals.min()}"
    assert rsi_vals.max() <= 100.0, f"RSI above 100: {rsi_vals.max()}"


def test_technical_indicators_rsi_all_assets():
    """RSI in [0, 100] for all 30 assets."""
    returns_df  = _make_returns(n_days=200)
    X, _        = compute_technical_features(returns_df)
    rsi_cols    = [c for c in X.columns if c.startswith("rsi14_")]
    rsi_vals    = X[rsi_cols].values
    valid       = rsi_vals[~np.isnan(rsi_vals)]
    assert valid.min() >= 0.0
    assert valid.max() <= 100.0


# ── Test 3: No lookahead in features ─────────────────────────────────────────

def test_no_lookahead_in_features():
    """Features at date t must equal features when the series is truncated to t.

    Test: compute technical features on the full series and on the first T rows;
    the last row of the truncated result must equal row T-1 of the full result.
    """
    returns_df = _make_returns(n_days=150)
    T_check    = 100   # check at this index (0-based)

    # Full-series features
    X_full, _  = compute_technical_features(returns_df)

    # Truncated to T_check+1 rows
    X_trunc, _ = compute_technical_features(returns_df.iloc[: T_check + 1])

    row_full  = X_full.iloc[T_check].values
    row_trunc = X_trunc.iloc[-1].values

    # NaN positions must be identical
    np.testing.assert_array_equal(np.isnan(row_full), np.isnan(row_trunc))

    # Non-NaN values must match
    mask = ~np.isnan(row_full)
    np.testing.assert_array_almost_equal(row_full[mask], row_trunc[mask], decimal=10)


def test_no_lookahead_distance_features():
    """Rolling distance features at t must equal features from truncated series at t."""
    returns_df = _make_returns(n_days=120)
    metric, window = "W1", 20
    T_check = 60

    feat_full, _  = compute_rolling_dist_features(returns_df, metric, window), None
    feat_full     = compute_rolling_dist_features(returns_df, metric, window)
    feat_trunc    = compute_rolling_dist_features(
        returns_df.iloc[: T_check + 1], metric, window
    )

    row_full  = feat_full.iloc[T_check].values
    row_trunc = feat_trunc.iloc[-1].values

    valid = ~np.isnan(row_full)
    assert valid.sum() > 0
    np.testing.assert_array_almost_equal(row_full[valid], row_trunc[valid], decimal=8)


# ── Test 4: Train / val / test date boundaries ────────────────────────────────

def test_train_val_test_split_dates():
    """Train/val/test splits must respect the defined date boundaries."""
    returns_df = _make_returns_with_full_history()
    X, y, _   = build_Xy("raw", returns_df, data_dir=None)
    split      = split_Xy(X, y)

    tr = split["train"]
    va = split["val"]
    te = split["test"]

    assert tr["idx"].min() >= pd.Timestamp(TRAIN_START), "train start too early"
    assert tr["idx"].max() <= pd.Timestamp(TRAIN_END),   "train end too late"
    assert va["idx"].min() >= pd.Timestamp(VAL_START),   "val start too early"
    assert va["idx"].max() <= pd.Timestamp(VAL_END),     "val end too late"
    assert te["idx"].min() >= pd.Timestamp(TEST_START),  "test start too early"
    assert te["idx"].max() <= pd.Timestamp(TEST_END),    "test end too late"

    # No overlap between splits
    tr_set = set(tr["idx"].astype(str))
    va_set = set(va["idx"].astype(str))
    te_set = set(te["idx"].astype(str))
    assert tr_set.isdisjoint(va_set), "Train and val overlap"
    assert tr_set.isdisjoint(te_set), "Train and test overlap"
    assert va_set.isdisjoint(te_set), "Val and test overlap"


def test_split_non_empty():
    """Each split must contain at least one row when the history is long enough."""
    returns_df = _make_returns_with_full_history()
    X, y, _    = build_Xy("raw", returns_df, data_dir=None)
    split      = split_Xy(X, y)

    for name, s in split.items():
        assert len(s["X"]) > 0, f"{name} split is empty"
        assert len(s["y"]) > 0, f"{name} y is empty"


# ── Test 5: Bollinger Band width non-negative ─────────────────────────────────

def test_bollinger_width_positive():
    """Bollinger Band width must be ≥ 0 wherever non-NaN."""
    returns_df = _make_returns(n_days=200)
    s          = returns_df.iloc[:, 0]
    widths     = _bb_width(s, window=20, k=2.0).dropna()

    assert len(widths) > 0
    assert (widths >= 0.0).all(), f"Negative width found: {widths.min()}"


def test_bollinger_width_all_assets():
    """Bollinger width ≥ 0 for all 30 assets."""
    returns_df = _make_returns(n_days=200)
    X, _       = compute_technical_features(returns_df)
    bb_cols    = [c for c in X.columns if c.startswith("bbw20_")]
    bb_vals    = X[bb_cols].values
    valid      = bb_vals[~np.isnan(bb_vals)]
    assert (valid >= 0.0).all(), f"Min BB width = {valid.min()}"


# ── Test 6: SHAP importances non-negative ─────────────────────────────────────

def test_shap_importances_nonnegative():
    """Mean |SHAP| importances must all be ≥ 0."""
    rng = np.random.default_rng(0)
    X   = rng.normal(0, 1, (200, 8)).astype(np.float64)
    y   = rng.normal(0, 1, (200, 3)).astype(np.float64)

    model = DecisionTreeRegressor(max_depth=4, random_state=0)
    model.fit(X, y)

    feat_names = [f"f{i}" for i in range(8)]
    shap_vals  = compute_shap_importance(model, X[:50], feat_names)

    assert (shap_vals.values >= 0.0).all(), "Negative SHAP importance found"
    assert len(shap_vals) == 8


def test_shap_importances_sum_positive():
    """At least some SHAP importances must be > 0 for a fitted model."""
    rng = np.random.default_rng(1)
    X   = rng.normal(0, 1, (200, 5)).astype(np.float64)
    y   = X[:, 0:1] + rng.normal(0, 0.1, (200, 1))  # first feature is predictive

    model = DecisionTreeRegressor(max_depth=3, random_state=0)
    model.fit(X, y)

    feat_names = [f"f{i}" for i in range(5)]
    shap_vals  = compute_shap_importance(model, X[:50], feat_names)

    assert shap_vals.sum() > 0, "All SHAP importances are zero"


# ── Test 7: Permutation importance structure ──────────────────────────────────

def test_perm_importance_returns_ranking():
    """Permutation importance must return a DataFrame with correct shape and columns."""
    rng = np.random.default_rng(2)
    X   = rng.normal(0, 1, (150, 6)).astype(np.float64)
    y   = rng.normal(0, 1, (150, 4)).astype(np.float64)

    model = DecisionTreeRegressor(max_depth=3, random_state=0)
    model.fit(X, y)

    feat_names = [f"feat_{i}" for i in range(6)]
    perm_df    = compute_perm_importance(
        model, X[:50], y[:50], feat_names, n_repeats=2, random_state=0
    )

    assert isinstance(perm_df, pd.DataFrame)
    assert "importance_mean" in perm_df.columns
    assert "importance_std"  in perm_df.columns
    assert len(perm_df) == 6
    assert list(perm_df.index) == sorted(feat_names, key=lambda f: -perm_df.loc[f, "importance_mean"])


def test_perm_importance_predictive_feature_ranks_high():
    """A highly predictive feature should rank near the top."""
    rng = np.random.default_rng(3)
    n   = 300
    X   = rng.normal(0, 1, (n, 5)).astype(np.float64)
    # Output depends strongly on feature 0
    y   = (X[:, 0:1] * 2.0 + rng.normal(0, 0.05, (n, 1))).astype(np.float64)

    model = DecisionTreeRegressor(max_depth=6, random_state=0)
    model.fit(X, y)

    feat_names = [f"f{i}" for i in range(5)]
    perm_df    = compute_perm_importance(
        model, X, y, feat_names, n_repeats=3, random_state=0
    )

    top_feature = perm_df.index[0]
    assert top_feature == "f0", (
        f"Expected 'f0' to rank first but got '{top_feature}'. "
        f"Ranking: {list(perm_df.index)}"
    )


# ── Test 8: Feature names contain WTI pairs ──────────────────────────────────

def test_feature_names_wti_pairs():
    """For W1_240, feature names must include the WTI–Brent pair."""
    names        = pair_names("W1", 240)
    wti_features = get_wti_features(names)

    wti_brent = "W1_240_WTI Crude Oil_Brent Crude Oil"
    assert wti_brent in names, f"Expected '{wti_brent}' in pair_names"
    assert len(wti_features) > 0, "No WTI-related features found"

    # WTI pairs: (30-1) pairs involving WTI Crude Oil = 29 pairs
    # Brent pairs: 28 new pairs (excluding the WTI–Brent pair already counted)
    # Total: 29 + 28 = 57; get_wti_features checks for both strings
    assert len(wti_features) >= 29, (
        f"Expected >= 29 WTI-related features, got {len(wti_features)}"
    )


def test_feature_names_pair_count():
    """W1_20 must have exactly C(30,2)=435 pair features."""
    names = pair_names("W1", 20)
    assert len(names) == 435, f"Expected 435 pairs, got {len(names)}"


def test_feature_names_unique():
    """All pair names must be unique."""
    names = pair_names("Manhattan", 60)
    assert len(names) == len(set(names)), "Duplicate pair names found"


# ── Test 9: Distance features shape and range ─────────────────────────────────

def test_distance_features_shape():
    """Rolling distance features must have 435 columns."""
    returns_df = _make_returns(n_days=80)
    feat_df    = compute_rolling_dist_features(returns_df, "W1", 20)

    assert feat_df.shape[0] == 80
    assert feat_df.shape[1] == 435
    assert feat_df.index.equals(returns_df.index)


def test_distance_features_non_negative_w1():
    """W1 distances are always ≥ 0."""
    returns_df = _make_returns(n_days=60)
    feat_df    = compute_rolling_dist_features(returns_df, "W1", 20)
    valid      = feat_df.values[~np.isnan(feat_df.values)]
    assert (valid >= 0.0).all(), f"Negative W1 distance found: {valid.min()}"


def test_distance_features_non_negative_w2():
    """W2 distances are always ≥ 0."""
    returns_df = _make_returns(n_days=60)
    feat_df    = compute_rolling_dist_features(returns_df, "W2", 20)
    valid      = feat_df.values[~np.isnan(feat_df.values)]
    assert (valid >= 0.0).all()


def test_angular_distance_in_0_1():
    """Angular (Pearson) distances must lie in [0, 1]."""
    returns_df = _make_returns(n_days=60)
    feat_df    = compute_rolling_dist_features(returns_df, "Pearson_angular", 20)
    valid      = feat_df.values[~np.isnan(feat_df.values)]
    assert (valid >= 0.0).all(), f"Negative angular distance: {valid.min()}"
    assert (valid <= 1.0).all(), f"Angular distance > 1: {valid.max()}"


# ── Test 10: Triangulated ranking ────────────────────────────────────────────

def test_triangulate_rankings_structure():
    """Triangulated ranking must contain required columns and be sorted."""
    features = ["a", "b", "c", "d"]
    shap_s = pd.Series([0.5, 0.3, 0.2, 0.1], index=features, name="shap_importance")
    perm_s = pd.Series([0.4, 0.1, 0.3, 0.2], index=features, name="importance_mean")
    lime_s = pd.Series([0.2, 0.4, 0.1, 0.3], index=features, name="lime_importance")

    tri = triangulate_rankings(shap_s, perm_s, lime_s)

    assert "shap_rank" in tri.columns
    assert "perm_rank" in tri.columns
    assert "lime_rank" in tri.columns
    assert "avg_rank" in tri.columns
    assert tri.index.name == "feature"

    # Sorted ascending by avg_rank
    assert list(tri["avg_rank"]) == sorted(tri["avg_rank"].tolist())


# ── Test 11: Metric helpers ───────────────────────────────────────────────────

def test_rmse_zero_for_perfect_prediction():
    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert rmse(y, y) == 0.0


def test_mae_zero_for_perfect_prediction():
    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert mae(y, y) == 0.0


def test_rmse_known_value():
    y_true = np.array([[0.0, 2.0]])
    y_pred = np.array([[1.0, 1.0]])
    expected = 1.0  # sqrt(mean([1, 1])) = 1.0
    np.testing.assert_almost_equal(rmse(y_true, y_pred), expected)


# ── Test 12: Technical feature count ─────────────────────────────────────────

def test_technical_feature_count():
    """compute_technical_features must return exactly 5 × n_assets features."""
    returns_df  = _make_returns(n_days=100, n_assets=30)
    X, feat_names = compute_technical_features(returns_df)
    assert X.shape[1] == 150, f"Expected 150 technical features, got {X.shape[1]}"
    assert len(feat_names) == 150

    # Each indicator must appear once per asset
    for prefix in ["sma5_", "sma10_", "sma20_", "rsi14_", "bbw20_"]:
        count = sum(1 for n in feat_names if n.startswith(prefix))
        assert count == 30, f"Indicator {prefix} has {count} features (expected 30)"


# ── Test 13: build_Xy aligned index ──────────────────────────────────────────

def test_build_Xy_target_is_next_day():
    """y at row t must equal returns at date t+1."""
    returns_df   = _make_returns(n_days=50)
    X, y, _      = build_Xy("raw", returns_df, data_dir=None)

    # For raw features, X.iloc[t] should be returns at X.index[t]
    # y.iloc[t] should be returns at X.index[t+1]
    t = 10
    date_t   = X.index[t]
    date_tp1 = X.index[t + 1]

    expected_y = returns_df.loc[date_tp1].values
    actual_y   = y.iloc[t].values

    # Remove "target_" prefix effects – just check the values match
    np.testing.assert_array_almost_equal(actual_y, expected_y, decimal=10)


def test_build_Xy_X_y_same_length():
    """X and y returned by build_Xy must have the same number of rows."""
    returns_df = _make_returns(n_days=80)
    X, y, feat_names = build_Xy("raw", returns_df, data_dir=None)
    assert len(X) == len(y)
    assert X.index.equals(y.index)


# ── Test 14: Optuna study returns valid params ────────────────────────────────

def test_optuna_study_returns_valid_params():
    """Optuna study must return a dict with all required hyperparameter keys."""
    rng  = np.random.default_rng(9)
    X    = rng.normal(0, 1, (100, 5)).astype(np.float64)
    y    = rng.normal(0, 1, (100, 2)).astype(np.float64)

    params = run_optuna_study(X[:80], y[:80], X[80:], y[80:],
                              n_trials=3, seed=0)

    required_keys = {
        "max_depth", "min_samples_split", "min_samples_leaf",
        "criterion", "splitter", "max_features",
    }
    assert required_keys <= set(params.keys()), (
        f"Missing keys: {required_keys - set(params.keys())}"
    )
    assert 4 <= params["max_depth"] <= 32
    assert params["criterion"] in ["absolute_error", "squared_error", "friedman_mse"]
    assert params["splitter"] in ["best", "random"]


# ── Test 15: Long-format parquet loading ──────────────────────────────────────

def test_load_distance_features_from_long_parquet(tmp_path):
    """load_distance_features must correctly parse the Exp2 long-format parquet."""
    from src.features import load_distance_features, _exp2_metric_name

    returns_df = _make_returns(n_days=50)
    assets = returns_df.columns.tolist()

    # Build a minimal long-format parquet with W1, window=20
    import itertools
    pairs = list(itertools.combinations(assets[:4], 2))   # just 6 pairs for speed
    dates_sparse = returns_df.index[19::5]                # every 5th date after warmup

    records = []
    for d in dates_sparse:
        for ai, aj in pairs:
            records.append({
                "date": d, "window": 20, "metric": "W1",
                "asset_i": ai, "asset_j": aj, "distance": 0.01,
            })

    long_df = pd.DataFrame(records)
    pq_path = tmp_path / "rolling_distances.parquet"
    long_df.to_parquet(pq_path, index=False)

    feat_df, col_names = load_distance_features(
        returns_df, "W1", 20, data_dir=tmp_path
    )

    # The result contains only the pairs present in the parquet (6 here).
    # In full Exp2 output all 435 pairs are present; partial files return partial data.
    provided_names = {f"W1_20_{ai}_{aj}" for ai, aj in pairs}
    actual_set     = set(col_names)
    assert provided_names.issubset(actual_set), (
        f"Missing pair columns: {provided_names - actual_set}"
    )

    # Forward-fill should have propagated the distances to all trading days
    for cn in list(provided_names)[:2]:
        if cn in feat_df.columns:
            non_nan_count = feat_df[cn].notna().sum()
            assert non_nan_count > len(dates_sparse), (
                f"Forward-fill not working: only {non_nan_count} non-NaN values "
                f"for {len(dates_sparse)} sparse dates"
            )
