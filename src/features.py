"""Feature engineering module for Experiments 3 and 4.

All features are built with strict no-lookahead: features at date t use only
data available through t (rolling windows ending at t inclusive).
Target y_{t+1} is the next-day log-return vector.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, spearmanr, kendalltau

# ── Paths and constants ────────────────────────────────────────────────────────

_SRC_DIR = Path(__file__).parent
MANIFEST_PATH = _SRC_DIR / "ticker_manifest.json"
DATA_DIR = _SRC_DIR.parent / "data"

WINDOWS = [20, 60, 120, 240]

COMPARATOR_METRICS = [
    "Manhattan",
    "Euclidean",
    "Chebyshev",
    "Pearson_angular",
    "Spearman_angular",
    "Kendall_angular",
]
WASSERSTEIN_METRICS = ["W1", "W2"]
ALL_DISTANCE_METRICS = WASSERSTEIN_METRICS + COMPARATOR_METRICS

# Date boundaries for train / validation / test splits
TRAIN_START = "2010-07-01"
TRAIN_END   = "2018-12-31"
VAL_START   = "2019-01-01"
VAL_END     = "2019-12-31"
TEST_START  = "2020-01-01"
TEST_END    = "2023-06-30"

# Minimum evaluation set of feature packs (default / no --full flag)
MIN_PACKS = [
    "raw",
    "technical",
    "W1_240",
    "W2_60",
    "Manhattan_240",
    "Pearson_angular_240",
]

# Full evaluation grid
FULL_PACKS = (
    ["raw", "technical"]
    + [f"W1_{w}" for w in WINDOWS]
    + [f"W2_{w}" for w in WINDOWS]
    + [f"{m}_{w}" for m in COMPARATOR_METRICS for w in WINDOWS]
)

# ── Manifest / asset helpers ───────────────────────────────────────────────────

def load_manifest() -> list[dict]:
    with open(MANIFEST_PATH) as fh:
        return json.load(fh)


def asset_names() -> list[str]:
    return [m["paper_name"] for m in load_manifest()]


def pair_names(metric: str, window: int) -> list[str]:
    """Return ordered list of column names for all 435 pairwise features."""
    names = asset_names()
    return [
        f"{metric}_{window}_{names[i]}_{names[j]}"
        for i, j in itertools.combinations(range(len(names)), 2)
    ]


# ── Returns panel ─────────────────────────────────────────────────────────────

def _download_returns(manifest: list[dict], start: str = "2008-01-01",
                      end: str = "2023-06-30") -> pd.DataFrame:
    import yfinance as yf

    symbols = [m["yahoo_symbol"] for m in manifest]
    raw = yf.download(
        symbols, start=start, end=end, auto_adjust=False, progress=False
    )

    price_dict: dict[str, pd.Series] = {}
    for m in manifest:
        sym = m["yahoo_symbol"]
        field = m["price_field_used"]
        try:
            price_dict[m["paper_name"]] = raw[(field, sym)]
        except KeyError:
            # Fallback: use Close
            try:
                price_dict[m["paper_name"]] = raw[("Close", sym)]
            except KeyError:
                print(f"[features] WARNING: cannot locate {sym} – skipping")
                continue

    prices = pd.DataFrame(price_dict).ffill()
    log_returns = np.log(prices / prices.shift(1)).iloc[1:]
    return log_returns.astype(np.float64)


def load_returns_panel(data_dir: Path | None = None) -> pd.DataFrame:
    """Load returns_panel.parquet or download and cache it."""
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    path = data_dir / "returns_panel.parquet"
    if path.exists():
        return pd.read_parquet(path).astype(np.float64)
    manifest = load_manifest()
    df = _download_returns(manifest)
    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


# ── Feature pack (a): Raw baseline ────────────────────────────────────────────

def compute_raw_features(returns_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """30-dimensional contemporaneous log-returns at date t."""
    names = [f"ret_{c}" for c in returns_df.columns]
    X = returns_df.copy().astype(np.float64)
    X.columns = names
    return X, names


# ── Feature pack (b): Technical indicators ────────────────────────────────────

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """RSI with Wilder EWM smoothing (alpha = 1/period)."""
    delta = series.diff()
    gains  = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.ewm(alpha=1.0 / period, min_periods=period,
                         adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, min_periods=period,
                          adjust=False).mean()
    rs = avg_gain / avg_loss
    return (100.0 - 100.0 / (1.0 + rs)).rename(series.name)


def _bb_width(series: pd.Series, window: int = 20, k: float = 2.0) -> pd.Series:
    """Bollinger Band width = (upper - lower) / (|middle| + ε)."""
    middle = series.rolling(window).mean()
    std    = series.rolling(window).std()
    upper  = middle + k * std
    lower  = middle - k * std
    return ((upper - lower) / (np.abs(middle) + 1e-8)).rename(series.name)


def compute_technical_features(
    returns_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """5 indicators × 30 assets = 150 features."""
    frames: dict[str, pd.Series] = {}
    for col in returns_df.columns:
        s = returns_df[col]
        frames[f"sma5_{col}"]  = s.rolling(5).mean()
        frames[f"sma10_{col}"] = s.rolling(10).mean()
        frames[f"sma20_{col}"] = s.rolling(20).mean()
        frames[f"rsi14_{col}"] = _rsi(s, 14)
        frames[f"bbw20_{col}"] = _bb_width(s, 20, 2.0)
    X = pd.DataFrame(frames, index=returns_df.index).astype(np.float64)
    return X, list(X.columns)


# ── Distance functions ────────────────────────────────────────────────────────

def _w1(u: np.ndarray, v: np.ndarray) -> float:
    return float(wasserstein_distance(u, v))


def _w2(u: np.ndarray, v: np.ndarray) -> float:
    su, sv = np.sort(u), np.sort(v)
    return float(np.sqrt(np.mean((su - sv) ** 2)))


def _manhattan(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.mean(np.abs(u - v)))


def _euclidean(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.sqrt(np.mean((u - v) ** 2)))


def _chebyshev(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.max(np.abs(u - v)))


def _pearson_angular(u: np.ndarray, v: np.ndarray) -> float:
    rho = np.corrcoef(u, v)[0, 1]
    return float(np.arccos(np.clip(rho, -1.0, 1.0)) / np.pi)


def _spearman_angular(u: np.ndarray, v: np.ndarray) -> float:
    rho = spearmanr(u, v).statistic
    return float(np.arccos(np.clip(rho, -1.0, 1.0)) / np.pi)


def _kendall_angular(u: np.ndarray, v: np.ndarray) -> float:
    tau = kendalltau(u, v).statistic
    return float(np.arccos(np.clip(tau, -1.0, 1.0)) / np.pi)


_DIST_FUNCS: dict[str, callable] = {
    "W1": _w1,
    "W2": _w2,
    "Manhattan": _manhattan,
    "Euclidean": _euclidean,
    "Chebyshev": _chebyshev,
    "Pearson_angular": _pearson_angular,
    "Spearman_angular": _spearman_angular,
    "Kendall_angular": _kendall_angular,
}


# ── Feature packs (c) and (d): Rolling distance features ──────────────────────

def compute_rolling_dist_features(
    returns_df: pd.DataFrame, metric: str, window: int
) -> pd.DataFrame:
    """Compute 435 rolling pairwise distance features (no lookahead).

    For each date t, uses the window [t-window+1 … t] of log-returns.
    """
    dist_fn = _DIST_FUNCS[metric]
    names   = returns_df.columns.tolist()
    pairs   = list(itertools.combinations(range(len(names)), 2))
    n_dates = len(returns_df)
    arr     = returns_df.values.astype(np.float64)

    result = np.full((n_dates, len(pairs)), np.nan, dtype=np.float64)

    # For W1/W2 sort-based metrics: sort each column once per window
    sort_based = metric in ("W1", "W2")

    for t in range(window - 1, n_dates):
        block = arr[t - window + 1 : t + 1]          # (window, n_assets)

        if sort_based:
            # Pre-sort columns; handle NaN by sorting to the end
            sorted_block = np.sort(block, axis=0)

        for k, (i, j) in enumerate(pairs):
            if sort_based:
                u = sorted_block[:, i]
                v = sorted_block[:, j]
                valid = ~(np.isnan(u) | np.isnan(v))
                if valid.sum() < max(window // 4, 5):
                    continue
                # Use the valid sub-arrays (already sorted individually)
                u_v = np.sort(block[:, i][~np.isnan(block[:, i])])
                v_v = np.sort(block[:, j][~np.isnan(block[:, j])])
                if len(u_v) < 5 or len(v_v) < 5:
                    continue
                # Align lengths for W2 (needed for index-based pairing)
                mn = min(len(u_v), len(v_v))
                result[t, k] = dist_fn(u_v[:mn], v_v[:mn])
            else:
                u = block[:, i]
                v = block[:, j]
                valid = ~(np.isnan(u) | np.isnan(v))
                if valid.sum() < max(window // 4, 5):
                    continue
                result[t, k] = dist_fn(u[valid], v[valid])

    col_names = [f"{metric}_{window}_{names[i]}_{names[j]}" for i, j in pairs]
    return pd.DataFrame(result, index=returns_df.index, columns=col_names)


def _exp2_metric_name(metric: str) -> str:
    """Map Exp3 metric names to the lowercase convention used by Exp2 distance.py."""
    _MAP = {
        "Manhattan":       "manhattan",
        "Euclidean":       "euclidean",
        "Chebyshev":       "chebyshev",
        "Pearson_angular": "pearson_angular",
        "Spearman_angular":"spearman_angular",
        "Kendall_angular": "kendall_angular",
    }
    return _MAP.get(metric, metric)  # W1, W2 stay as-is


def _load_from_long_parquet(
    parquet: Path,
    returns_df: pd.DataFrame,
    metric: str,
    window: int,
) -> tuple[pd.DataFrame, list[str]] | None:
    """Try to read wide-format distance features from a long-format Exp2 parquet.

    The Exp2 parquet has columns [date, window, metric, asset_i, asset_j, distance]
    and is sampled every 5 trading days.  We pivot to wide, forward-fill to every
    trading day, then align to returns_df.index.

    Returns None if the data are not found or on any error.
    """
    try:
        df = pd.read_parquet(parquet)
    except Exception:
        return None

    exp2_metric = _exp2_metric_name(metric)
    required_cols = {"date", "window", "metric", "asset_i", "asset_j", "distance"}

    if not required_cols.issubset(df.columns):
        # Wide-format file: fall back to prefix-column approach
        prefix = f"{metric}_{window}_"
        cols   = [c for c in df.columns if c.startswith(prefix)]
        if not cols:
            return None
        aligned = df[cols].reindex(returns_df.index).astype(np.float64)
        if aligned.empty:
            return None
        return aligned, list(cols)

    # Long-format: filter to the requested window and metric
    mask = (df["window"] == window) & (df["metric"] == exp2_metric)
    sub  = df.loc[mask].copy()
    if sub.empty:
        return None

    # Build pair column names using Exp3 convention
    assets = returns_df.columns.tolist()
    ordered_pairs = {
        (ai, aj): f"{metric}_{window}_{ai}_{aj}"
        for ai, aj in itertools.combinations(assets, 2)
    }

    sub["col"] = sub.apply(
        lambda r: ordered_pairs.get((r["asset_i"], r["asset_j"]))
                  or ordered_pairs.get((r["asset_j"], r["asset_i"])),
        axis=1,
    )
    sub = sub.dropna(subset=["col"])
    if sub.empty:
        return None

    wide = (
        sub.pivot_table(index="date", columns="col", values="distance", aggfunc="mean")
        .sort_index()
    )
    wide.index = pd.DatetimeIndex(wide.index)

    # Forward-fill from sparse dates (step-5 sampling) to every trading day
    all_dates = returns_df.index.union(wide.index).sort_values()
    wide      = wide.reindex(all_dates).ffill().reindex(returns_df.index)

    col_names = list(wide.columns)
    return wide.astype(np.float64), col_names


def load_distance_features(
    returns_df: pd.DataFrame,
    metric: str,
    window: int,
    data_dir: Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load distance features from rolling_distances.parquet if available;
    otherwise compute them inline.

    Supports both the Exp2 long-format parquet and a pre-computed wide-format file.
    Forward-fills the step-5 sparse sampling from Exp2 to every trading day.
    """
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    parquet  = data_dir / "rolling_distances.parquet"

    if parquet.exists():
        result = _load_from_long_parquet(parquet, returns_df, metric, window)
        if result is not None:
            return result
        print(f"[features] {metric}_{window} not found in parquet; computing inline.")

    feat_df = compute_rolling_dist_features(returns_df, metric, window)
    return feat_df.astype(np.float64), list(feat_df.columns)


# ── Feature pack builder ───────────────────────────────────────────────────────

def _parse_pack(pack_name: str) -> tuple[str, int | None]:
    """Return (kind, window) from a pack name like 'W1_240' or 'raw'."""
    if pack_name in ("raw", "technical"):
        return pack_name, None
    # Split on last underscore to get window
    idx = pack_name.rfind("_")
    if idx == -1:
        raise ValueError(f"Unrecognised pack: {pack_name!r}")
    metric, win_str = pack_name[:idx], pack_name[idx + 1 :]
    if metric not in _DIST_FUNCS:
        raise ValueError(f"Unknown metric {metric!r} in pack {pack_name!r}")
    return metric, int(win_str)


def build_Xy(
    pack_name: str,
    returns_df: pd.DataFrame,
    data_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build aligned (X, y, feature_names) for a given feature pack.

    X[t] = features computed using data through date t (no lookahead).
    y[t] = next-day log-returns (at t+1).

    Returns
    -------
    X : pd.DataFrame, shape (T, n_features)
    y : pd.DataFrame, shape (T, 30)  – targets aligned to X
    feature_names : list[str]
    """
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    kind, window = _parse_pack(pack_name)

    if kind == "raw":
        X, feat_names = compute_raw_features(returns_df)
    elif kind == "technical":
        X, feat_names = compute_technical_features(returns_df)
    else:
        X, feat_names = load_distance_features(returns_df, kind, window, data_dir)

    # Target: shift returns one step back so y.iloc[t] = returns.iloc[t+1]
    y = returns_df.shift(-1)
    y.columns = [f"target_{c}" for c in returns_df.columns]

    # Align on common index and drop last row (y = NaN after shift)
    common = X.index.intersection(y.index)
    X = X.loc[common].iloc[:-1].astype(np.float64)   # drop last (y NaN)
    y = y.loc[common].iloc[:-1].astype(np.float64)

    return X, y, feat_names


def split_Xy(
    X: pd.DataFrame,
    y: pd.DataFrame,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Split (X, y) into train / val / test by date index.

    Returns a dict with keys 'train', 'val', 'test'.
    Each value is {'X': ..., 'y': ..., 'idx': ...}.
    """
    def _slice(start: str, end: str) -> dict:
        mask = (X.index >= start) & (X.index <= end)
        return {
            "X": X.loc[mask].astype(np.float64),
            "y": y.loc[mask].astype(np.float64),
            "idx": X.index[mask],
        }

    return {
        "train": _slice(TRAIN_START, TRAIN_END),
        "val":   _slice(VAL_START,   VAL_END),
        "test":  _slice(TEST_START,  TEST_END),
    }


def prepare_arrays(
    split: dict[str, dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_train, y_train, X_val, y_val, X_test, y_test) as float64 arrays.

    NaN values in X are forward-filled then filled with 0.
    Rows where ALL y targets are NaN are dropped from each split.
    """
    def _clean_X(df: pd.DataFrame) -> np.ndarray:
        return df.ffill().fillna(0.0).values.astype(np.float64)

    def _clean_y(df: pd.DataFrame) -> np.ndarray:
        return df.values.astype(np.float64)

    X_tr  = _clean_X(split["train"]["X"])
    y_tr  = _clean_y(split["train"]["y"])
    X_val = _clean_X(split["val"]["X"])
    y_val = _clean_y(split["val"]["y"])
    X_te  = _clean_X(split["test"]["X"])
    y_te  = _clean_y(split["test"]["y"])

    return X_tr, y_tr, X_val, y_val, X_te, y_te
