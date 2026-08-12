"""Core data loading and processing functions for cross-asset return analysis."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import yfinance as yf
from statsmodels.stats.diagnostic import lilliefors

MANIFEST_PATH = Path(__file__).parent / "ticker_manifest.json"
CACHE_DIR = Path(__file__).parent.parent / "data"


def load_ticker_manifest() -> pd.DataFrame:
    """Load the ticker manifest JSON and return as a DataFrame."""
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    return pd.DataFrame(manifest)


def download_prices(start: str, end: str, cache: bool = True) -> pd.DataFrame:
    """Download adjusted/close prices for all 30 assets.

    Uses cached parquet file when available and cache=True.
    Selects 'Adj Close' for ETFs and 'Close' for commodity futures
    as specified in the ticker manifest.

    Parameters
    ----------
    start : str
        Start date inclusive, format 'YYYY-MM-DD'.
    end : str
        End date exclusive, format 'YYYY-MM-DD'.
    cache : bool
        If True, load from cache if available; save to cache after download.

    Returns
    -------
    pd.DataFrame
        Wide price panel, columns = paper_name, index = Date.
    """
    cache_path = CACHE_DIR / "prices_panel.parquet"
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    manifest = load_ticker_manifest()
    tickers = manifest["yahoo_symbol"].tolist()

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        multi_level_index=True,
    )

    prices = {}
    for _, row in manifest.iterrows():
        ticker = row["yahoo_symbol"]
        field = row["price_field_used"]   # 'Adj Close' or 'Close'
        paper_name = row["paper_name"]
        try:
            series = raw[field][ticker]
        except KeyError:
            series = raw["Close"][ticker]
        prices[paper_name] = series

    prices_df = pd.DataFrame(prices)
    prices_df.index = pd.to_datetime(prices_df.index)
    prices_df = prices_df.sort_index()
    prices_df = prices_df.dropna(how="all")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prices_df.to_parquet(cache_path)
    return prices_df


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns: r_{i,t} = ln(P_{i,t} / P_{i,t-1})."""
    return np.log(prices / prices.shift(1))


def align_returns_panel(returns: pd.DataFrame) -> pd.DataFrame:
    """Drop any row containing at least one NaN (inner join on common dates)."""
    return returns.dropna(how="any")


def compute_descriptive_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute per-asset descriptive statistics.

    Returns a DataFrame with columns:
        count, mean, std, min, Q1, median, Q3, max,
        skewness, kurtosis (excess), annualized_vol
    """
    rows = []
    for col in returns.columns:
        s = returns[col].dropna().values
        q1, q2, q3 = np.percentile(s, [25, 50, 75])
        rows.append({
            "ticker": col,
            "count": len(s),
            "mean": s.mean(),
            "std": s.std(ddof=1),
            "min": s.min(),
            "Q1": q1,
            "median": q2,
            "Q3": q3,
            "max": s.max(),
            "skewness": stats.skew(s),
            "kurtosis": stats.kurtosis(s),          # excess kurtosis (Fisher)
            "annualized_vol": s.std(ddof=1) * np.sqrt(252),
        })
    return pd.DataFrame(rows).set_index("ticker")


def run_normality_tests(returns: pd.DataFrame, alpha: float = 0.001) -> pd.DataFrame:
    """Run 7 normality tests on each asset's return series.

    Tests applied:
        1. Shapiro-Wilk      (scipy.stats.shapiro)
        2. D'Agostino K²     (scipy.stats.normaltest)
        3. Lilliefors        (statsmodels.stats.diagnostic.lilliefors)
        4. Jarque-Bera       (scipy.stats.jarque_bera)
        5. Kolmogorov-Smirnov (scipy.stats.kstest vs fitted normal)
        6. Anderson-Darling  (scipy.stats.anderson; p-value=NaN, reject at 1% CV)
        7. Cramér-von Mises  (scipy.stats.cramervonmises vs fitted normal)

    Returns
    -------
    pd.DataFrame
        Index = ticker, columns = {test}_stat, {test}_pval, {test}_reject for
        each of the 7 tests.
    """
    rows = []
    for col in returns.columns:
        s = returns[col].dropna().values
        mean, std = s.mean(), s.std(ddof=1)

        # 1. Shapiro-Wilk
        sw_stat, sw_p = stats.shapiro(s)

        # 2. D'Agostino K²
        dag_stat, dag_p = stats.normaltest(s)

        # 3. Lilliefors (Kolmogorov-Smirnov with estimated parameters)
        lf_stat, lf_p = lilliefors(s, dist="norm", pvalmethod="approx")

        # 4. Jarque-Bera
        jb_stat, jb_p = stats.jarque_bera(s)

        # 5. Kolmogorov-Smirnov (one-sample, parameters estimated from data)
        # Pass frozen distribution CDF directly (scipy 1.17+ deprecated string+args)
        ks_stat, ks_p = stats.kstest(s, stats.norm(loc=mean, scale=std).cdf)

        # 6. Anderson-Darling (scipy provides no p-value; use 1% critical value
        #    as the closest proxy to alpha=0.001)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            ad_result = stats.anderson(s, dist="norm")
        ad_stat = ad_result.statistic
        ad_cv_1pct = ad_result.critical_values[4]   # index 4 => 1% level
        ad_reject = bool(ad_stat > ad_cv_1pct)

        # 7. Cramér-von Mises
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            cvm_result = stats.cramervonmises(s, "norm", args=(mean, std))
        cvm_stat = cvm_result.statistic
        cvm_p = cvm_result.pvalue

        rows.append({
            "ticker": col,
            "shapiro_stat": sw_stat,
            "shapiro_pval": sw_p,
            "shapiro_reject": bool(sw_p < alpha),
            "dagostino_stat": dag_stat,
            "dagostino_pval": dag_p,
            "dagostino_reject": bool(dag_p < alpha),
            "lilliefors_stat": lf_stat,
            "lilliefors_pval": lf_p,
            "lilliefors_reject": bool(lf_p < alpha),
            "jb_stat": jb_stat,
            "jb_pval": jb_p,
            "jb_reject": bool(jb_p < alpha),
            "ks_stat": ks_stat,
            "ks_pval": ks_p,
            "ks_reject": bool(ks_p < alpha),
            "anderson_stat": ad_stat,
            "anderson_pval": np.nan,    # not available from scipy
            "anderson_reject": ad_reject,
            "cvm_stat": cvm_stat,
            "cvm_pval": cvm_p,
            "cvm_reject": bool(cvm_p < alpha),
        })
    return pd.DataFrame(rows).set_index("ticker")


def summarize_normality_rejections(
    normality_results: pd.DataFrame, alpha: float = 0.001
) -> pd.DataFrame:
    """Count and rate of normality rejections per test.

    Returns
    -------
    pd.DataFrame
        Index = test name, columns = n_reject, n_total, reject_rate.
    """
    reject_cols = [c for c in normality_results.columns if c.endswith("_reject")]
    test_labels = {
        "shapiro_reject": "Shapiro-Wilk",
        "dagostino_reject": "D'Agostino K²",
        "lilliefors_reject": "Lilliefors",
        "jb_reject": "Jarque-Bera",
        "ks_reject": "Kolmogorov-Smirnov",
        "anderson_reject": "Anderson-Darling",
        "cvm_reject": "Cramér-von Mises",
    }
    n_total = len(normality_results)
    rows = []
    for col in reject_cols:
        n_reject = int(normality_results[col].sum())
        rows.append({
            "test": test_labels.get(col, col),
            "n_reject": n_reject,
            "n_total": n_total,
            "reject_rate": n_reject / n_total,
        })
    return pd.DataFrame(rows).set_index("test")
