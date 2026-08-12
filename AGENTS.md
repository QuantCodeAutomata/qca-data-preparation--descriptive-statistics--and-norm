# Project: Cross-Asset Return Analysis

## Overview
Empirical research project analysing 30 cross-asset daily return series (19 commodity futures + 11 ETFs) over 2010-07-01 to 2023-06-30.

## Directory Layout
```
src/            Core reusable modules (data_utils.py, ticker_manifest.json)
exp/            Self-contained experiment runners (exp1_data_prep.py, …)
tests/          pytest test files (test_exp1.py, …)
data/           Generated data artefacts (parquet panels, manifest JSON)
results/        Generated results (CSVs, PNGs)
```

## Key Design Decisions

### Data Download (yfinance 1.5.x)
- Use `yf.download(tickers, auto_adjust=False, multi_level_index=True)`
- Returned columns are a MultiIndex `(Price, Ticker)` e.g. `('Adj Close', 'IYR')`
- ETFs → `'Adj Close'`; commodity futures → `'Close'` (as in manifest `price_field_used`)
- `end` parameter is **exclusive**: to include 2023-06-30, pass `end="2023-07-01"`

### scipy 1.17+ API Changes
- **`stats.kstest` with string dist + `args`**: Broken in 1.17+. Use frozen CDF instead:
  `stats.kstest(data, stats.norm(loc=mean, scale=std).cdf)`
- **`stats.cramervonmises`**: Issues FutureWarning about `method` parameter in 1.17/1.18.
  Wrap in `warnings.catch_warnings(); warnings.simplefilter("ignore", FutureWarning)`.
- **`stats.anderson`**: Same FutureWarning. Suppress the same way.

### Anderson-Darling p-value
scipy's `stats.anderson` does **not** return a p-value. Rejection is determined by comparing the test statistic against `result.critical_values[4]` (the 1% significance level — closest available proxy to α=0.001). `anderson_pval` is stored as `NaN` in results.

### Log Returns
`r_{i,t} = ln(P_{i,t} / P_{i,t-1})` — first row is always NaN.

### Panel Alignment
`align_returns_panel` does `dropna(how='any')` (inner join on common trading dates). A NaN in any single asset on a date removes that entire date. A NaN price causes a 2-row NaN cascade in returns (the return on that date + the next), so tests must account for this.

### Annualised Volatility
`annualized_vol = daily_std * sqrt(252)`

### Caching
`download_prices(cache=True)` reads/writes `data/prices_panel.parquet`. Delete this file to force a fresh download.

## Running Experiments
```bash
python exp/exp1_data_prep.py   # Experiment 1: data prep, descriptive stats, normality tests
```

## Running Tests
```bash
python -m pytest tests/ -v
```
Tests use synthetic data where possible; `test_date_range` loads the cached `data/returns_panel.parquet` if present.

## Output Files (Experiment 1)
| File | Description |
|------|-------------|
| `data/prices_panel.parquet` | Synchronised price panel (3272 dates × 30 assets) |
| `data/returns_panel.parquet` | Aligned daily log returns (3188 dates × 30 assets) |
| `data/ticker_manifest_used.json` | Manifest with `n_obs`, `actual_start`, `actual_end` |
| `results/exp1_descriptive_stats.csv` | count, mean, std, quartiles, skew, kurtosis, ann. vol |
| `results/exp1_normality_tests.csv` | 7 normality tests per asset (stat, pval, reject) |
| `results/exp1_normality_rejection_summary.csv` | Rejection counts per test |
| `results/exp1_return_distributions.png` | 5×6 grid of histograms with normal overlay |

## Experiment 2: Distance-Measure Comparison

### Files
| File | Purpose |
|------|---------|
| `src/distance.py` | Core distance functions + rolling computation |
| `exp/exp2_distances.py` | Full experiment runner |
| `tests/test_exp2.py` | 41 pytest tests |

### Ten Distance Metrics Implemented
| Name | Key | Notes |
|------|-----|-------|
| Exact W1 | `W1` | `scipy.stats.wasserstein_distance` |
| Exact W2 | `W2` | Sorted coupling: `sqrt(mean((xs-ys)^2))` |
| Sinkhorn W1 | `sinkhorn_W1` | `ot.sinkhorn2` with L1 cost, reg=0.01 |
| Sinkhorn W2 | `sinkhorn_W2` | `ot.sinkhorn2` with squared-L2 cost, take sqrt |
| Manhattan | `manhattan` | `scipy.spatial.distance.cityblock` on time-series vectors |
| Euclidean | `euclidean` | `scipy.spatial.distance.euclidean` |
| Chebyshev | `chebyshev` | `scipy.spatial.distance.chebyshev` |
| Pearson angular | `pearson_angular` | `sqrt(0.5*(1-rho))`, vectorised via `np.corrcoef` |
| Spearman angular | `spearman_angular` | `sqrt(0.5*(1-rho))`, vectorised via `scipy.stats.spearmanr` |
| Kendall angular | `kendall_angular` | `sqrt(0.5*(1-rho))`, pairwise via `scipy.stats.kendalltau` |

### POT Library (ot.sinkhorn2)
- `ot.sinkhorn2(a, b, M, reg=0.01)` returns a **scalar** `numpy.float64` (not a tuple)
- Use `float(ot.sinkhorn2(...))` — no `[0]` indexing
- Entropic bias: `sinkhorn_W1(x, x) > 0` always due to regularisation; it does **not** approach zero

### scipy.stats.spearmanr multi-column API
- `spearmanr(arr).statistic` for a `(n_obs, n_vars)` array returns:
  - `np.ndarray` of shape `(n_vars, n_vars)` when `n_vars > 2`
  - scalar `numpy.float64` when `n_vars == 2`
- Handle both cases when building the angular distance matrix

### Float Precision Gotcha: Angular Distance Diagonal
- `np.corrcoef(arr.T)` diagonal can be `1 - 2.22e-16` (not exactly 1.0)
- This propagates to a non-zero diagonal ~1e-8 in `pearson_angular` matrices
- Fix: call `np.fill_diagonal(mat, 0.0)` after computing the angular distance matrix
- Applied to both Pearson and Spearman vectorised paths in `compute_all_pairwise_distances`

### Computational Strategy
- Pearson and Spearman use full-matrix vectorised computation (fast)
- Kendall uses pairwise `kendalltau` loop (slower, O(n·log n) per pair)
- Sinkhorn: ~0.35ms per pair for n=60 window
- Runner splits metrics: `FAST_STEP=5` for W1/W2/Minkowski/Pearson/Spearman, `SLOW_STEP=20` for Kendall/Sinkhorn

### Output Files (Experiment 2)
| File | Description |
|------|-------------|
| `data/rolling_distances.parquet` | Long-format: date, window, metric, asset_i, asset_j, distance |
| `results/exp2_distance_comparison.png` | Heatmaps for 3 selected dates × 4 metrics (60-day window) |
| `results/exp2_avg_distance_over_time.png` | Mean pairwise distance time-series per window |
| `results/exp2_metric_correlations.csv` | Spearman rank correlations across metrics (60-day window) |
| `results/exp2_runtime_benchmarks.csv` | Mean/std ms per pair for each metric |

## Experiment 3: Multi-Output Next-Day Return Forecasting

### Files
| File | Purpose |
|------|---------|
| `src/features.py` | Feature engineering: raw, technical, Wasserstein/comparator distance packs |
| `src/forecasting.py` | DecisionTreeRegressor with Optuna HPE + multi-seed evaluation |
| `exp/exp3_forecasting.py` | Full experiment runner (--full flag for all packs) |
| `tests/test_exp34.py` | 30 pytest tests (all synthetic, no network) |

### Feature Packs
| Pack name | n_features | Notes |
|-----------|-----------|-------|
| `raw` | 30 | Contemporaneous log-returns |
| `technical` | 150 | SMA5/10/20 + RSI14 (Wilder EWM) + Bollinger width20 × 30 assets |
| `W1_{w}`, `W2_{w}` | 435 | Wasserstein 1/2 rolling pairwise distances (w ∈ {20,60,120,240}) |
| `Manhattan_{w}` etc. | 435 | 6 comparator metrics × 4 windows |

### Date Splits
- **Train**: 2010-07-01 → 2018-12-31 (~2218 rows)
- **Val**:   2019-01-01 → 2019-12-31 (~261 rows)
- **Test**:  2020-01-01 → 2023-06-30 (~912 rows)

### HPO Protocol
- Optuna TPE, 30 trials, objective = val RMSE; 10 seeds (0–9); best params → refit on train → test
- Default eval set: `raw, technical, W1_240, W2_60, Manhattan_240, Pearson_angular_240`
- Full grid via `--full` flag in exp3_forecasting.py

### Rolling-Distances Parquet Integration
- Exp2 writes `data/rolling_distances.parquet` in **long format**: columns `[date, window, metric, asset_i, asset_j, distance]`, sampled every 5 trading days.
- `load_distance_features()` detects long vs wide format automatically, pivots, forward-fills the step-5 gaps, and reindexes to the full returns panel.
- Exp2 metric names are **lowercase** (`manhattan`, `pearson_angular`); Exp3 uses Title_case (`Manhattan`, `Pearson_angular`). `_exp2_metric_name()` maps between them.
- `W1` and `W2` names are identical across both experiments.

### RSI Implementation (Wilder EWM)
```python
delta = series.diff()
avg_gain = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
avg_loss = (-delta).clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
RSI = 100 - 100 / (1 + avg_gain/avg_loss)
```

### Bollinger Band Width
```python
middle = series.rolling(20).mean()
width = (4 * series.rolling(20).std()) / (np.abs(middle) + 1e-8)
```
Width can be very large when `middle ≈ 0`; this is expected by the spec formula.

## Experiment 4: XAI Analysis

### Files
| File | Purpose |
|------|---------|
| `src/xai.py` | SHAP, permutation importance, LIME, triangulated ranking |
| `exp/exp4_xai.py` | Full XAI analysis for W1_240 and W2_60 |

### Methods
1. **SHAP** (`shap.TreeExplainer`): returns 3D array `(n_samples, n_features, n_outputs)` for multi-output tree. Aggregate: `mean(|SHAP|, axis=-1)` then `mean(axis=0)`.
2. **Permutation importance** (`sklearn.inspection.permutation_importance`): `scoring='neg_root_mean_squared_error'`, `n_repeats=5`.
3. **LIME** (`lime.lime_tabular.LimeTabularExplainer`, `mode='regression'`): wrap each output as a separate predict function; aggregate `|weight|` over 20 instances × 30 outputs. `local_exp[0]` gives `(feat_idx, weight)` pairs.
4. **Triangulated ranking**: average rank across SHAP, perm, LIME.

### Output Files (Experiment 4, per-pack suffixed)
- `results/exp4_shap_importance_{tag}.csv` + combined `exp4_shap_importance.csv`
- `results/exp4_shap_beeswarm_{tag}.png` (bar chart of top-30 mean |SHAP|)
- `results/exp4_perm_importance_{tag}.csv`
- `results/exp4_lime_importance_{tag}.csv`
- `results/exp4_triangulated_ranking_{tag}.csv`
- `results/exp4_wti_feature_analysis_{tag}.csv` (WTI/Brent pairs only)

## Experiment 5: HRP Portfolio with Wasserstein Distances

### Files
| File | Purpose |
|------|---------|
| `src/hrp.py` | Distance matrices + custom HRP (MinRisk, ERC, Sharpe) + skfolio wrapper |
| `exp/exp5_hrp.py` | Experiment runner; core grid + metric comparison; `--full` for 288 configs |

### Eight Distance Metrics (METRICS constant in hrp.py)
`W1, W2, Manhattan, Euclidean, Chebyshev, Pearson_angular, Spearman_angular, Kendall_angular`

### HRP Objectives
- **MinRisk**: de Prado recursive bisection, inverse cluster variance splitting
- **ERC**: log-barrier `0.5*w@Σ@w − (1/n)*Σlog(w)` solved with L-BFGS-B, then normalise
- **Sharpe**: bisection using `alpha_right = |SR_right|/(|SR_left|+|SR_right|)` (fallback → MinRisk)

### ERC Implementation Note
The log-barrier (Spinu 2013) formulation is strictly convex with an analytical gradient,
converges reliably, and is used in **both** `_erc_weights` (hrp.py) and `risk_parity_weights`
(portfolio_utils.py). Inverse-volatility initialisation (`1/vol / sum(1/vol)`) accelerates convergence.

### Efficiency: Distance Matrix Caching
`exp5_hrp.py::run_grid()` groups configs by `(metric, window)`. Distance matrices for all
878 OOS dates are precomputed once per group, then shared across linkages and objectives.
W1 for window=240 takes ~24s; Spearman/Kendall_angular take ~160s each (pairwise loops).

### Core vs Full Grid
- Core (always): W1+W2 × 4 windows × 3 linkages × MinRisk = 24 configs (~8 min)
- Metric comparison: remaining 6 metrics × w=60 × average × MinRisk = 6 more configs
- Full (`--full`): 8×4×3×3 = 288 configs (~2hr)

### Key Results (OOS 2020-01-01 to 2023-06-30)
| Config | Sharpe | MaxDD |
|--------|--------|-------|
| W1_w240_average_MinRisk | 0.858 | -0.266 |
| W1_w120_average_MinRisk | 0.746 | -0.252 |
| W2_w240_average_MinRisk | 0.738 | -0.268 |
Longer windows + W1 distance + average linkage dominates.

### Output Files (Experiment 5)
| File | Description |
|------|-------------|
| `results/exp5_hrp_performance.csv` | All configs: Sharpe/Sortino/MaxDD/UPI/OWR/Ann_Ret/Ann_Vol |
| `results/exp5_hrp_cumulative_returns.png` | Cumulative returns: W1/W2 variants vs Equal Weight |

---

## Experiment 6: Benchmark Portfolio Comparison

### Files
| File | Purpose |
|------|---------|
| `src/portfolio_utils.py` | All benchmark strategies + backtest engine |
| `exp/exp6_benchmarks.py` | Experiment runner |

### Four Benchmark Strategies (60-day trailing window, daily rebalancing)
1. **Equal Weight (1/N)**: constant `w_i = 1/30`
2. **Risk Parity**: log-barrier ERC optimisation via L-BFGS-B
3. **MV-Sharpe**: Tobin separation — `min 0.5*y@Σ@y s.t. y@μ=1, y≥0`, then `w=y/sum(y)`, via cvxpy CLARABEL
4. **MV-MinRisk**: `min w@Σ@w s.t. sum(w)=1, w≥0`, via cvxpy CLARABEL

### MV-Sharpe Instability
MV-Sharpe is known to be sensitive to estimation error in μ. When trailing mean returns are
mostly negative (common in QT Cycle), the optimiser concentrates on low-volatility assets,
leading to negative portfolio returns. This is expected behaviour.

### Backtest Engine (`run_rolling_backtest`)
- Iterates OOS dates; at date `t` uses `returns[t-window:t]` (no look-ahead)
- Applies computed weights to `returns[t]` (today's realised return)
- Falls back to prior weights on optimisation failure
- Saves daily weights to `results/exp6_{strategy}_weights.parquet`

### Key Results (OOS 2020-01-01 to 2023-06-30)
| Strategy | Sharpe | Ann_Ret | Ann_Vol |
|----------|--------|---------|---------|
| MV_MinRisk | 0.984 | 9.81% | 9.97% |
| Risk_Parity | 0.676 | 8.98% | 13.30% |
| Equal_Weight | 0.533 | 9.37% | 17.59% |
| MV_Sharpe | -0.087 | -1.58% | 18.25% |

### Output Files (Experiment 6)
| File | Description |
|------|-------------|
| `results/exp6_benchmark_performance.csv` | Sharpe/Sortino/MaxDD/UPI/OWR/Ann_Ret/Ann_Vol |
| `results/exp6_benchmark_cumulative_returns.png` | Cumulative return comparison |
| `results/exp6_benchmark_drawdowns.png` | Drawdown comparison |
| `results/exp6_{strategy}_weights.parquet` | Daily weights for each strategy |

---

## Experiment 7: Regime-Conditional Robustness Analysis

### Files
| File | Purpose |
|------|---------|
| `src/regime_analysis.py` | REGIMES dict, `regime_metrics`, `plot_regime_heatmap` |
| `exp/exp7_regimes.py` | Experiment runner (4 benchmarks + 4 HRP variants) |

### Four Regimes (in REGIMES dict)
| Name | Period |
|------|--------|
| Pandemic Shock | 2020-01-01 – 2020-12-31 |
| Reflation | 2021-01-01 – 2021-12-31 |
| QT Cycle | 2022-01-01 – 2023-06-30 |
| Full OOS | 2020-01-01 – 2023-06-30 |

Pandemic/Reflation/QT are mutually non-overlapping (tested in test suite).

### HRP Variants Included in Exp 7
`HRP_W1_w60, HRP_W2_w60, HRP_W1_w240, HRP_Pearson` — all MinRisk, average linkage.
Use `--no-hrp` flag to skip HRP for faster runs.

### Regime Highlights
- **Pandemic (2020)**: MV_MinRisk (1.46), HRP_W1_w240 (0.97) best
- **Reflation (2021)**: All positive; HRP and RP strongest
- **QT Cycle (2022-H1 2023)**: Most negative; MV_MinRisk barely positive (0.012)
- **HRP_W1_w240** most consistent across regimes (Sharpe range: 0.15 to 0.97)

### Output Files (Experiment 7)
| File | Description |
|------|-------------|
| `results/exp7_regime_performance.csv` | MultiIndex CSV: (metric, strategy) × regimes |
| `results/exp7_regime_heatmap_sharpe.png` | Sharpe heatmap (RdYlGn) |
| `results/exp7_regime_heatmap_maxdd.png` | MaxDD heatmap (RdYlGn_r) |
| `results/exp7_regime_heatmap_sortino.png` | Sortino heatmap (RdYlGn) |
| `results/exp7_regime_cumulative_returns.png` | 2×2 panel per regime |
| `results/exp7_{strategy}_weights.parquet` | Daily weights |

---

## Performance Metrics (portfolio_utils.py)
| Metric | Formula |
|--------|---------|
| Sharpe | `(mean * 252) / (std * sqrt(252))` |
| Sortino | `(mean * 252) / (std_neg * sqrt(252))` where `std_neg = std(r < 0)` |
| MaxDD | `min((cum - peak) / peak)` — negative value |
| UPI | `ann_ret / ulcer_index`; ulcer_index = `sqrt(mean(drawdown_pct^2))` |
| OWR | `count(r > 2σ) / count(r < -2σ)` — outlier win ratio |

## Tests (tests/test_exp567.py)
56 tests — all pass. Covers:
- HRP weight validity: sum-to-one, non-negative (parametrized over metrics/linkages/objectives)
- Distance matrix symmetry, zero diagonal, non-negativity (all 8 metrics)
- ERC equal risk contributions (atol=1e-2)
- MV-MinRisk lower variance than equal-weight
- Metric formulae: Sharpe, Sortino, MaxDD hand-calculated checks
- Regime date filtering, non-overlap, key presence
- Backtest no look-ahead verification, full OOS coverage

## Key Empirical Findings (Experiment 1)
- 3188 common trading dates after inner join
- All 30 assets reject normality at α=0.001 by Shapiro-Wilk, D'Agostino K², Lilliefors, Jarque-Bera, Anderson-Darling
- KS and CvM tests reject 29/30 and 28/30 assets respectively (less powerful for fat tails)
- All assets show excess kurtosis (heavy tails), many show significant skewness
