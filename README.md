# Quantitative Cross-Asset Analysis: Wasserstein Distances for Portfolio Construction

A comprehensive quantitative finance research project implementing:

1. **Exp 1**: Data preparation, descriptive statistics, and normality testing for 30 cross-asset daily return series
2. **Exp 2**: Distance-measure comparison via rolling cross-asset dissimilarity matrices
3. **Exp 3**: Next-day multi-output return forecasting with raw returns, technical indicators, and distance-based features
4. **Exp 4**: Explainable AI analysis using SHAP, LIME, and permutation importance
5. **Exp 5**: Hierarchical Risk Parity with Wasserstein and comparator distance matrices
6. **Exp 6**: Strengthened portfolio benchmark comparison (1/N, Risk Parity, MV-Sharpe, MV-MinRisk)
7. **Exp 7**: Regime-conditional robustness analysis across Pandemic, Reflation, QT Cycle, and Full OOS periods

## Repository Structure

```
├── data/           # Data loading, storage (price panels, return panels)
├── src/            # Core implementations (distance, features, models, portfolio)
├── exp/            # Experiment scripts using src
├── tests/          # pytest tests for src and exp
├── results/        # Artifacts (tables, plots, RESULTS.md)
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Environment Variables

```bash
export MASSIVE_API_KEY=your_key_here  # Optional, for Massive API
```

## Running Experiments

```bash
# Run all experiments sequentially
python exp/run_all.py

# Run individual experiments
python exp/exp1_data_prep.py
python exp/exp2_distances.py
python exp/exp3_forecasting.py
python exp/exp4_xai.py
python exp/exp5_hrp.py
python exp/exp6_benchmarks.py
python exp/exp7_regimes.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Data

- **Universe**: 30 assets — 19 commodity futures + 11 ETFs
- **Source**: Yahoo Finance daily data
- **Period**: 2010-07-01 to 2023-06-30
- **Returns**: Daily log returns r_{i,t} = ln(P_{i,t} / P_{i,t-1})

## Key Results

See `results/RESULTS.md` for detailed findings.
