"""Decision-tree multi-output forecasting module for Experiment 3.

Workflow per seed
─────────────────
1. Run Optuna TPE study (30 trials) on train/val sets.
2. Refit DecisionTreeRegressor on train with best hyperparameters.
3. Evaluate on test set → global RMSE and MAE (all assets and dates flattened).

Repeat 10× (seeds 0-9); report mean ± std.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import optuna
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Metric helpers ─────────────────────────────────────────────────────────────

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error over all elements (flattened)."""
    return float(np.sqrt(np.nanmean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error over all elements (flattened)."""
    return float(np.nanmean(np.abs(y_true - y_pred)))


# ── Optuna objective ───────────────────────────────────────────────────────────

def _objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> float:
    params: dict[str, Any] = {
        "max_depth":         trial.suggest_int("max_depth", 4, 32),
        "min_samples_split": trial.suggest_float("min_samples_split", 0.01, 0.5),
        "min_samples_leaf":  trial.suggest_float("min_samples_leaf", 0.01, 0.5),
        "criterion":         trial.suggest_categorical(
                                 "criterion",
                                 ["absolute_error", "squared_error", "friedman_mse"]),
        "splitter":          trial.suggest_categorical("splitter", ["best", "random"]),
        "max_features":      trial.suggest_categorical(
                                 "max_features", ["log2", "sqrt", None]),
    }
    model = DecisionTreeRegressor(**params, random_state=trial.number)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    return rmse(y_val, y_pred)


# ── Single-seed experiment ─────────────────────────────────────────────────────

def run_optuna_study(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 30,
    seed: int = 0,
) -> dict[str, Any]:
    """Run Optuna TPE study and return best hyperparameters."""
    sampler = optuna.samplers.TPESampler(seed=seed)
    study   = optuna.create_study(direction="minimize", sampler=sampler)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study.optimize(
            lambda t: _objective(t, X_train, y_train, X_val, y_val),
            n_trials=n_trials,
            show_progress_bar=False,
        )
    return study.best_params


def run_single_seed(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 0,
    n_trials: int = 30,
) -> tuple[float, float, dict[str, Any]]:
    """One full HPO + retrain + test-evaluate cycle.

    Returns
    -------
    test_rmse, test_mae, best_params
    """
    best_params = run_optuna_study(X_train, y_train, X_val, y_val, n_trials, seed)
    model = DecisionTreeRegressor(**best_params, random_state=seed)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return rmse(y_test, y_pred), mae(y_test, y_pred), best_params


# ── Multi-seed experiment ──────────────────────────────────────────────────────

def run_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_seeds: int = 10,
    n_trials: int = 30,
    verbose: bool = True,
) -> dict[str, float]:
    """Run experiment over n_seeds independent seeds.

    Returns
    -------
    dict with rmse_mean, rmse_std, mae_mean, mae_std
    """
    rmse_scores: list[float] = []
    mae_scores:  list[float] = []

    for seed in range(n_seeds):
        if verbose:
            print(f"  seed {seed}/{n_seeds-1}", end="\r", flush=True)
        r, m, _ = run_single_seed(
            X_train, y_train, X_val, y_val, X_test, y_test,
            seed=seed, n_trials=n_trials,
        )
        rmse_scores.append(r)
        mae_scores.append(m)

    if verbose:
        print()

    return {
        "rmse_mean": float(np.mean(rmse_scores)),
        "rmse_std":  float(np.std(rmse_scores, ddof=1)),
        "mae_mean":  float(np.mean(mae_scores)),
        "mae_std":   float(np.std(mae_scores, ddof=1)),
        "rmse_all":  rmse_scores,
        "mae_all":   mae_scores,
    }


def fit_best_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 30,
    seed: int = 0,
) -> DecisionTreeRegressor:
    """Tune then refit on train+val union; used by Experiment 4."""
    best_params = run_optuna_study(X_train, y_train, X_val, y_val, n_trials, seed)
    X_all = np.vstack([X_train, X_val])
    y_all = np.vstack([y_train, y_val])
    model = DecisionTreeRegressor(**best_params, random_state=seed)
    model.fit(X_all, y_all)
    return model
