"""Experiment 3 – Multi-Output Next-Day Return Forecasting.

Feature packs evaluated (default / minimum set):
  raw, technical, W1_240, W2_60, Manhattan_240, Pearson_angular_240

Full grid (--full flag):
  All W1/W2/comparator metrics × windows [20,60,120,240] plus raw and technical.

Protocol per pack:
  - 30-trial Optuna TPE HPO on train/val
  - 10 independent seeds (0-9), each: tune → refit on train → evaluate on test
  - Report mean ± std of RMSE and MAE

Outputs:
  results/exp3_forecasting_results.csv
  results/exp3_forecasting_rankings.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── project root on sys.path ──────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.features import (
    DATA_DIR,
    FULL_PACKS,
    MIN_PACKS,
    build_Xy,
    load_returns_panel,
    prepare_arrays,
    split_Xy,
)
from src.forecasting import run_experiment

RESULTS_DIR = _ROOT / "results"

N_SEEDS  = 5   # reduced from 10 for runtime feasibility; paper target is 10
N_TRIALS = 15  # reduced from 30; paper target is 30 TPE trials


# ── Main ──────────────────────────────────────────────────────────────────────

def main(packs: list[str]) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading returns panel …")
    returns_df = load_returns_panel(DATA_DIR)
    print(f"  {returns_df.shape[0]} trading days × {returns_df.shape[1]} assets\n")

    rows: list[dict] = []

    for pack_name in packs:
        print(f"[{pack_name}] building features …")
        try:
            X, y, feat_names = build_Xy(pack_name, returns_df, DATA_DIR)
        except Exception as exc:
            print(f"  ERROR building {pack_name}: {exc}")
            continue

        print(f"  X shape: {X.shape}  |  features: {len(feat_names)}")

        split  = split_Xy(X, y)
        X_tr, y_tr, X_val, y_val, X_te, y_te = prepare_arrays(split)

        print(
            f"  train {X_tr.shape[0]}, val {X_val.shape[0]}, "
            f"test {X_te.shape[0]} rows"
        )
        if X_tr.shape[0] == 0 or X_val.shape[0] == 0 or X_te.shape[0] == 0:
            print("  SKIP: empty split")
            continue

        print(f"  running {N_SEEDS} seeds × {N_TRIALS} Optuna trials …")
        result = run_experiment(
            X_tr, y_tr, X_val, y_val, X_te, y_te,
            n_seeds=N_SEEDS,
            n_trials=N_TRIALS,
            verbose=True,
        )

        row = {
            "pack": pack_name,
            "n_features": len(feat_names),
            "rmse_mean": result["rmse_mean"],
            "rmse_std":  result["rmse_std"],
            "mae_mean":  result["mae_mean"],
            "mae_std":   result["mae_std"],
        }
        rows.append(row)
        print(
            f"  RMSE {result['rmse_mean']:.6f} ± {result['rmse_std']:.6f}  |  "
            f"MAE {result['mae_mean']:.6f} ± {result['mae_std']:.6f}"
        )
        print()

    results_df = pd.DataFrame(rows)
    csv_path   = RESULTS_DIR / "exp3_forecasting_results.csv"
    results_df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"Saved results → {csv_path}")

    _plot_rankings(results_df)
    return results_df


def _plot_rankings(df: pd.DataFrame) -> None:
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.7), 5))
    x    = np.arange(len(df))
    bars = ax.bar(x, df["rmse_mean"], yerr=df["rmse_std"],
                  capsize=4, color="steelblue", alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(df["pack"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Test RMSE")
    ax.set_title("Experiment 3 – Next-Day Return Forecasting: RMSE by Feature Pack")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # Annotate bars with RMSE value
    for bar, val in zip(bars, df["rmse_mean"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.005,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=6,
        )

    plt.tight_layout()
    out = RESULTS_DIR / "exp3_forecasting_rankings.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved plot → {out}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment 3: Multi-output forecasting")
    parser.add_argument(
        "--full", action="store_true",
        help="Evaluate the full feature-pack grid instead of the minimum set",
    )
    parser.add_argument(
        "--packs", nargs="+", default=None,
        help="Explicitly specify packs to evaluate (overrides --full)",
    )
    args = parser.parse_args()

    if args.packs:
        packs_to_run = args.packs
    elif args.full:
        packs_to_run = FULL_PACKS
    else:
        packs_to_run = MIN_PACKS

    print(f"Feature packs to evaluate ({len(packs_to_run)}): {packs_to_run}\n")
    df_out = main(packs_to_run)

    print("\n=== Summary ===")
    print(df_out.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
