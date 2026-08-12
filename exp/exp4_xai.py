"""Experiment 4 – Explainable AI Analysis of Best Wasserstein Configurations.

Analyses W1_240 and W2_60 feature packs using:
  1. Global SHAP importance (TreeExplainer, multi-output aggregation)
  2. Permutation importance (sklearn, n_repeats=5, neg_root_mean_squared_error)
  3. LIME (20 random test instances × 30 outputs, aggregated)
  4. Triangulated top-N ranking across SHAP, perm, LIME
  5. WTI/Brent-related feature sub-ranking

Outputs written to results/:
  exp4_shap_importance.csv
  exp4_shap_beeswarm.png
  exp4_perm_importance.csv
  exp4_lime_importance.csv
  exp4_wti_feature_analysis.csv
  exp4_triangulated_ranking.csv
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.features import (
    DATA_DIR,
    build_Xy,
    load_returns_panel,
    prepare_arrays,
    split_Xy,
)
from src.forecasting import fit_best_model, run_optuna_study, rmse, mae
from src.xai import (
    compute_shap_importance,
    compute_perm_importance,
    compute_lime_importance,
    triangulate_rankings,
    get_wti_features,
    shap_values_array,
    wti_feature_analysis,
)

RESULTS_DIR = _ROOT / "results"

# Best configurations per the paper specification
BEST_PACKS = ["W1_240", "W2_60"]

N_TRIALS    = 15  # reduced from 30 for runtime feasibility
SEED        = 0
N_OUTPUTS   = 30

# LIME parameters
LIME_INSTANCES  = 20
LIME_NUM_SAMPLES = 500

# Permutation importance
PERM_REPEATS = 5


# ── Per-pack XAI pipeline ─────────────────────────────────────────────────────

def analyse_pack(pack_name: str, returns_df: pd.DataFrame) -> None:
    print(f"\n{'='*60}")
    print(f"  XAI Analysis: {pack_name}")
    print(f"{'='*60}")

    # ── Build features ──────────────────────────────────────────────────────
    print("  Building features …")
    X, y, feat_names = build_Xy(pack_name, returns_df, DATA_DIR)
    split             = split_Xy(X, y)
    X_tr, y_tr, X_val, y_val, X_te, y_te = prepare_arrays(split)

    print(
        f"  train {X_tr.shape[0]}, val {X_val.shape[0]}, "
        f"test {X_te.shape[0]}  |  features {len(feat_names)}"
    )

    # ── Tune and fit model ──────────────────────────────────────────────────
    print(f"  Tuning DecisionTreeRegressor ({N_TRIALS} Optuna trials, seed={SEED}) …")
    model = fit_best_model(X_tr, y_tr, X_val, y_val, n_trials=N_TRIALS, seed=SEED)

    y_pred  = model.predict(X_te)
    test_rmse = rmse(y_te, y_pred)
    test_mae  = mae(y_te, y_pred)
    print(f"  Test RMSE {test_rmse:.6f}  |  MAE {test_mae:.6f}")

    tag = pack_name  # e.g. "W1_240" or "W2_60"

    # ── 1. SHAP ─────────────────────────────────────────────────────────────
    print("  Computing SHAP importances …")
    shap_series = compute_shap_importance(model, X_te, feat_names)

    shap_csv = RESULTS_DIR / f"exp4_shap_importance_{tag}.csv"
    shap_series.reset_index().rename(columns={"index": "feature"}).to_csv(
        shap_csv, index=False, float_format="%.8f"
    )
    print(f"  Saved → {shap_csv}")

    # SHAP bar plot (top 30 features)
    _plot_shap_bar(shap_series, feat_names, X_te, model, tag)

    # ── 2. Permutation importance ───────────────────────────────────────────
    print("  Computing permutation importance (n_repeats=5) …")
    perm_df = compute_perm_importance(
        model, X_te, y_te, feat_names, n_repeats=PERM_REPEATS, random_state=SEED
    )
    perm_csv = RESULTS_DIR / f"exp4_perm_importance_{tag}.csv"
    perm_df.to_csv(perm_csv, float_format="%.8f")
    print(f"  Saved → {perm_csv}")

    # ── 3. LIME ─────────────────────────────────────────────────────────────
    print(
        f"  Computing LIME importances "
        f"({LIME_INSTANCES} instances × {N_OUTPUTS} outputs) …"
    )
    lime_series = compute_lime_importance(
        model,
        X_tr,
        X_te,
        feat_names,
        n_outputs=N_OUTPUTS,
        n_instances=LIME_INSTANCES,
        num_samples=LIME_NUM_SAMPLES,
        random_state=SEED,
    )
    lime_csv = RESULTS_DIR / f"exp4_lime_importance_{tag}.csv"
    lime_series.reset_index().rename(columns={"index": "feature"}).to_csv(
        lime_csv, index=False, float_format="%.8f"
    )
    print(f"  Saved → {lime_csv}")

    # ── 4. Triangulated ranking ─────────────────────────────────────────────
    print("  Building triangulated ranking …")
    tri_df = triangulate_rankings(shap_series, perm_df["importance_mean"], lime_series)
    tri_csv = RESULTS_DIR / f"exp4_triangulated_ranking_{tag}.csv"
    tri_df.to_csv(tri_csv, float_format="%.4f")
    print(f"  Saved → {tri_csv}")

    # Top 20
    print(f"\n  Top 20 features (triangulated, {tag}):")
    print(tri_df.head(20).to_string())

    # ── 5. WTI / Brent sub-ranking ──────────────────────────────────────────
    print("  Extracting WTI/Brent feature rankings …")
    wti_df = wti_feature_analysis(feat_names, shap_series, perm_df["importance_mean"],
                                  lime_series)
    wti_csv = RESULTS_DIR / f"exp4_wti_feature_analysis_{tag}.csv"
    wti_df.to_csv(wti_csv, float_format="%.4f")
    print(f"  Saved → {wti_csv}")

    if not wti_df.empty:
        print(f"\n  WTI/Brent features (top 10, {tag}):")
        print(wti_df.head(10).to_string())


def _plot_shap_bar(
    shap_series: pd.Series,
    feat_names: list[str],
    X_te: np.ndarray,
    model,
    tag: str,
    top_n: int = 30,
) -> None:
    """Save a horizontal bar chart of top-N mean |SHAP| importance."""
    top = shap_series.head(top_n)

    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.28)))
    y_pos = np.arange(len(top))[::-1]
    ax.barh(y_pos, top.values, color="steelblue", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top.index, fontsize=7)
    ax.set_xlabel("Mean |SHAP value| (averaged over outputs and test dates)")
    ax.set_title(f"SHAP Global Feature Importance – {tag} (top {top_n})")
    ax.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()

    out = RESULTS_DIR / f"exp4_shap_beeswarm_{tag}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved → {out}")

    # Also write a combined "canonical" file for the first pack processed
    canonical = RESULTS_DIR / "exp4_shap_beeswarm.png"
    if not canonical.exists():
        fig2, ax2 = plt.subplots(figsize=(9, max(4, top_n * 0.28)))
        y_pos2 = np.arange(len(top))[::-1]
        ax2.barh(y_pos2, top.values, color="steelblue", alpha=0.85)
        ax2.set_yticks(y_pos2)
        ax2.set_yticklabels(top.index, fontsize=7)
        ax2.set_xlabel("Mean |SHAP value|")
        ax2.set_title(f"SHAP Global Feature Importance – {tag} (top {top_n})")
        ax2.xaxis.grid(True, linestyle="--", alpha=0.5)
        ax2.set_axisbelow(True)
        plt.tight_layout()
        fig2.savefig(canonical, dpi=150)
        plt.close(fig2)


# ── Combine across packs ───────────────────────────────────────────────────────

def _write_combined_csvs() -> None:
    """Merge per-pack CSVs into canonical output file names."""
    for stem, col in [
        ("exp4_shap_importance", "shap_importance"),
        ("exp4_perm_importance", "importance_mean"),
        ("exp4_lime_importance", "lime_importance"),
        ("exp4_triangulated_ranking", "avg_rank"),
        ("exp4_wti_feature_analysis", "avg_rank"),
    ]:
        pieces = []
        for tag in BEST_PACKS:
            p = RESULTS_DIR / f"{stem}_{tag}.csv"
            if p.exists():
                df_piece = pd.read_csv(p, index_col=0)
                df_piece["pack"] = tag
                pieces.append(df_piece)
        if pieces:
            combined = pd.concat(pieces)
            combined.to_csv(RESULTS_DIR / f"{stem}.csv", float_format="%.8f")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading returns panel …")
    returns_df = load_returns_panel(DATA_DIR)
    print(f"  {returns_df.shape[0]} × {returns_df.shape[1]}\n")

    for pack_name in BEST_PACKS:
        analyse_pack(pack_name, returns_df)

    _write_combined_csvs()
    print("\nExperiment 4 complete.")


if __name__ == "__main__":
    main()
