"""
Full pipeline demo on the UCI Bank Marketing dataset
(https://archive.ics.uci.edu/dataset/222/bank+marketing): Stage 1 (with the
IV gate enabled, since this is exactly the binary credit/behavioral-scoring
style problem it's designed for) -> Compression -> Stage 2.

Requires: pip install ucimlrepo   (fetches the dataset directly from UCI)

The target is whether a client subscribed to a term deposit after a
marketing call ('y': yes/no) -- a classic binary-classification, mostly-
categorical tabular dataset, imbalanced ~88/12.

Notes on preprocessing:
  - `duration` (last call duration) is dropped: per the dataset's own
    documentation, it's only known *after* the call and near-perfectly
    predicts the outcome (duration=0 => y=no), so including it would make
    this a leakage demo rather than a realistic one.
  - Categorical columns are one-hot encoded (including a NaN/"unknown"
    indicator column where present) since UEFDS trees operate on numeric
    terminals.
  - The full dataset has ~45k rows; we take a stratified subsample so
    Stage 2's per-candidate XGBoost CV stays fast for a demo run.
"""

import numpy as np
import pandas as pd

from uefds import (
    Stage1Config, run_stage1,
    build_candidate_library,
    Stage2Config, run_stage2,
)

CATEGORICAL_COLS = ["job", "marital", "education", "default", "housing",
                     "loan", "contact", "month", "poutcome"]
SAMPLE_SIZE = 6000
SEED = 42


def load_data():
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=222)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df = df.drop(columns=["duration"])  # leakage column, see module docstring

    y_full = (df["y"] == "yes").astype(int)
    rng = np.random.default_rng(SEED)
    idx_pos = y_full[y_full == 1].index.to_numpy()
    idx_neg = y_full[y_full == 0].index.to_numpy()
    frac = SAMPLE_SIZE / len(df)
    keep_pos = rng.choice(idx_pos, size=int(len(idx_pos) * frac), replace=False)
    keep_neg = rng.choice(idx_neg, size=int(len(idx_neg) * frac), replace=False)
    keep = np.sort(np.concatenate([keep_pos, keep_neg]))
    df = df.loc[keep].reset_index(drop=True)

    y = (df["y"] == "yes").astype(int).to_numpy()
    X_df = pd.get_dummies(df.drop(columns=["y"]), columns=CATEGORICAL_COLS,
                           dummy_na=True)
    feature_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=float)
    return X, y, feature_names


def main():
    X, y, feature_names = load_data()
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features "
          f"(one-hot encoded), positive rate={y.mean():.3f}\n")

    print("=" * 70)
    print("STAGE 1: Evolutionary Feature Discovery (IV gate enabled)")
    print("=" * 70)
    stage1_result = run_stage1(
        X, y, feature_names,
        Stage1Config(
            population_size=40, n_generations=15, task="classification",
            seed=SEED,
            show_baseline_performance=True,
            show_columns=True,
            enable_iv_gate=True,
            iv_threshold=0.01,
            iv_patience=3,
        ),
    )
    print()
    print(stage1_result["hall_of_fame"].summary(n=5))
    print()
    print(stage1_result["iv_feature_store"].summary(n=10))

    print("\nLineage of the best discovered feature:")
    stage1_result["evolution_history"].print_lineage(stage1_result["best_tree_id"])

    print("\n" + "=" * 70)
    print("COMPRESSION")
    print("=" * 70)
    candidates = build_candidate_library(
        stage1_result["hall_of_fame"], stage1_result["trees_by_id"],
        stage1_result["X_used"], stage1_result["feature_names_used"], tau=0.9, top_n=30,
    )
    print(f"{len(candidates)} candidate features survived compression")

    print("\n" + "=" * 70)
    print("STAGE 2: Evolutionary Feature Selection")
    print("=" * 70)
    X_candidates = np.column_stack([c.values for c in candidates])
    stage2_result = run_stage2(
        candidates, X_candidates, y,
        Stage2Config(
            population_size=20, n_generations=10, task="classification",
            min_features=2, max_features=min(10, len(candidates)),
            cv_folds=3, seed=SEED, show_best_subset_each_generation=True,
        ),
    )

    print("\nFinal selected feature set:")
    for f in stage2_result["best_formulas"]:
        print(" ", f)
    print("\nFinal metrics:", stage2_result["final_metrics"])

    print("\nLineage of the winning subset:")
    stage2_result["selection_history"].print_lineage(stage2_result["best_subset_id"])


if __name__ == "__main__":
    main()
