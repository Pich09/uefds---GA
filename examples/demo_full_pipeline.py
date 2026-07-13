"""
Full pipeline demo: Stage 1 -> Compression -> Stage 2, using the installed
uefds package. Run after `pip install -e .` from the project root.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer

from uefds import (
    Stage1Config, run_stage1,
    build_candidate_library,
    Stage2Config, run_stage2,
)


def main():
    data = load_breast_cancer()
    X, y, feature_names = data.data, data.target, list(data.feature_names)
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features\n")

    print("=" * 70)
    print("STAGE 1: Evolutionary Feature Discovery")
    print("=" * 70)
    stage1_result = run_stage1(
        X, y, feature_names,
        Stage1Config(
            population_size=40, n_generations=15, task="classification",
            protected_features=[0], seed=42,
            show_baseline_performance=True,
            show_columns=True,
            show_best_tree_each_generation=True,
        ),
    )
    print()
    print(stage1_result["hall_of_fame"].summary(n=5))

    print("\nLineage of the best discovered feature:")
    stage1_result["evolution_history"].print_lineage(stage1_result["best_tree_id"])

    print("\n" + "=" * 70)
    print("COMPRESSION")
    print("=" * 70)
    # Use X_used/feature_names_used, not the original X/feature_names: Stage 1
    # may have promoted its own best formulas into the terminal pool
    # (Stage1Config.include_parent_terminals, default on), so some trees
    # reference columns beyond the original raw feature matrix.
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
            cv_folds=3, seed=42, show_best_subset_each_generation=True,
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
