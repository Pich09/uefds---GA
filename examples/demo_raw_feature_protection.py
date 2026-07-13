"""
Demonstrates raw-feature protection end to end: the original raw input
features are never eliminated at any stage, only ever added to/combined
with by derived formulas.

  1. IV pre-filter (Stage1Config.protect_raw_features, default True): raw
     columns below iv_threshold are reported but never dropped from X.
  2. Compression (build_candidate_library(n_protected_raw=...)): the raw
     features are added to the candidate library as their own identity
     candidates, unconditionally, bypassing correlation-clustering.
  3. Stage 2 (Stage2Config.protected_candidate_indices): those candidate
     indices are forced to stay selected (mask=True) through every
     generation's crossover/merge/mutation, so the final subset is
     guaranteed to include every raw feature alongside whatever derived
     formulas Stage 2 also chooses.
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
    # Use a small raw feature set so the "always kept" raw features don't
    # crowd out every derived formula in Stage 2's final subset.
    keep_raw = [0, 1, 2]  # mean radius, mean texture, mean perimeter
    X, y = data.data[:, keep_raw], data.target
    feature_names = [data.feature_names[i] for i in keep_raw]
    n_raw = len(feature_names)
    print(f"Dataset: {X.shape[0]} rows, {n_raw} raw features: {feature_names}\n")

    stage1_result = run_stage1(
        X, y, feature_names,
        Stage1Config(
            population_size=30, n_generations=10, task="classification",
            seed=42, enable_iv_gate=True, iv_threshold=15.0,  # deliberately higher than
            # any of these 3 raw features' own IV, so the pre-filter WOULD normally
            # drop all of them here -- protect_raw_features=True (the default) keeps
            # them anyway.
        ),
    )
    print()

    candidates = build_candidate_library(
        stage1_result["hall_of_fame"], stage1_result["trees_by_id"],
        stage1_result["X_used"], stage1_result["feature_names_used"],
        tau=0.9, top_n=30, n_protected_raw=n_raw,
    )
    print(f"{len(candidates)} candidates ({n_raw} of them raw features, unconditionally kept)")

    X_candidates = np.column_stack([c.values for c in candidates])
    stage2_result = run_stage2(
        candidates, X_candidates, y,
        Stage2Config(
            population_size=20, n_generations=8, task="classification",
            min_features=n_raw, max_features=min(8, len(candidates)),
            cv_folds=3, seed=42, protected_candidate_indices=list(range(n_raw)),
        ),
    )

    print("\nFinal selected feature set:")
    for f in stage2_result["best_formulas"]:
        tag = "  <- raw, protected" if f in feature_names else ""
        print(f"  {f}{tag}")

    missing = [name for name in feature_names if name not in stage2_result["best_formulas"]]
    print(f"\nAll {n_raw} raw features present in final subset: {not missing}")
    print("Final metrics:", stage2_result["final_metrics"])


if __name__ == "__main__":
    main()
