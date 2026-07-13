"""
Runs the full pipeline (baseline -> Stage 1 with IV gate -> Compression ->
Stage 2) on the breast cancer dataset and writes a single self-contained
HTML report narrating what happened generation by generation, instead of
only a scrolling text log.

Run after `pip install -e ".[viz]"` from the project root (needs matplotlib
for the embedded tree/fitness charts).
"""

import os
import numpy as np
from sklearn.datasets import load_breast_cancer

from uefds import (
    Stage1Config, run_stage1,
    build_candidate_library,
    Stage2Config, run_stage2,
    generate_run_report,
)
from uefds.reporting import print_baseline_performance
from uefds import visualization as viz

OUT_PATH = os.path.join(os.path.dirname(__file__), "report_out", "report.html")


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    data = load_breast_cancer()
    X, y, feature_names = data.data, data.target, list(data.feature_names)

    baseline = print_baseline_performance(X, y, feature_names, task="classification", n_folds=3, seed=42)

    stage1_result = run_stage1(
        X, y, feature_names,
        Stage1Config(
            population_size=40, n_generations=15, task="classification",
            protected_features=[0], seed=42,
            enable_iv_gate=True, iv_threshold=0.02, iv_patience=3,
        ),
    )

    candidates = build_candidate_library(
        stage1_result["hall_of_fame"], stage1_result["trees_by_id"],
        stage1_result["X_used"], stage1_result["feature_names_used"], tau=0.9, top_n=30,
    )

    X_candidates = np.column_stack([c.values for c in candidates])
    stage2_result = run_stage2(
        candidates, X_candidates, y,
        Stage2Config(
            population_size=20, n_generations=10, task="classification",
            min_features=2, max_features=min(10, len(candidates)),
            cv_folds=3, seed=42,
        ),
    )

    history = stage1_result["evolution_history"]
    trees_by_id = stage1_result["trees_by_id"]
    best_id = stage1_result["best_tree_id"]
    figures = {}
    fig, _ = viz.plot_tree(trees_by_id[best_id], feature_names=stage1_result["feature_names_used"],
                            highlight_features={0})
    figures["Best-of-run formula (protected feature highlighted in red)"] = fig
    fig, _ = viz.plot_fitness_evolution(history)
    figures["Stage 1 fitness evolution"] = fig
    fig, _ = viz.plot_feature_presence(history, trees_by_id, feature_names,
                                        highlight_features={0}, top_n=10)
    figures["Raw feature presence across generations (top 10)"] = fig

    path = generate_run_report(
        OUT_PATH,
        dataset_name="Breast Cancer Wisconsin (sklearn)",
        task="classification",
        X_raw_shape=X.shape,
        baseline_result=baseline,
        stage1_result=stage1_result,
        candidates=candidates,
        stage2_result=stage2_result,
        figures=figures,
    )
    print(f"\nReport written to {path}")


if __name__ == "__main__":
    main()
