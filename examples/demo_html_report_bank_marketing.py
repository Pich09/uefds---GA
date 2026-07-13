"""
Runs the full pipeline (baseline -> Stage 1 with IV gate -> Compression ->
Stage 2) on the UCI Bank Marketing dataset
(https://archive.ics.uci.edu/dataset/222/bank+marketing) and writes a single
self-contained HTML report narrating what happened generation by generation.

Requires: pip install ucimlrepo   (fetches the dataset directly from UCI)
Run after `pip install -e ".[viz]"` from the project root (needs matplotlib
for the embedded tree/fitness charts).

See demo_bank_marketing.py for preprocessing notes (leakage column dropped,
one-hot encoding, stratified subsample).
"""

import os
import numpy as np

from uefds import (
    Stage1Config, run_stage1,
    build_candidate_library,
    Stage2Config, run_stage2,
    generate_run_report,
)
from uefds.reporting import print_baseline_performance
from uefds import visualization as viz

from demo_bank_marketing import load_data, SEED

OUT_PATH = os.path.join(os.path.dirname(__file__), "report_out", "report_bank_marketing.html")


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    X, y, feature_names = load_data()
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features "
          f"(one-hot encoded), positive rate={y.mean():.3f}\n")

    baseline = print_baseline_performance(X, y, feature_names, task="classification", n_folds=3, seed=SEED)

    stage1_result = run_stage1(
        X, y, feature_names,
        Stage1Config(
            population_size=40, n_generations=15, task="classification",
            seed=SEED, enable_iv_gate=True, iv_threshold=0.01, iv_patience=3,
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
            cv_folds=3, seed=SEED,
        ),
    )

    history = stage1_result["evolution_history"]
    trees_by_id = stage1_result["trees_by_id"]
    best_id = stage1_result["best_tree_id"]
    figures = {}
    fig, _ = viz.plot_tree(trees_by_id[best_id], feature_names=stage1_result["feature_names_used"])
    figures["Best-of-run formula"] = fig
    fig, _ = viz.plot_fitness_evolution(history)
    figures["Stage 1 fitness evolution"] = fig
    fig, _ = viz.plot_feature_presence(history, trees_by_id, feature_names, top_n=10)
    figures["Raw feature presence across generations (top 10)"] = fig

    path = generate_run_report(
        OUT_PATH,
        dataset_name="UCI Bank Marketing (id=222)",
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
