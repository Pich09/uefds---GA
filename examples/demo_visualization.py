"""
Runs Stage 1 discovery, then exercises every visualization: tree-per-generation
gallery, fitness evolution, feature presence diagnostic (§5.12), and a lineage
graph for the best final formula.

Saves PNGs to ./viz_out/ so this can run headless (no display needed).

Run after `pip install -e ".[viz]"` from the project root.
"""

import os
from sklearn.datasets import load_breast_cancer

from uefds import Stage1Config, run_stage1
from uefds import visualization as viz

OUT_DIR = os.path.join(os.path.dirname(__file__), "viz_out")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    data = load_breast_cancer()
    X, y = data.data.astype(float), data.target.astype(int)
    feature_names = list(data.feature_names)

    config = Stage1Config(
        population_size=30,
        n_generations=12,
        elite_frac=0.2,
        no_improve_stop=6,
        task="classification",
        presence_quota_k=2,
        protected_features=[0],  # "mean radius"
        seed=42,
    )

    result = run_stage1(X, y, feature_names, config)
    history = result["evolution_history"]
    trees_by_id = result["trees_by_id"]
    # Stage 1 may have promoted prior generations' best formulas into the
    # terminal pool (Stage1Config.include_parent_terminals, default on), so
    # trees can reference more columns than the original raw feature_names
    # covers. Use the extended names/matrix for anything that labels or
    # re-evaluates trees; plot_feature_presence is the one exception below,
    # since it's specifically a raw-feature diagnostic (spec §5.12).
    feature_names_used = result["feature_names_used"]

    print(result["hall_of_fame"].summary(n=5))

    # 1. Single best-of-run tree
    best_id = result["best_tree_id"]
    fig, ax = viz.plot_tree(trees_by_id[best_id], feature_names=feature_names_used,
                             highlight_features={0})
    fig.savefig(os.path.join(OUT_DIR, "01_best_tree.png"), dpi=130)

    # 2. Generation-by-generation gallery of the best individual each round
    fig, axes = viz.plot_generation_gallery(history, trees_by_id, feature_names=feature_names_used)
    fig.savefig(os.path.join(OUT_DIR, "02_generation_gallery.png"), dpi=130)

    # 3. Fitness evolution curve
    fig, ax = viz.plot_fitness_evolution(history)
    fig.savefig(os.path.join(OUT_DIR, "03_fitness_evolution.png"), dpi=130)

    # 4. Feature presence diagnostic, highlighting the protected feature
    fig, ax = viz.plot_feature_presence(history, trees_by_id, feature_names,
                                         highlight_features={0}, top_n=10)
    fig.savefig(os.path.join(OUT_DIR, "04_feature_presence.png"), dpi=130,
                bbox_inches="tight")

    # 5. Lineage of the final best tree back through its recorded ancestry
    try:
        fig, ax = viz.plot_lineage(history, best_id)
        fig.savefig(os.path.join(OUT_DIR, "05_lineage.png"), dpi=130, bbox_inches="tight")
    except ValueError as e:
        print(f"(lineage skipped: {e})")

    print(f"\nSaved visualizations to {OUT_DIR}/")


if __name__ == "__main__":
    main()
