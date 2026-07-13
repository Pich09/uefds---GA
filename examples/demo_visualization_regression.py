"""
Same visualization set as demo_visualization.py, but on a regression dataset
(sklearn diabetes) so there's an actual regression-run tree to compare
against the classification (breast cancer) images in ./viz_out/.

Saves PNGs to ./viz_out_regression/ so this can run headless (no display needed).

Run after `pip install -e ".[viz]"` from the project root.
"""

import os
from sklearn.datasets import load_diabetes

from uefds import Stage1Config, run_stage1
from uefds import visualization as viz

OUT_DIR = os.path.join(os.path.dirname(__file__), "viz_out_regression")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    data = load_diabetes()
    X, y = data.data.astype(float), data.target.astype(float)
    feature_names = list(data.feature_names)

    config = Stage1Config(
        population_size=30,
        n_generations=12,
        elite_frac=0.2,
        no_improve_stop=6,
        task="regression",
        presence_quota_k=2,
        protected_features=[2],  # "bmi"
        seed=42,
    )

    result = run_stage1(X, y, feature_names, config)
    history = result["evolution_history"]
    trees_by_id = result["trees_by_id"]
    feature_names_used = result["feature_names_used"]

    print(result["hall_of_fame"].summary(n=5))

    # 1. Single best-of-run tree
    best_id = result["best_tree_id"]
    fig, ax = viz.plot_tree(trees_by_id[best_id], feature_names=feature_names_used,
                             highlight_features={2})
    fig.savefig(os.path.join(OUT_DIR, "01_best_tree.png"), dpi=130)

    # 2. Generation-by-generation gallery of the best individual each round
    fig, axes = viz.plot_generation_gallery(history, trees_by_id, feature_names=feature_names_used)
    fig.savefig(os.path.join(OUT_DIR, "02_generation_gallery.png"), dpi=130)

    # 3. Fitness evolution curve
    fig, ax = viz.plot_fitness_evolution(history)
    fig.savefig(os.path.join(OUT_DIR, "03_fitness_evolution.png"), dpi=130)

    # 4. Feature presence diagnostic, highlighting the protected feature
    fig, ax = viz.plot_feature_presence(history, trees_by_id, feature_names,
                                         highlight_features={2}, top_n=10)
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
