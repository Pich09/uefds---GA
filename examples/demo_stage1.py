"""
Validates Stage 1 end-to-end on real data, using the installed uefds package.

Run after `pip install -e .` from the project root.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer

from uefds import Stage1Config, run_stage1
from uefds import visualization as viz


def load_data():
    data = load_breast_cancer()
    X = data.data.astype(float)
    y = data.target.astype(int)
    feature_names = list(data.feature_names)
    return X, y, feature_names


def main():
    X, y, feature_names = load_data()
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features, "
          f"{len(np.unique(y))} classes\n")

    config = Stage1Config(
        population_size=40,
        n_generations=15,
        elite_frac=0.2,
        no_improve_stop=5,
        task="classification",
        presence_quota_k=2,
        protected_features=[0],
        seed=42,
        show_baseline_performance=True,
        show_columns=True,
    )

    result = run_stage1(X, y, feature_names, config)

    print()
    print(result["hall_of_fame"].summary(n=10))

    print("\nOperator success rates:")
    learner = result["operator_learner"]
    for name in sorted(learner.uses, key=learner.success_rate, reverse=True):
        if learner.uses[name] > 0:
            print(f"  {name:>10}: {learner.success_rate(name):.2%} "
                  f"(used {learner.uses[name]} times)")

    print("\nFeature presence, last generation (protected feature 0 marked *):")
    presence_history = viz.compute_presence_history(
        result["evolution_history"], result["trees_by_id"], result["n_raw_features"]
    )
    last_presence = presence_history[-1]
    for idx in sorted(last_presence, key=last_presence.get, reverse=True)[:10]:
        marker = " *" if idx == 0 else ""
        print(f"  {feature_names[idx]:<25} presence={last_presence[idx]:.2f}{marker}")


if __name__ == "__main__":
    main()
