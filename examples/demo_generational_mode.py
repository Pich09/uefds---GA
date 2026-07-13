"""
Demonstrates Stage1Config(evolution_mode="generational"): a stricter,
biology-flavored reading of "genetic algorithm" than the library's default.

  - Generation 0: each individual is ONE random operation applied directly
    to raw features (e.g. "log(age)", "div(balance, age)") -- not a
    randomly-grown deep tree.
  - Every later generation is built ONLY by combining 2-3 individuals
    sampled (fitness-weighted) from the immediately preceding generation --
    no elitism carryover, no cross-generation tournament selection, no
    subtree-level crossover. Each generation's genes come strictly from
    combining its direct parent generation.

Contrast with the default evolution_mode="elitism", where the reigning best
individual can be cloned forward unchanged for many generations (see
demo_stage1.py's log: the same tree_id often wins "best of generation" for
several rounds in a row before anything beats it).
"""

from sklearn.datasets import load_breast_cancer

from uefds import Stage1Config, run_stage1

data = load_breast_cancer()
X, y, feature_names = data.data, data.target, list(data.feature_names)


def main():
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features\n")

    result = run_stage1(
        X, y, feature_names,
        Stage1Config(
            population_size=30, n_generations=10, task="classification",
            seed=42, evolution_mode="generational",
            include_parent_terminals=False,  # generational mode already grows
                                              # its own terminal pool each round
        ),
    )

    print()
    print(result["hall_of_fame"].summary(n=5))

    history = result["evolution_history"]
    print("\nGeneration-by-generation lineage (note: every individual's parent_ids\n"
          "come from the immediately preceding generation, 2-3 at a time):")
    for gen in sorted(history.generation_population_ids.keys()):
        ids = history.generation_population_ids[gen]
        champion_id = history.generation_best_id[gen]
        rec = history.records[champion_id]
        print(f"  gen {gen}: pop={len(ids)}  champion fitness={rec.fitness:.3f}  "
              f"depth={rec.depth}  parents={rec.parent_ids}")


if __name__ == "__main__":
    main()
