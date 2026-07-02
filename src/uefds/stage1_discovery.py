"""
UEFDS Stage 1 — Evolutionary Feature Discovery (spec §5)

Full generation loop: generate -> evaluate -> select -> breed -> mutate -> repeat.
Includes elitism (§5.7), operator learning (§5.6), feature presence quota (§5.11),
the feature presence diagnostic (§5.12), and full lineage tracking (§5.9) via
EvolutionHistory so any final feature can be traced back to the raw inputs
it was built from, generation by generation.
"""

from __future__ import annotations
import numpy as np

from .tree import (
    ExpressionTree, random_population,
    subtree_swap_two_children, combination_merge, mutate,
    BREEDING_WEIGHTS,
)
from .operators import OperatorLearner
from .fitness import (
    quality_score_classification, quality_score_regression,
    diversity_score, simplicity_score, combined_fitness, normalize,
)
from .hall_of_fame import HallOfFame, HallOfFameEntry
from .evolution_history import EvolutionHistory


class Stage1Config:
    def __init__(self, population_size=50, n_generations=30, elite_frac=0.2,
                 no_improve_stop=5, task="classification", weights=None,
                 presence_quota_k=3, protected_features=None, seed=0,
                 show_best_tree_each_generation=False):
        self.population_size = population_size
        self.n_generations = n_generations
        self.elite_frac = elite_frac
        self.no_improve_stop = no_improve_stop
        self.task = task  # "classification" or "regression"
        self.weights = weights
        self.presence_quota_k = presence_quota_k       # spec §5.11 mechanism 1
        self.protected_features = protected_features or []  # spec §5.11 mechanism 3
        self.seed = seed
        self.show_best_tree_each_generation = show_best_tree_each_generation


def _tournament_select(scored: list[tuple[ExpressionTree, float]],
                        rng: np.random.Generator, k: int = 4) -> ExpressionTree:
    idxs = rng.integers(0, len(scored), size=k)
    best = max((scored[i] for i in idxs), key=lambda t: t[1])
    return best[0]


def _evaluate_population(pop: list[ExpressionTree], X: np.ndarray, y: np.ndarray,
                          task: str, weights: dict) -> list[tuple]:
    """Returns list of (tree, fitness, quality, diversity, simplicity)."""
    quality_fn = quality_score_classification if task == "classification" else quality_score_regression

    raw_quality, feature_values = [], []
    for tree in pop:
        fv = tree.evaluate(X)
        feature_values.append(fv)
        raw_quality.append(quality_fn(fv, y))
    raw_quality = normalize(np.array(raw_quality))

    results, kept_so_far = [], []
    for tree, q, fv in zip(pop, raw_quality, feature_values):
        d = diversity_score(fv, kept_so_far)
        s = simplicity_score(tree.node_count())
        fit = combined_fitness(q, d, s, weights)
        results.append((tree, fit, float(q), d, s))
        kept_so_far.append(fv)
    return results


def _enforce_presence_quota(pop: list[ExpressionTree], quota_k: int,
                             protected: list[int], rng: np.random.Generator):
    """Spec §5.11 mechanism 1: guarantee at least quota_k individuals contain
    each protected feature."""
    for feat_idx in protected:
        count = sum(1 for t in pop if feat_idx in t.features_used())
        while count < quota_k:
            target = pop[int(rng.integers(0, len(pop)))]
            leaf_nodes = [n for n in target.root.all_nodes() if n.is_terminal()]
            if leaf_nodes:
                rng.choice(leaf_nodes).feature_idx = feat_idx
            count += 1


def run_stage1(X: np.ndarray, y: np.ndarray, feature_names: list[str],
               config: Stage1Config = None) -> dict:
    config = config or Stage1Config()
    rng = np.random.default_rng(config.seed)
    n_features = X.shape[1]

    op_learner = OperatorLearner()
    hof = HallOfFame()
    history = EvolutionHistory()
    trees_by_id: dict[int, ExpressionTree] = {}

    pop = random_population(config.population_size, n_features, rng)
    best_fitness_so_far = -np.inf
    generations_without_improvement = 0

    for gen in range(config.n_generations):
        scored = _evaluate_population(pop, X, y, config.task, config.weights)
        scored_for_selection = [(t, f) for t, f, *_ in scored]

        op_learner.update(scored_for_selection)                       # spec §5.6
        history.log_generation(gen, scored, feature_names)            # spec §5.9

        for tree, fit, q, d, s in scored:                             # spec §5.8
            trees_by_id[tree.tree_id] = tree
            hof.consider(HallOfFameEntry(
                tree_id=tree.tree_id, formula=tree.to_string(feature_names),
                fitness=fit, quality=q, diversity=d, simplicity=s,
                generation=gen, parent_ids=list(tree.parent_ids),
                feature_indices=tree.features_used(),
            ))

        if config.show_best_tree_each_generation:
            history.print_generation_summary(gen)

        gen_best = max(f for _, f, *_ in scored)
        if gen_best > best_fitness_so_far + 1e-6:
            best_fitness_so_far = gen_best
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1

        print(f"[gen {gen:>3}] best_fitness={gen_best:.4f}  "
              f"avg_fitness={np.mean([f for _, f, *_ in scored]):.4f}")

        if generations_without_improvement >= config.no_improve_stop:
            print(f"Stopping: no improvement for {config.no_improve_stop} generations.")
            break

        # --- Breeding: elitism + weighted breeding operators (spec §5.3, §5.7) ---
        scored_for_selection.sort(key=lambda t: t[1], reverse=True)
        n_elite = max(1, int(config.elite_frac * config.population_size))
        next_pop = [t.clone() for t, _ in scored_for_selection[:n_elite]]

        breeding_ops = list(BREEDING_WEIGHTS.keys())
        breeding_probs = list(BREEDING_WEIGHTS.values())
        next_gen_num = gen + 1

        while len(next_pop) < config.population_size:
            choice = rng.choice(breeding_ops, p=breeding_probs)

            if choice == "subtree_swap_two_children":
                pa = _tournament_select(scored_for_selection, rng)
                pb = _tournament_select(scored_for_selection, rng)
                ca, cb = subtree_swap_two_children(pa, pb, rng, generation=next_gen_num)
                for pre_mutation_child in (ca, cb):
                    history.log_individual(pre_mutation_child, feature_names=feature_names)
                    c = mutate(pre_mutation_child, rng, n_features, op_learner, generation=next_gen_num)
                    if c is not pre_mutation_child:
                        history.log_individual(c, feature_names=feature_names)
                    if c.is_valid() and len(next_pop) < config.population_size:
                        next_pop.append(c)

            elif choice == "combination_merge":
                pa = _tournament_select(scored_for_selection, rng)
                pb = _tournament_select(scored_for_selection, rng)
                pre_mutation_child = combination_merge(pa, pb, rng, op_learner, generation=next_gen_num)
                history.log_individual(pre_mutation_child, feature_names=feature_names)
                child = mutate(pre_mutation_child, rng, n_features, op_learner, generation=next_gen_num)
                if child is not pre_mutation_child:
                    history.log_individual(child, feature_names=feature_names)
                next_pop.append(child if child.is_valid() else pa.clone())

            else:  # mutation_only
                parent = _tournament_select(scored_for_selection, rng)
                child = mutate(parent, rng, n_features, op_learner,
                                mutation_rate=1.0, generation=next_gen_num)
                if child is not parent:
                    history.log_individual(child, feature_names=feature_names)
                if child.is_valid():
                    next_pop.append(child)

        _enforce_presence_quota(next_pop, config.presence_quota_k,
                                 config.protected_features, rng)
        pop = next_pop

    best_id = hof.by_overall[0].tree_id if hof.by_overall else None

    return {
        "hall_of_fame": hof,
        "operator_learner": op_learner,
        "evolution_history": history,
        "final_population": pop,
        "trees_by_id": trees_by_id,
        "best_tree_id": best_id,
    }
