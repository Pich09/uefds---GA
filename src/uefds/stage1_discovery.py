"""
UEFDS Stage 1 — Evolutionary Feature Discovery (spec §5)

Full generation loop: generate -> evaluate -> select -> breed -> mutate -> repeat.
Includes elitism (§5.7), operator learning (§5.6), feature presence quota (§5.11),
and the feature presence diagnostic (§5.12).
"""

from __future__ import annotations
import numpy as np

from .tree import (
    ExpressionTree, random_population, random_terminal,
    subtree_swap_two_children, combination_merge, mutate,
    BREEDING_WEIGHTS,
)
from .operators import OperatorLearner
from .fitness import (
    quality_score_classification, quality_score_regression,
    diversity_score, simplicity_score, combined_fitness, normalize,
)
from .hall_of_fame import HallOfFame, HallOfFameEntry


class Stage1Config:
    def __init__(self, population_size=50, n_generations=30, elite_frac=0.2,
                 no_improve_stop=5, task="classification", weights=None,
                 presence_quota_k=3, protected_features=None, seed=0):
        self.population_size = population_size
        self.n_generations = n_generations
        self.elite_frac = elite_frac
        self.no_improve_stop = no_improve_stop
        self.task = task  # "classification" or "regression"
        self.weights = weights
        self.presence_quota_k = presence_quota_k       # spec §5.11 mechanism 1
        self.protected_features = protected_features or []  # spec §5.11 mechanism 3
        self.seed = seed


def _tournament_select(scored: list[tuple[ExpressionTree, float]],
                        rng: np.random.Generator, k: int = 4) -> ExpressionTree:
    idxs = rng.integers(0, len(scored), size=k)
    best = max((scored[i] for i in idxs), key=lambda t: t[1])
    return best[0]


def _evaluate_population(pop: list[ExpressionTree], X: np.ndarray, y: np.ndarray,
                          task: str, weights: dict, kept_features_cache: list) -> list[tuple]:
    """Returns list of (tree, fitness, quality, diversity, simplicity)."""
    quality_fn = quality_score_classification if task == "classification" else quality_score_regression

    raw_quality, feature_values = [], []
    for tree in pop:
        fv = tree.evaluate(X)
        feature_values.append(fv)
        raw_quality.append(quality_fn(fv, y))
    raw_quality = normalize(np.array(raw_quality))

    results = []
    kept_so_far = []
    for tree, q, fv in zip(pop, raw_quality, feature_values):
        d = diversity_score(fv, kept_so_far)
        s = simplicity_score(tree.node_count())
        fit = combined_fitness(q, d, s, weights)
        results.append((tree, fit, float(q), d, s))
        kept_so_far.append(fv)  # subsequent diversity computed against what's kept so far
    return results


def _enforce_presence_quota(pop: list[ExpressionTree], n_features: int,
                             quota_k: int, protected: list[int],
                             rng: np.random.Generator):
    """Spec §5.11 mechanism 1: guarantee at least quota_k individuals contain
    each protected feature; if under quota, mutate a random individual to include it."""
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
    presence_history = []  # spec §5.12

    pop = random_population(config.population_size, n_features, rng)
    best_fitness_so_far = -np.inf
    generations_without_improvement = 0

    for gen in range(config.n_generations):
        scored = _evaluate_population(pop, X, y, config.task, config.weights, None)
        scored_for_selection = [(t, f) for t, f, *_ in scored]

        # Operator learning update (spec §5.6)
        op_learner.update(scored_for_selection)

        # Hall of Fame update (spec §5.8, §5.9)
        for tree, fit, q, d, s in scored:
            hof.consider(HallOfFameEntry(
                formula=tree.to_string(feature_names), fitness=fit,
                quality=q, diversity=d, simplicity=s, generation=gen,
                parent_formulas=[], feature_indices=tree.features_used(),
            ))

        # Feature presence diagnostic (spec §5.12)
        presence = {
            i: sum(1 for t in pop if i in t.features_used()) / len(pop)
            for i in range(n_features)
        }
        presence_history.append(presence)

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

        while len(next_pop) < config.population_size:
            choice = rng.choice(breeding_ops, p=breeding_probs)

            if choice == "subtree_swap_two_children":
                pa = _tournament_select(scored_for_selection, rng)
                pb = _tournament_select(scored_for_selection, rng)
                ca, cb = subtree_swap_two_children(pa, pb, rng)
                for c in (ca, cb):
                    c = mutate(c, rng, n_features, op_learner)
                    if c.is_valid() and len(next_pop) < config.population_size:
                        next_pop.append(c)

            elif choice == "combination_merge":
                pa = _tournament_select(scored_for_selection, rng)
                pb = _tournament_select(scored_for_selection, rng)
                child = combination_merge(pa, pb, rng, op_learner)
                child = mutate(child, rng, n_features, op_learner)
                if child.is_valid():
                    next_pop.append(child)
                else:
                    next_pop.append(pa.clone())  # fallback

            else:  # mutation_only
                parent = _tournament_select(scored_for_selection, rng)
                child = mutate(parent.clone(), rng, n_features, op_learner, mutation_rate=1.0)
                if child.is_valid():
                    next_pop.append(child)

        _enforce_presence_quota(next_pop, n_features, config.presence_quota_k,
                                 config.protected_features, rng)

        pop = next_pop

    return {
        "hall_of_fame": hof,
        "operator_learner": op_learner,
        "presence_history": presence_history,
        "final_population": pop,
    }
