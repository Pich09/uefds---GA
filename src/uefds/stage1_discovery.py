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
    random_atomic_population, combine_terminal_indices,
)
from .operators import OperatorLearner
from .fitness import (
    quality_score_classification, quality_score_regression,
    diversity_score, simplicity_score, combined_fitness, normalize,
)
from .hall_of_fame import HallOfFame, HallOfFameEntry
from .evolution_history import EvolutionHistory
from .reporting import (
    print_input_columns, print_new_formulas, print_final_formulas,
    print_baseline_performance,
)
from .iv_gate import compute_iv, screen_raw_features, IVFeatureStore


class Stage1Config:
    def __init__(self, population_size=50, n_generations=30, elite_frac=0.2,
                 no_improve_stop=5, task="classification", weights=None,
                 presence_quota_k=3, protected_features=None, seed=0,
                 show_best_tree_each_generation=False, show_columns=False,
                 show_baseline_performance=False, baseline_cv_folds=3,
                 enable_iv_gate=False, iv_threshold=0.02, iv_bins=10,
                 iv_stability_epsilon=1e-4, iv_patience=3,
                 include_parent_terminals=True, max_parent_terminals=None,
                 parent_iv_threshold=None, evolution_mode="elitism",
                 generational_k_choices=(2, 3), protect_raw_features=True):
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
        self.show_columns = show_columns  # print raw/new/final column names at each checkpoint
        self.show_baseline_performance = show_baseline_performance  # train on raw features
        self.baseline_cv_folds = baseline_cv_folds                  # before Stage 1 starts

        # IV gate (binary classification only): pre-filters raw features by IV,
        # then gates every derived feature into a cumulative store, and rolls
        # back + stops once the store's overall (mean) IV declines or plateaus.
        self.enable_iv_gate = enable_iv_gate
        self.iv_threshold = iv_threshold
        self.iv_bins = iv_bins
        self.iv_stability_epsilon = iv_stability_epsilon
        self.iv_patience = iv_patience
        # If True (default), the IV pre-filter never actually drops a raw
        # input column -- low-IV raw features are still reported but kept
        # available as terminals. Set False to restore the old
        # drop-below-threshold behavior.
        self.protect_raw_features = protect_raw_features

        # Terminals aren't limited to raw input columns: each generation's
        # elite "parent" individuals get appended to the working feature
        # matrix as new terminal columns, so later generations can pick a
        # strong parent formula as a leaf directly, not only recombine it
        # via whole-subtree crossover/merge.
        self.include_parent_terminals = include_parent_terminals
        self.max_parent_terminals = max_parent_terminals  # None = uncapped; else total promoted-parent cap
        self.parent_iv_threshold = parent_iv_threshold    # None = no IV gate on promotion; else min IV to qualify
                                                            # (requires a binary target, same as enable_iv_gate)

        # evolution_mode="elitism" (default): current scheme -- tournament
        # selection across the whole scored population, elitism carries the
        # reigning best forward unchanged, breeding mixes subtree-swap /
        # combination-merge / mutation-only (BREEDING_WEIGHTS).
        #
        # evolution_mode="generational": a stricter reading of "genetic
        # algorithm" -- gen 0 is one random operation applied directly to
        # raw terminals (no randomly-grown deep trees), and every later
        # generation is built ONLY by combining 2-3 individuals sampled
        # (fitness-weighted) from the immediately preceding generation.
        # No elitism carryover, no cross-generation selection.
        self.evolution_mode = evolution_mode
        self.generational_k_choices = generational_k_choices  # how many parents to fold per child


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

    iv_store = None
    iv_gen_history: dict[int, dict] = {}
    best_iv_gen = None
    iv_bad_streak = 0
    raw_feature_names_kept = None

    if config.enable_iv_gate:
        screen = screen_raw_features(X, y, feature_names, threshold=config.iv_threshold,
                                      bins=config.iv_bins)
        if screen["dropped"] and not config.protect_raw_features:
            print(f"[IV gate] dropping {len(screen['dropped'])} raw feature(s) "
                  f"with IV < {config.iv_threshold}:")
            for name, iv in screen["dropped"]:
                print(f"    {name}: IV={iv:.4f}")
            X, feature_names = screen["X"], screen["feature_names"]
            if X.shape[1] == 0:
                raise ValueError("IV gate dropped every raw feature; lower iv_threshold "
                                  "or double-check the target/id column selection.")
            print(f"[IV gate] kept {len(feature_names)} raw feature(s) with IV >= {config.iv_threshold}")
        elif screen["dropped"]:
            print(f"[IV gate] {len(screen['dropped'])} raw feature(s) below IV < {config.iv_threshold} "
                  f"(kept anyway -- protect_raw_features=True):")
            for name, iv in screen["dropped"]:
                print(f"    {name}: IV={iv:.4f}")
            print(f"[IV gate] {len(feature_names)} raw feature(s) available to Stage 1 "
                  f"({len(feature_names) - len(screen['dropped'])} with IV >= {config.iv_threshold})")
        else:
            print(f"[IV gate] kept {len(feature_names)} raw feature(s) with IV >= {config.iv_threshold}")
        iv_store = IVFeatureStore(threshold=config.iv_threshold)
        raw_feature_names_kept = list(feature_names)

    n_features = X.shape[1]
    n_raw_features = n_features
    parent_terminal_ids: set[int] = set()

    op_learner = OperatorLearner()
    hof = HallOfFame()
    history = EvolutionHistory()
    trees_by_id: dict[int, ExpressionTree] = {}

    if config.show_baseline_performance:
        print_baseline_performance(X, y, feature_names, task=config.task,
                                    n_folds=config.baseline_cv_folds, seed=config.seed)
    if config.show_columns:
        print_input_columns(feature_names)

    if config.evolution_mode == "generational":
        pop = random_atomic_population(config.population_size, n_features, rng, op_learner)
    else:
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

        if config.enable_iv_gate:
            iv_survivors = []
            for tree, fit, q, d, s in scored:
                iv = compute_iv(tree.evaluate(X), y, bins=config.iv_bins)
                iv_store.add_if_qualifies(tree, iv, gen, feature_names)
                if iv >= config.iv_threshold:
                    iv_survivors.append((tree, fit))

            overall_iv = iv_store.overall_iv()
            print(f"[IV gate][gen {gen:>3}] overall_iv={overall_iv:.4f}  "
                  f"store_size={len(iv_store)}  survivors_this_gen={len(iv_survivors)}")
            iv_gen_history[gen] = {"overall_iv": overall_iv, "snapshot": iv_store.snapshot()}
            if best_iv_gen is None or overall_iv > iv_gen_history[best_iv_gen]["overall_iv"]:
                best_iv_gen = gen

            if gen > 0:
                prev_overall = iv_gen_history[gen - 1]["overall_iv"]
                declined = overall_iv < prev_overall - config.iv_stability_epsilon
                stable = abs(overall_iv - prev_overall) <= config.iv_stability_epsilon
                iv_bad_streak = iv_bad_streak + 1 if (declined or stable) else 0
                if iv_bad_streak >= config.iv_patience:
                    reason = "declined" if declined else "plateaued"
                    print(f"[IV gate] overall IV {reason} for {config.iv_patience} consecutive "
                          f"generation(s). Rolling back to gen {best_iv_gen} "
                          f"(overall_iv={iv_gen_history[best_iv_gen]['overall_iv']:.4f}) and stopping.")
                    iv_store.restore(iv_gen_history[best_iv_gen]["snapshot"])
                    break

            if len(iv_survivors) >= 2:
                scored_for_selection = iv_survivors
            else:
                print(f"[IV gate] warning: fewer than 2 IV survivors this generation "
                      f"({len(iv_survivors)}); breeding from full scored population instead.")

        if config.show_best_tree_each_generation:
            history.print_generation_summary(gen)
        if config.show_columns:
            print_new_formulas(history, gen, feature_names)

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
        next_gen_num = gen + 1

        if config.include_parent_terminals:
            new_cols, new_names = [], []
            for elite, _ in scored_for_selection[:n_elite]:  # already sorted best-first
                if elite.tree_id in parent_terminal_ids:
                    continue
                if (config.max_parent_terminals is not None
                        and len(parent_terminal_ids) >= config.max_parent_terminals):
                    break
                fv = elite.evaluate(X)
                if config.parent_iv_threshold is not None:
                    iv = compute_iv(fv, y, bins=config.iv_bins)
                    if iv < config.parent_iv_threshold:
                        continue
                parent_terminal_ids.add(elite.tree_id)
                new_cols.append(fv)
                new_names.append(elite.to_string(feature_names))
            if new_cols:
                X = np.column_stack([X] + new_cols)
                feature_names = feature_names + new_names
                n_features = X.shape[1]

        if config.evolution_mode == "generational":
            # Every child is combined ONLY from this generation's individuals
            # (fitness-weighted) -- no elitism clones, no cross-generation
            # tournament selection, no subtree-swap crossover. Each chosen
            # parent is materialized as a new terminal column (evaluated
            # once, cached per generation) so child depth stays constant
            # instead of compounding across generations.
            next_pop = []
            promoted_col_by_tree_id: dict[int, int] = {}
            fitnesses = np.array([max(f, 0.0) + 1e-6 for _, f in scored_for_selection])
            probs = fitnesses / fitnesses.sum()

            while len(next_pop) < config.population_size:
                k = min(int(rng.choice(config.generational_k_choices)), len(scored_for_selection))
                idxs = rng.choice(len(scored_for_selection), size=k, replace=False, p=probs)
                chosen = [scored_for_selection[i][0] for i in idxs]

                col_indices = []
                for t in chosen:
                    if t.tree_id not in promoted_col_by_tree_id:
                        X = np.column_stack([X, t.evaluate(X)])
                        feature_names = feature_names + [t.to_string(feature_names)]
                        n_features = X.shape[1]
                        promoted_col_by_tree_id[t.tree_id] = n_features - 1
                    col_indices.append(promoted_col_by_tree_id[t.tree_id])

                pre_mutation_child = combine_terminal_indices(
                    col_indices, [t.tree_id for t in chosen], rng, next_gen_num, op_learner,
                )
                history.log_individual(pre_mutation_child, feature_names=feature_names)
                child = mutate(pre_mutation_child, rng, n_features, op_learner, generation=next_gen_num)
                if child is not pre_mutation_child:
                    history.log_individual(child, feature_names=feature_names)
                if child.is_valid():
                    next_pop.append(child)

        else:
            next_pop = [t.clone() for t, _ in scored_for_selection[:n_elite]]

            breeding_ops = list(BREEDING_WEIGHTS.keys())
            breeding_probs = list(BREEDING_WEIGHTS.values())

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

    if config.show_columns:
        print_final_formulas(hof)

    return {
        "hall_of_fame": hof,
        "operator_learner": op_learner,
        "evolution_history": history,
        "final_population": pop,
        "trees_by_id": trees_by_id,
        "best_tree_id": best_id,
        "iv_feature_store": iv_store,
        "iv_gen_history": iv_gen_history if config.enable_iv_gate else None,
        "raw_feature_names_kept": raw_feature_names_kept,
        "X_used": X,
        "feature_names_used": feature_names,
        "n_raw_features": n_raw_features,
        "parent_terminal_ids": parent_terminal_ids,
    }
