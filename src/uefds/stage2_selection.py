"""
UEFDS Stage 2 — Evolutionary Feature Selection (spec §7)

Chromosome here is a feature subset (boolean mask over the Candidate
Feature Library from Stage 1 compression), evaluated by actually training
XGBoost with cross-validation. Mirrors Stage 1's breeding pattern (two-child
crossover / union-merge / mutation-only, weighted 70/20/10) and lineage
tracking, so subset evolution can be traced generation-by-generation just
like feature evolution in Stage 1.
"""

from __future__ import annotations
import itertools
import numpy as np

from .model_engine import evaluate_subset, train_final_model
from .shap_layer import compute_shap_importance, flag_redundant, shap_efficiency_score

_subset_id_counter = itertools.count(1)

DEFAULT_STAGE2_WEIGHTS = {
    "performance": 0.5, "stability": 0.15, "shap": 0.15,
    "simplicity": 0.10, "count_penalty": 0.10,
}

BREEDING_WEIGHTS_STAGE2 = {
    "uniform_crossover_two_children": 0.7,
    "union_merge": 0.2,
    "mutation_only": 0.1,
}


class SubsetChromosome:
    """A candidate feature subset. Carries the same lineage metadata pattern
    as Stage 1's ExpressionTree (subset_id, parent_ids, generation, origin_op)."""

    def __init__(self, mask: np.ndarray, subset_id: int | None = None, generation: int = 0,
                 parent_ids: list[int] | None = None, origin_op: str = "random_init"):
        self.mask = mask.astype(bool)
        self.subset_id = subset_id if subset_id is not None else next(_subset_id_counter)
        self.generation = generation
        self.parent_ids = parent_ids or []
        self.origin_op = origin_op

    def indices(self) -> list[int]:
        return list(np.where(self.mask)[0])

    def n_features(self) -> int:
        return int(self.mask.sum())

    def clone(self) -> "SubsetChromosome":
        return SubsetChromosome(self.mask.copy(), subset_id=self.subset_id,
                                 generation=self.generation, parent_ids=list(self.parent_ids),
                                 origin_op=self.origin_op)

    def derive(self, new_mask, parent_ids, origin_op, generation) -> "SubsetChromosome":
        return SubsetChromosome(new_mask, subset_id=None, generation=generation,
                                 parent_ids=parent_ids, origin_op=origin_op)

    def formula_list(self, candidate_features) -> list[str]:
        return [candidate_features[i].formula for i in self.indices()]

    def __repr__(self):
        return f"SubsetChromosome(id={self.subset_id}, n={self.n_features()})"


class Stage2Config:
    def __init__(self, population_size=40, n_generations=15, elite_frac=0.2,
                 no_improve_stop=5, task="classification", cv_folds=3,
                 min_features=2, max_features=None, weights=None,
                 corr_threshold=0.9, shap_ratio_threshold=0.1, seed=0,
                 show_best_subset_each_generation=False,
                 protected_candidate_indices=None):
        self.population_size = population_size
        self.n_generations = n_generations
        self.elite_frac = elite_frac
        self.no_improve_stop = no_improve_stop
        self.task = task
        self.cv_folds = cv_folds
        self.min_features = min_features
        self.max_features = max_features  # set to len(candidates) if None, at runtime
        self.weights = weights or DEFAULT_STAGE2_WEIGHTS
        self.corr_threshold = corr_threshold
        self.shap_ratio_threshold = shap_ratio_threshold
        self.seed = seed
        self.show_best_subset_each_generation = show_best_subset_each_generation
        # Candidate indices (e.g. build_candidate_library's n_protected_raw
        # range -- the raw input features) that must stay selected (mask=True)
        # in every chromosome, forever: random init, crossover, union-merge,
        # and mutation all force these bits back on, so they can never be
        # bred/mutated out of the final subset.
        self.protected_candidate_indices = list(protected_candidate_indices or [])


def _random_mask(n_candidates: int, min_features: int, max_features: int,
                  rng: np.random.Generator, protected=()) -> np.ndarray:
    k = rng.integers(min_features, max_features + 1)
    mask = np.zeros(n_candidates, dtype=bool)
    chosen = rng.choice(n_candidates, size=k, replace=False)
    mask[chosen] = True
    for idx in protected:
        mask[idx] = True
    return mask


def _random_population(size, n_candidates, min_features, max_features, rng, protected=()):
    return [SubsetChromosome(_random_mask(n_candidates, min_features, max_features, rng, protected),
                              generation=0, parent_ids=[], origin_op="random_init")
            for _ in range(size)]


def _tournament_select(scored, rng, k=4):
    idxs = rng.integers(0, len(scored), size=k)
    return max((scored[i] for i in idxs), key=lambda t: t[1])[0]


def uniform_crossover_two_children(parent_a: SubsetChromosome, parent_b: SubsetChromosome,
                                    rng: np.random.Generator, generation: int
                                    ) -> tuple[SubsetChromosome, SubsetChromosome]:
    """Non-destructive: child A gets a coin-flip mix, child B gets the
    complementary bits, so both parents' full bit content is preserved
    across the pair — mirrors Stage 1's two-child subtree swap."""
    coin = rng.random(len(parent_a.mask)) < 0.5
    mask_a = np.where(coin, parent_a.mask, parent_b.mask)
    mask_b = np.where(coin, parent_b.mask, parent_a.mask)
    parent_ids = [parent_a.subset_id, parent_b.subset_id]
    child_a = parent_a.derive(mask_a, parent_ids, "uniform_crossover_two_children", generation)
    child_b = parent_a.derive(mask_b, parent_ids, "uniform_crossover_two_children", generation)
    return child_a, child_b


def union_merge(parent_a: SubsetChromosome, parent_b: SubsetChromosome,
                 rng: np.random.Generator, max_features: int, generation: int,
                 protected=()) -> SubsetChromosome:
    """Union of both parents' selected features, trimmed down to max_features
    if needed (random trim) — the Stage 2 analogue of Stage 1's combination_merge."""
    union_mask = parent_a.mask | parent_b.mask
    idxs = np.where(union_mask)[0]
    if len(idxs) > max_features:
        protected_set = set(protected)
        forced = [i for i in idxs if i in protected_set]
        trimmable = [i for i in idxs if i not in protected_set]
        n_keep = max(max_features - len(forced), 0)
        keep = rng.choice(trimmable, size=min(n_keep, len(trimmable)), replace=False) if trimmable else []
        union_mask = np.zeros_like(union_mask)
        union_mask[forced] = True
        if len(keep):
            union_mask[keep] = True
    for idx in protected:
        union_mask[idx] = True
    return parent_a.derive(union_mask, [parent_a.subset_id, parent_b.subset_id],
                            "union_merge", generation)


def mutate_subset(chrom: SubsetChromosome, rng: np.random.Generator,
                   min_features: int, max_features: int, generation: int,
                   flip_prob: float = None, protected=()) -> SubsetChromosome:
    """Bit-flip mutation; flip_prob defaults inversely to subset size so
    larger subsets don't just keep growing (spec §7, breeding discussion)."""
    n = len(chrom.mask)
    p = flip_prob if flip_prob is not None else max(1.0 / max(chrom.n_features(), 1), 1.0 / n)
    flips = rng.random(n) < p
    new_mask = chrom.mask ^ flips
    for idx in protected:
        new_mask[idx] = True

    count = new_mask.sum()
    if count < min_features:
        off_idxs = np.where(~new_mask)[0]
        if len(off_idxs):
            turn_on = rng.choice(off_idxs, size=min(min_features - count, len(off_idxs)), replace=False)
            new_mask[turn_on] = True
    elif count > max_features:
        protected_set = set(protected)
        on_idxs = np.array([i for i in np.where(new_mask)[0] if i not in protected_set])
        n_to_remove = min(count - max_features, len(on_idxs))
        if n_to_remove > 0:
            turn_off = rng.choice(on_idxs, size=n_to_remove, replace=False)
            new_mask[turn_off] = False

    if not np.array_equal(new_mask, chrom.mask):
        return chrom.derive(new_mask, [chrom.subset_id], "mutation:bit_flip", generation)
    return chrom


def _fitness_for_subset(chrom: SubsetChromosome, X_cand: np.ndarray, y: np.ndarray,
                         config: Stage2Config, candidate_features: list) -> dict:
    idxs = chrom.indices()
    if len(idxs) < config.min_features:
        return {"fitness": -1.0, "performance": 0, "stability": 0,
                "shap_efficiency": 0, "simplicity": 0, "count_penalty": 1.0}

    perf = evaluate_subset(X_cand, y, idxs, task=config.task,
                            n_folds=config.cv_folds, seed=config.seed)

    model = train_final_model(X_cand, y, idxs, task=config.task, seed=config.seed)
    mean_abs_shap = compute_shap_importance(model, X_cand[:, idxs])
    redundant = flag_redundant(mean_abs_shap, X_cand[:, idxs],
                                corr_threshold=config.corr_threshold,
                                shap_ratio_threshold=config.shap_ratio_threshold)
    shap_eff = shap_efficiency_score(mean_abs_shap, redundant)

    max_features = config.max_features
    count_penalty = len(idxs) / max_features
    selected_complexities = [float(getattr(candidate_features[i], "complexity", 1.0)) for i in idxs]
    avg_complexity = float(np.mean(selected_complexities)) if selected_complexities else 1.0
    max_complexity = max(float(getattr(c, "complexity", 1.0)) for c in candidate_features)
    max_complexity = max(max_complexity, 1.0)
    simplicity = float(np.clip(1.0 - (avg_complexity / max_complexity), 0.0, 1.0))

    w = config.weights
    fitness = (w["performance"] * perf["performance"]
               + w["stability"] * perf["stability"]
               + w["shap"] * shap_eff
               + w["simplicity"] * simplicity
               - w["count_penalty"] * count_penalty)
    return {
        "fitness": fitness, "performance": perf["performance"], "stability": perf["stability"],
        "shap_efficiency": shap_eff, "simplicity": simplicity, "count_penalty": count_penalty,
    }


class SelectionHistory:
    """Stage 2 analogue of EvolutionHistory — tracks subset evolution
    generation-by-generation so it can be traced/displayed the same way."""

    def __init__(self):
        self.records: dict[int, dict] = {}
        self.generation_population_ids: dict[int, list[int]] = {}
        self.generation_best_id: dict[int, int] = {}

    def log_individual(self, chrom: SubsetChromosome, fitness_info: dict, candidate_features):
        if chrom.subset_id in self.records:
            return
        self.records[chrom.subset_id] = {
            "subset_id": chrom.subset_id, "generation": chrom.generation,
            "parent_ids": list(chrom.parent_ids), "origin_op": chrom.origin_op,
            "n_features": chrom.n_features(), "formulas": chrom.formula_list(candidate_features),
            **fitness_info,
        }

    def log_generation(self, generation, scored, candidate_features):
        ids, best_id, best_fit = [], None, float("-inf")
        for chrom, info in scored:
            self.log_individual(chrom, info, candidate_features)
            ids.append(chrom.subset_id)
            if info["fitness"] > best_fit:
                best_fit, best_id = info["fitness"], chrom.subset_id
        self.generation_population_ids[generation] = ids
        self.generation_best_id[generation] = best_id

    def print_generation_summary(self, generation):
        best_id = self.generation_best_id.get(generation)
        if best_id is None:
            return
        rec = self.records[best_id]
        print(f"\n--- Generation {generation}: best fitness={rec['fitness']:.4f} "
              f"(perf={rec['performance']:.3f} stability={rec['stability']:.3f} "
              f"shap_eff={rec['shap_efficiency']:.3f}) — {rec['n_features']} features ---")
        for f in rec["formulas"]:
            print(f"    {f}")

    def print_lineage(self, subset_id, indent=0, label="Subset"):
        rec = self.records.get(subset_id)
        if rec is None:
            return
        pad = "  " * indent
        print(f"{pad}{label} (gen {rec['generation']}, id={rec['subset_id']}): "
              f"{rec['n_features']} features, fitness={rec['fitness']:.3f}, origin={rec['origin_op']}")
        labels = ["Parent A", "Parent B"] if len(rec["parent_ids"]) == 2 else ["Parent"]
        for lbl, pid in zip(labels, rec["parent_ids"]):
            self.print_lineage(pid, indent + 1, lbl)


def run_stage2(candidate_features: list, X_candidates: np.ndarray, y: np.ndarray,
               config: Stage2Config = None) -> dict:
    """
    candidate_features: list[CandidateFeature] from compression.py
    X_candidates: (n_samples, n_candidates) matrix — evaluated candidate feature values,
                  column order must match candidate_features order
                  (e.g. np.column_stack([c.values for c in candidate_features]))
    """
    config = config or Stage2Config()
    rng = np.random.default_rng(config.seed)
    n_candidates = len(candidate_features)
    if config.max_features is None:
        config.max_features = min(n_candidates, 30)
    protected = config.protected_candidate_indices
    if len(protected) > config.max_features:
        raise ValueError(f"protected_candidate_indices has {len(protected)} entries but "
                          f"max_features={config.max_features}; raise max_features to fit them.")

    history = SelectionHistory()
    pop = _random_population(config.population_size, n_candidates,
                              config.min_features, config.max_features, rng, protected)
    best_fitness_so_far = -np.inf
    no_improve = 0

    for gen in range(config.n_generations):
        scored = [(c, _fitness_for_subset(c, X_candidates, y, config, candidate_features)) for c in pop]
        history.log_generation(gen, scored, candidate_features)

        if config.show_best_subset_each_generation:
            history.print_generation_summary(gen)

        gen_best = max(info["fitness"] for _, info in scored)
        print(f"[stage2 gen {gen:>3}] best_fitness={gen_best:.4f}  "
              f"avg_fitness={np.mean([info['fitness'] for _, info in scored]):.4f}")

        if gen_best > best_fitness_so_far + 1e-6:
            best_fitness_so_far, no_improve = gen_best, 0
        else:
            no_improve += 1
        if no_improve >= config.no_improve_stop:
            print(f"Stopping: no improvement for {config.no_improve_stop} generations.")
            break

        scored_for_selection = [(c, info["fitness"]) for c, info in scored]
        scored_for_selection.sort(key=lambda t: t[1], reverse=True)
        n_elite = max(1, int(config.elite_frac * config.population_size))
        next_pop = [c.clone() for c, _ in scored_for_selection[:n_elite]]

        ops, probs = list(BREEDING_WEIGHTS_STAGE2.keys()), list(BREEDING_WEIGHTS_STAGE2.values())
        next_gen = gen + 1

        while len(next_pop) < config.population_size:
            choice = rng.choice(ops, p=probs)
            if choice == "uniform_crossover_two_children":
                pa = _tournament_select(scored_for_selection, rng)
                pb = _tournament_select(scored_for_selection, rng)
                ca, cb = uniform_crossover_two_children(pa, pb, rng, next_gen)
                for c in (ca, cb):
                    c = mutate_subset(c, rng, config.min_features, config.max_features,
                                       next_gen, protected=protected)
                    if len(next_pop) < config.population_size:
                        next_pop.append(c)
            elif choice == "union_merge":
                pa = _tournament_select(scored_for_selection, rng)
                pb = _tournament_select(scored_for_selection, rng)
                child = union_merge(pa, pb, rng, config.max_features, next_gen, protected=protected)
                next_pop.append(mutate_subset(child, rng, config.min_features,
                                               config.max_features, next_gen, protected=protected))
            else:
                parent = _tournament_select(scored_for_selection, rng)
                next_pop.append(mutate_subset(parent, rng, config.min_features,
                                               config.max_features, next_gen, flip_prob=0.2,
                                               protected=protected))
        pop = next_pop

    best_id = max(history.records, key=lambda sid: history.records[sid]["fitness"])
    best_record = history.records[best_id]
    best_indices = [i for i, f in enumerate(candidate_features) if f.formula in best_record["formulas"]]
    final_model = train_final_model(X_candidates, y, best_indices, task=config.task, seed=config.seed)

    return {
        "selection_history": history,
        "best_subset_id": best_id,
        "best_feature_indices": best_indices,
        "best_formulas": best_record["formulas"],
        "final_model": final_model,
        "final_metrics": best_record,
    }
