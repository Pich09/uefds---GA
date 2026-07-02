"""
UEFDS Evolution History (supports spec §5.9 Feature Lineage + §5.12 Presence Diagnostic)

Records every individual created during Stage 1, keyed by tree_id, so any
feature's full ancestry can be traced back to the original raw input
features. Also stores per-generation snapshots (population, best individual)
for displaying how features evolve generation-by-generation.
"""

from dataclasses import dataclass, field


@dataclass
class LineageRecord:
    tree_id: int
    generation: int
    formula: str
    parent_ids: list
    origin_op: str
    fitness: float
    quality: float
    diversity: float
    simplicity: float
    node_count: int
    depth: int
    ascii_tree: str


class EvolutionHistory:
    def __init__(self):
        self.records: dict[int, LineageRecord] = {}
        self.generation_population_ids: dict[int, list[int]] = {}
        self.generation_best_id: dict[int, int] = {}

    def log_individual(self, tree, fitness=None, quality=None, diversity=None,
                        simplicity=None, feature_names=None):
        """Logs an individual's structure immediately upon creation (fitness=None
        if not yet evaluated), or upgrades a structural-only record once real
        fitness becomes available. This closes the gap where a crossover/merge
        child gets mutated before ever being evaluated on its own — without this,
        the pre-mutation intermediate would be an untraceable 'phantom' parent."""
        existing = self.records.get(tree.tree_id)
        if existing is not None and existing.fitness is not None:
            return  # already has a full evaluated record; don't downgrade it
        self.records[tree.tree_id] = LineageRecord(
            tree_id=tree.tree_id, generation=tree.generation,
            formula=tree.to_string(feature_names), parent_ids=list(tree.parent_ids),
            origin_op=tree.origin_op, fitness=fitness, quality=quality,
            diversity=diversity, simplicity=simplicity,
            node_count=tree.node_count(), depth=tree.depth(),
            ascii_tree=tree.ascii_tree(feature_names),
        )

    def log_generation(self, generation: int, population_scored: list, feature_names=None):
        """population_scored: list of (tree, fitness, quality, diversity, simplicity)."""
        ids, best_id, best_fit = [], None, float("-inf")
        for tree, fit, q, d, s in population_scored:
            self.log_individual(tree, fit, q, d, s, feature_names)
            ids.append(tree.tree_id)
            if fit > best_fit:
                best_fit, best_id = fit, tree.tree_id
        self.generation_population_ids[generation] = ids
        self.generation_best_id[generation] = best_id

    def print_generation_summary(self, generation: int):
        best_id = self.generation_best_id.get(generation)
        if best_id is None:
            return
        rec = self.records[best_id]
        print(f"\n--- Generation {generation}: best fitness={rec.fitness:.4f} "
              f"(Q={rec.quality:.3f} D={rec.diversity:.3f} S={rec.simplicity:.3f}) ---")
        print(rec.ascii_tree, end="")

    def trace_lineage(self, tree_id: int, _depth: int = 0, _max_depth: int = 50):
        """Returns a nested dict ancestry structure, bottoming out at original
        raw features (leaf individuals with parent_ids == [])."""
        rec = self.records.get(tree_id)
        if rec is None or _depth > _max_depth:
            return None
        return {
            "record": rec,
            "parents": [self.trace_lineage(pid, _depth + 1, _max_depth)
                        for pid in rec.parent_ids if pid in self.records],
        }

    def print_lineage(self, tree_id: int):
        """Prints the full ancestry chain from the final feature back to the
        original raw features it was built from (spec §5.9 format)."""
        node = self.trace_lineage(tree_id)
        self._print_node(node, indent=0, label="Feature")

    def _print_node(self, node, indent, label):
        if node is None:
            return
        rec = node["record"]
        pad = "  " * indent
        fitness_str = f"{rec.fitness:.3f}" if rec.fitness is not None else "n/a (not independently evaluated)"
        print(f"{pad}{label} (gen {rec.generation}, id={rec.tree_id}): {rec.formula}  "
              f"[fitness={fitness_str}]  origin={rec.origin_op}")
        labels = ["Parent A", "Parent B"] if len(node["parents"]) == 2 else ["Parent"]
        for lbl, p in zip(labels, node["parents"]):
            self._print_node(p, indent + 1, lbl)
