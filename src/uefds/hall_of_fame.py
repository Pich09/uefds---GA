"""
UEFDS Hall of Fame (spec §5.8, §5.9)

Archives top-performing discoveries permanently, with full lineage
(tree_id + parent_ids resolve against EvolutionHistory for tracing).
"""

from dataclasses import dataclass


@dataclass
class HallOfFameEntry:
    tree_id: int
    formula: str
    fitness: float
    quality: float
    diversity: float
    simplicity: float
    generation: int
    parent_ids: list
    feature_indices: set


class HallOfFame:
    def __init__(self, top_k: int = 50):
        self.top_k = top_k
        self.by_quality: list[HallOfFameEntry] = []
        self.by_diversity: list[HallOfFameEntry] = []
        self.by_overall: list[HallOfFameEntry] = []

    def _insert_sorted(self, bucket: list, entry: HallOfFameEntry, key):
        if any(e.tree_id == entry.tree_id for e in bucket):
            return
        bucket.append(entry)
        bucket.sort(key=key, reverse=True)
        del bucket[self.top_k:]

    def consider(self, entry: HallOfFameEntry):
        self._insert_sorted(self.by_quality, entry, key=lambda e: e.quality)
        self._insert_sorted(self.by_diversity, entry, key=lambda e: e.diversity)
        self._insert_sorted(self.by_overall, entry, key=lambda e: e.fitness)

    def summary(self, n: int = 10) -> str:
        lines = [f"Top {n} overall (Hall of Fame):"]
        for e in self.by_overall[:n]:
            lines.append(
                f"  id={e.tree_id:>4}  gen={e.generation:>3}  fitness={e.fitness:.4f}  "
                f"(Q={e.quality:.3f} D={e.diversity:.3f} S={e.simplicity:.3f})  {e.formula}"
            )
        return "\n".join(lines)
