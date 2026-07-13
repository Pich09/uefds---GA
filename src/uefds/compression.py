"""
UEFDS Feature Compression Layer (spec §6)

Removes near-duplicate features from the Stage 1 Hall of Fame before
Stage 2, via correlation-distance hierarchical clustering:

    distance(f_i, f_j) = 1 - |corr(f_i, f_j)|

Keeps the highest-fitness representative from each cluster whose
intra-cluster correlation exceeds a threshold tau.
"""

from __future__ import annotations
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


class CandidateFeature:
    """One surviving feature, ready for Stage 2."""

    def __init__(self, tree_id: int, formula: str, fitness: float, values: np.ndarray,
                 complexity: int = 1):
        self.tree_id = tree_id
        self.formula = formula
        self.fitness = fitness
        self.values = values
        self.complexity = complexity  # node count of the originating expression tree

    def __repr__(self):
        return f"CandidateFeature(id={self.tree_id}, fitness={self.fitness:.3f}, {self.formula})"


def compress_features(hall_of_fame_entries: list, feature_values_by_id: dict[int, np.ndarray],
                       tau: float = 0.9, complexity_by_id: dict[int, int] | None = None
                       ) -> list[CandidateFeature]:
    """
    hall_of_fame_entries: list of HallOfFameEntry (from hof.by_overall, or a
        combined dedup of by_overall + by_quality + by_diversity).
    feature_values_by_id: tree_id -> evaluated feature array (n_samples,).
        Caller is responsible for (re-)evaluating each HoF formula's tree on
        the full/held-out dataset before calling this.
    tau: correlation threshold above which two features are considered
        near-duplicates (spec §6 default 0.9).
    complexity_by_id: optional tree_id -> node_count, carried through to
        CandidateFeature.complexity for use in Stage 2's Simplicity score.

    Returns one CandidateFeature per cluster (the highest-fitness member).
    """
    complexity_by_id = complexity_by_id or {}
    entries = [e for e in hall_of_fame_entries if e.tree_id in feature_values_by_id]
    if len(entries) <= 1:
        return [CandidateFeature(e.tree_id, e.formula, e.fitness, feature_values_by_id[e.tree_id],
                                  complexity_by_id.get(e.tree_id, 1))
                for e in entries]

    matrix = np.vstack([feature_values_by_id[e.tree_id] for e in entries])
    corr = np.corrcoef(matrix)
    corr = np.nan_to_num(corr, nan=0.0)
    distance = 1 - np.abs(corr)
    np.fill_diagonal(distance, 0.0)
    distance = (distance + distance.T) / 2  # enforce symmetry against float drift

    condensed = squareform(distance, checks=False)
    Z = linkage(condensed, method="average")
    cluster_labels = fcluster(Z, t=(1 - tau), criterion="distance")

    clusters: dict[int, list[int]] = {}
    for idx, label in enumerate(cluster_labels):
        clusters.setdefault(label, []).append(idx)

    survivors = []
    for member_idxs in clusters.values():
        best_idx = max(member_idxs, key=lambda i: entries[i].fitness)
        e = entries[best_idx]
        survivors.append(CandidateFeature(e.tree_id, e.formula, e.fitness,
                                            feature_values_by_id[e.tree_id],
                                            complexity_by_id.get(e.tree_id, 1)))
    return survivors


def build_candidate_library(hof, trees_by_id: dict[int, "ExpressionTree"],
                             X: np.ndarray, feature_names: list[str],
                             tau: float = 0.9, top_n: int = 500,
                             n_protected_raw: int = 0) -> list[CandidateFeature]:
    """Convenience wrapper: takes the raw Hall of Fame + original tree objects,
    re-evaluates each formula on X, then compresses. Use this directly from
    the Stage 1 output plus the original ExpressionTree objects you kept.

    n_protected_raw: if > 0, the first n_protected_raw columns of X/feature_names
        (i.e. result["n_raw_features"] from run_stage1 -- the original raw
        input features, before any promoted-parent columns) are added as
        their own identity CandidateFeature (formula = the raw feature's own
        name) UNCONDITIONALLY, bypassing correlation-clustering entirely, so
        raw features are never eliminated by compression. They're prepended,
        so their indices in the returned list are always range(n_protected_raw)
        -- pass that directly as Stage2Config.protected_candidate_indices to
        also guarantee they survive Stage 2's subset selection.
    """
    candidates = hof.by_overall[:top_n]
    feature_values_by_id = {
        e.tree_id: trees_by_id[e.tree_id].evaluate(X)
        for e in candidates if e.tree_id in trees_by_id
    }
    complexity_by_id = {
        e.tree_id: trees_by_id[e.tree_id].node_count()
        for e in candidates if e.tree_id in trees_by_id
    }
    survivors = compress_features(candidates, feature_values_by_id, tau=tau,
                                   complexity_by_id=complexity_by_id)
    if n_protected_raw <= 0:
        return survivors

    n = min(n_protected_raw, X.shape[1])
    raw_candidates = [
        CandidateFeature(tree_id=-(i + 1), formula=feature_names[i], fitness=1.0,
                          values=X[:, i], complexity=1)
        for i in range(n)
    ]
    return raw_candidates + survivors
