"""
UEFDS Fitness Scoring (spec §5.5)

Implements Quality (binary IV or multi-class MI), Diversity (correlation-based),
and Simplicity (tree-size penalty) scores, combined into the Stage 1 fitness function:

    Fitness_i = w_Q * Q_i + w_D * D_i + w_S * S_i
"""

import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from .tree import MAX_NODES

DEFAULT_WEIGHTS = {"quality": 0.5, "diversity": 0.3, "simplicity": 0.2}


def quality_score_classification(feature_values: np.ndarray, y: np.ndarray) -> float:
    """
    Multi-class-safe Quality score via mutual information (spec §5.5 multi-class
    variant). Works for binary targets too (MI reduces to the 2-class case).
    """
    mi = mutual_info_classif(
        feature_values.reshape(-1, 1), y, discrete_features=False, random_state=0
    )[0]
    return float(mi)


def quality_score_regression(feature_values: np.ndarray, y: np.ndarray) -> float:
    mi = mutual_info_regression(
        feature_values.reshape(-1, 1), y, random_state=0
    )[0]
    return float(mi)


def diversity_score(feature_values: np.ndarray, kept_features: list[np.ndarray]) -> float:
    """
    D_i = 1 - max_k |corr(f_i, f_k)|   (spec §5.5)
    """
    if not kept_features:
        return 1.0
    fv = feature_values
    if np.std(fv) < 1e-9:
        return 0.0  # constant feature carries no information, treat as non-diverse
    max_corr = 0.0
    for k in kept_features:
        if np.std(k) < 1e-9:
            continue
        c = np.corrcoef(fv, k)[0, 1]
        if np.isnan(c):
            c = 0.0
        max_corr = max(max_corr, abs(c))
    return float(1.0 - max_corr)


def simplicity_score(node_count: int) -> float:
    """
    S_i = 1 - nodes(i) / max_nodes   (spec §5.5)
    """
    return float(1.0 - min(node_count, MAX_NODES) / MAX_NODES)


def normalize(values: np.ndarray) -> np.ndarray:
    lo, hi = np.min(values), np.max(values)
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def combined_fitness(quality: float, diversity: float, simplicity: float,
                      weights: dict = None) -> float:
    w = weights or DEFAULT_WEIGHTS
    return w["quality"] * quality + w["diversity"] * diversity + w["simplicity"] * simplicity
