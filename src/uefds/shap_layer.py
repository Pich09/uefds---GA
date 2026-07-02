"""
UEFDS Explainability / Redundancy Layer (spec §7.4, §33)

Computes mean absolute SHAP value per feature for a trained model + subset,
and flags redundant features: highly correlated with another kept feature
AND contributing little relative to the strongest feature in the subset.
"""

from __future__ import annotations
import numpy as np
import shap


def compute_shap_importance(model, X_sub: np.ndarray) -> np.ndarray:
    """Returns mean |SHAP value| per feature, shape (n_features_in_subset,)."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sub)

    if isinstance(shap_values, list):  # multi-class: list of (n_samples, n_features) arrays
        stacked = np.stack([np.abs(sv) for sv in shap_values], axis=0)
        mean_abs = stacked.mean(axis=(0, 1))
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:  # (n_samples, n_features, n_classes) — newer SHAP API
            mean_abs = np.abs(arr).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(arr).mean(axis=0)
    return mean_abs


def flag_redundant(mean_abs_shap: np.ndarray, X_sub: np.ndarray,
                    corr_threshold: float = 0.9, shap_ratio_threshold: float = 0.1) -> np.ndarray:
    """
    Redundant(i) = correlated with some other kept feature j (|corr| > corr_threshold)
                   AND phi_i < shap_ratio_threshold * max_k(phi_k)          (spec §7.4)

    Returns boolean array, True where feature is flagged redundant.
    """
    n = X_sub.shape[1]
    if n <= 1:
        return np.zeros(n, dtype=bool)

    corr = np.nan_to_num(np.corrcoef(X_sub.T), nan=0.0)
    np.fill_diagonal(corr, 0.0)
    max_shap = mean_abs_shap.max() if mean_abs_shap.max() > 0 else 1.0

    redundant = np.zeros(n, dtype=bool)
    for i in range(n):
        has_correlated_partner = np.any(np.abs(corr[i]) > corr_threshold)
        low_contribution = mean_abs_shap[i] < shap_ratio_threshold * max_shap
        redundant[i] = has_correlated_partner and low_contribution
    return redundant


def shap_efficiency_score(mean_abs_shap: np.ndarray, redundant: np.ndarray) -> float:
    """
    SHAP_F = sum(phi_i for non-redundant i) / sum(phi_i for all i)   (spec §7.5)
    """
    total = mean_abs_shap.sum()
    if total <= 1e-12:
        return 0.0
    kept = mean_abs_shap[~redundant].sum()
    return float(kept / total)
