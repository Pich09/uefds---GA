"""
UEFDS Model Engine (spec §7.2, §7.3)

Wraps XGBoost training + cross-validated evaluation for a given feature
subset. This is the expensive, real-model-grounded evaluation step in
Stage 2 — every subset chromosome is actually trained, not scored by proxy.
"""

from __future__ import annotations
import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score, r2_score, mean_squared_error
import xgboost as xgb


def evaluate_subset(X: np.ndarray, y: np.ndarray, feature_indices: list[int],
                     task: str = "classification", n_folds: int = 3,
                     seed: int = 0) -> dict:
    """
    Trains an XGBoost model on X[:, feature_indices] with k-fold CV.

    Returns dict with:
        performance : mean AUC (classification, multi-class uses OVR macro AUC)
                      or mean R^2 (regression)
        stability   : 1 - coefficient_of_variation(fold scores)   (spec §7.5)
        fold_scores : list of per-fold scores
    """
    X_sub = X[:, feature_indices]
    is_classification = task == "classification"
    n_classes = len(np.unique(y)) if is_classification else None

    if is_classification:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_scores = []
    for train_idx, val_idx in splitter.split(X_sub, y if is_classification else None):
        X_train, X_val = X_sub[train_idx], X_sub[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        if is_classification:
            objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
            model = xgb.XGBClassifier(
                objective=objective, n_estimators=100, max_depth=4,
                eval_metric="logloss" if n_classes == 2 else "mlogloss",
                random_state=seed, verbosity=0,
            )
            model.fit(X_train, y_train)
            if n_classes == 2:
                preds = model.predict_proba(X_val)[:, 1]
                score = roc_auc_score(y_val, preds)
            else:
                preds = model.predict_proba(X_val)
                score = roc_auc_score(y_val, preds, multi_class="ovr", average="macro")
        else:
            model = xgb.XGBRegressor(
                n_estimators=100, max_depth=4, random_state=seed, verbosity=0,
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            score = r2_score(y_val, preds)

        fold_scores.append(score)

    fold_scores = np.array(fold_scores)
    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores))
    stability = 1.0 - (std_score / abs(mean_score) if abs(mean_score) > 1e-9 else 1.0)
    stability = float(np.clip(stability, 0.0, 1.0))

    return {
        "performance": mean_score,
        "stability": stability,
        "fold_scores": fold_scores.tolist(),
    }


def train_final_model(X: np.ndarray, y: np.ndarray, feature_indices: list[int],
                       task: str = "classification", seed: int = 0):
    """Trains one final model on the full data for the winning subset."""
    X_sub = X[:, feature_indices]
    n_classes = len(np.unique(y)) if task == "classification" else None

    if task == "classification":
        objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
        model = xgb.XGBClassifier(
            objective=objective, n_estimators=200, max_depth=4,
            random_state=seed, verbosity=0,
        )
    else:
        model = xgb.XGBRegressor(n_estimators=200, max_depth=4, random_state=seed, verbosity=0)

    model.fit(X_sub, y)
    return model
