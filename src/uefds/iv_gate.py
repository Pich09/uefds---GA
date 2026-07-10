"""
UEFDS IV (Information Value) Gate for Stage 1

Two responsibilities:

1. Pre-filter: before the GA population is built, drop raw input features
   whose Information Value against the target is below a threshold
   (default 0.02). Only the surviving raw features become available as
   tree terminals.

2. In-loop gate + rollback: every generation, any newly-created (derived)
   feature whose IV clears the threshold is added permanently to a growing
   IVFeatureStore (features are never removed once stored). The next
   generation's breeding pool is restricted to this generation's IV
   survivors. Each generation's "overall IV" (mean IV across the whole
   store) is tracked; if it declines or plateaus for `patience` consecutive
   generations, the store is rolled back to the best-scoring generation's
   snapshot and the run stops.

`prepare_features_from_dataframe` is a convenience for the "user has to
select target feature and id feature" step: it splits a DataFrame into
(X, y, feature_names), dropping the target and id columns from X so
neither leaks into the raw feature pool.
"""

from __future__ import annotations
import numpy as np


def compute_iv(feature_values: np.ndarray, y: np.ndarray, bins: int = 10,
                epsilon: float = 1e-6) -> float:
    """Standard WOE/IV: requires a binary target. IV(f) = sum_bins (%good - %bad) * ln(%good/%bad).

    Low-cardinality features (e.g. binary flags, or anything with <= `bins`
    distinct values) are binned on their exact unique values rather than
    quantile edges — quantile binning on a skewed binary column can collapse
    to a single edge and silently zero out a genuinely informative flag.
    """
    x = np.asarray(feature_values, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError(f"compute_iv requires a binary target, got {len(classes)} classes")

    pos = (y == classes[1]).astype(float)
    neg = 1.0 - pos
    total_pos, total_neg = pos.sum(), neg.sum()
    if total_pos == 0 or total_neg == 0 or np.std(x) < 1e-12:
        return 0.0

    unique_vals = np.unique(x)
    if len(unique_vals) <= bins:
        bin_idx = np.searchsorted(unique_vals, x)
    else:
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            bin_idx = np.searchsorted(unique_vals, x)  # still degenerate quantiles; bin by exact value
        else:
            bin_idx = np.digitize(x, edges[1:-1], right=True)

    iv = 0.0
    for b in np.unique(bin_idx):
        mask = bin_idx == b
        pct_pos = (pos[mask].sum() + epsilon) / (total_pos + epsilon)
        pct_neg = (neg[mask].sum() + epsilon) / (total_neg + epsilon)
        iv += (pct_pos - pct_neg) * np.log(pct_pos / pct_neg)
    return float(iv)


def screen_raw_features(X: np.ndarray, y: np.ndarray, feature_names: list[str],
                         threshold: float = 0.02, bins: int = 10) -> dict:
    """Computes IV for every raw column and drops those below threshold.

    Returns {"X", "feature_names", "kept_indices", "iv_by_name", "dropped"}.
    """
    iv_by_name = {}
    kept_idx, dropped = [], []
    for i, name in enumerate(feature_names):
        iv = compute_iv(X[:, i], y, bins=bins)
        iv_by_name[name] = iv
        if iv >= threshold:
            kept_idx.append(i)
        else:
            dropped.append((name, iv))
    return {
        "X": X[:, kept_idx],
        "feature_names": [feature_names[i] for i in kept_idx],
        "kept_indices": kept_idx,
        "iv_by_name": iv_by_name,
        "dropped": dropped,
    }


def prepare_features_from_dataframe(df, target_col: str, id_col: str | None = None):
    """Splits a DataFrame into (X, y, feature_names), excluding target_col and
    id_col from the raw feature pool. Requires pandas."""
    try:
        import pandas as pd  # noqa: F401
    except ImportError as e:
        raise ImportError("prepare_features_from_dataframe requires pandas") from e

    drop_cols = {target_col} | ({id_col} if id_col else set())
    feature_names = [c for c in df.columns if c not in drop_cols]
    X = df[feature_names].to_numpy(dtype=float)
    y = df[target_col].to_numpy()
    return X, y, feature_names


class IVFeatureStore:
    """Cumulative, threshold-gated store of derived features. Entries are
    never removed once added (only a rollback via `restore` can shrink it)."""

    def __init__(self, threshold: float = 0.02):
        self.threshold = threshold
        self.entries: dict[int, dict] = {}

    def add_if_qualifies(self, tree, iv: float, generation: int,
                          feature_names: list[str] | None = None) -> bool:
        if iv < self.threshold or tree.tree_id in self.entries:
            return False
        self.entries[tree.tree_id] = {
            "tree_id": tree.tree_id, "formula": tree.to_string(feature_names),
            "iv": iv, "generation": generation, "tree": tree,
        }
        return True

    def overall_iv(self) -> float:
        if not self.entries:
            return 0.0
        return float(np.mean([e["iv"] for e in self.entries.values()]))

    def snapshot(self) -> dict:
        return dict(self.entries)

    def restore(self, snapshot: dict) -> None:
        self.entries = dict(snapshot)

    def __len__(self) -> int:
        return len(self.entries)

    def summary(self, n: int | None = None) -> str:
        items = sorted(self.entries.values(), key=lambda e: e["iv"], reverse=True)
        if n:
            items = items[:n]
        lines = [f"IV feature store ({len(self.entries)} features, overall IV={self.overall_iv():.4f}):"]
        for e in items:
            lines.append(f"  id={e['tree_id']:>5}  iv={e['iv']:.4f}  gen={e['generation']:>3}  {e['formula']}")
        return "\n".join(lines)
