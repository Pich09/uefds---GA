"""
UEFDS Temporal Aggregation Preprocessing (runs before Stage 1)

Many raw datasets carry a variable's history as separate monthly columns in
wide format, e.g.:

    balance_m1, balance_m2, ..., balance_m12
    payment_m1, payment_m2, ..., payment_m12

where "m1" is the most recent month and higher numbers are further back.
This module detects those column groups by naming pattern and turns each
one into rolling-window aggregate features (last month, last-N-months
avg/min/max, and a zero-or-missing occurrence count) — new scalar columns
that get appended to the raw feature pool Stage 1 draws its tree terminals
from. Stage 1's GA itself is untouched; this only enriches its input.
"""

from __future__ import annotations
import re
import numpy as np

DEFAULT_PATTERN = r"^(?P<base>.+?)_[mM](?:onth)?(?P<n>\d+)$"
DEFAULT_WINDOWS = (3, 5, 6)


def detect_time_series_groups(feature_names: list[str], pattern: str = DEFAULT_PATTERN
                               ) -> dict[str, dict[int, int]]:
    """Groups column indices by base variable name using a `<base>_m<N>` style
    naming convention (N=1 is assumed most recent). Returns
    {base_name: {month_number: column_index}}; bases with fewer than 2
    matched months are dropped (not enough history to aggregate)."""
    regex = re.compile(pattern)
    groups: dict[str, dict[int, int]] = {}
    for idx, name in enumerate(feature_names):
        m = regex.match(name)
        if not m:
            continue
        groups.setdefault(m.group("base"), {})[int(m.group("n"))] = idx
    return {base: months for base, months in groups.items() if len(months) >= 2}


def build_temporal_features(X: np.ndarray, feature_names: list[str],
                             groups: dict[str, dict[int, int]] | None = None,
                             windows: tuple[int, ...] = DEFAULT_WINDOWS,
                             pattern: str = DEFAULT_PATTERN) -> tuple[np.ndarray, list[str]]:
    """For each detected time-series group, computes:
        {base}_last_month                          — value at month 1 (most recent)
        {base}_avg_last_{w}m / min / max            — over whatever months <= w are present
        {base}_zero_or_missing_count_last_{w}m      — count of 0 or NaN entries in that window

    Windows use whatever history is actually available up to w months
    (partial coverage if fewer than w monthly columns exist for that base).
    Returns (new_columns_matrix, new_column_names) — does not include the
    original raw columns; combine with `augment_with_temporal_features`
    for that.
    """
    if groups is None:
        groups = detect_time_series_groups(feature_names, pattern)

    new_cols, new_names = [], []
    for base, month_map in sorted(groups.items()):
        m1_idx = month_map.get(1)
        if m1_idx is not None:
            new_cols.append(X[:, m1_idx].astype(float))
            new_names.append(f"{base}_last_month")

        for w in windows:
            idxs = [month_map[n] for n in sorted(month_map) if n <= w]
            if len(idxs) < 2:
                continue
            block = X[:, idxs].astype(float)
            with np.errstate(invalid="ignore"):
                avg = np.nanmean(block, axis=1)
                mn = np.nanmin(block, axis=1)
                mx = np.nanmax(block, axis=1)
            zero_or_missing = (np.isnan(block) | (block == 0)).sum(axis=1).astype(float)
            new_cols.extend([avg, mn, mx, zero_or_missing])
            new_names.extend([
                f"{base}_avg_last_{w}m", f"{base}_min_last_{w}m",
                f"{base}_max_last_{w}m", f"{base}_zero_or_missing_count_last_{w}m",
            ])

    if not new_cols:
        return np.empty((X.shape[0], 0)), []
    return np.column_stack(new_cols), new_names


def augment_with_temporal_features(X: np.ndarray, feature_names: list[str],
                                    windows: tuple[int, ...] = DEFAULT_WINDOWS,
                                    pattern: str = DEFAULT_PATTERN,
                                    drop_raw_monthly_columns: bool = False
                                    ) -> tuple[np.ndarray, list[str]]:
    """Convenience wrapper: detects time-series groups, builds their temporal
    aggregate features, and concatenates them onto the (optionally-trimmed)
    raw feature set. This is the combined X/feature_names you feed into
    run_stage1 (or the IV pre-filter first)."""
    groups = detect_time_series_groups(feature_names, pattern)
    temporal_X, temporal_names = build_temporal_features(X, feature_names, groups, windows, pattern)

    if drop_raw_monthly_columns:
        monthly_idxs = {idx for months in groups.values() for idx in months.values()}
        keep_idxs = [i for i in range(len(feature_names)) if i not in monthly_idxs]
    else:
        keep_idxs = list(range(len(feature_names)))

    base_X = X[:, keep_idxs]
    base_names = [feature_names[i] for i in keep_idxs]

    if temporal_X.shape[1] == 0:
        return base_X, base_names
    return np.column_stack([base_X, temporal_X]), base_names + temporal_names
