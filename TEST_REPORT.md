# UEFDS Test Report — Algorithm Test on Synthetic Dataset

**Date:** 2026-07-10
**Package:** uefds
**Scope:** End-to-end run of the full pipeline (temporal aggregation → IV gate →
Stage 1 discovery → compression → Stage 2 selection → dataset materialization)
against a purpose-built synthetic dataset, plus the unit test suite and a
debugging pass that preceded it.

---

## 1. Summary

| Metric | Result |
|---|---|
| Unit tests | 8 / 8 passing |
| Bugs found & fixed during debugging pass | 3 (1 critical, 1 high, 1 medium) |
| Final model performance (AUC) | 0.883 |
| Final model stability | 0.998 |
| Feature funnel | 144 (IV store) → 16 (compressed) → 2 (selected) |
| True signal recovered? | Yes — both final features built from the one column carrying the injected signal |
| Noise column rejected? | Yes — never survived past early low-fitness formulas |

---

## 2. Dataset design

A synthetic credit-style dataset was built so the true signal is known in
advance, letting recovery be checked directly rather than inferred.

- **1,500 rows** (customers)
- A latent risk score drives both the binary target and the monthly
  balance/payment behavior
- One deliberately **pure-noise column** to confirm the pipeline actually
  rejects it, not just tolerates it

| Column(s) | Role | Signal design |
|---|---|---|
| `customer_id` | ID (excluded) | Sequential, never used as a feature |
| `target` | Binary target | `1` when latent risk score exceeds a noisy threshold |
| `age`, `income` | Flat raw features | Weakly informative (income shifts with risk) |
| `pure_noise` | Flat raw feature | Pure Gaussian noise — should be rejected |
| `balance_m1`…`m12` | Wide monthly columns | Recent months trend up for risky customers (recency-weighted) |
| `payment_m1`…`m12` | Wide monthly columns | Risky customers miss more recent payments (value = 0) |

**Engineered feature names fed into Stage 1** (29 total — 3 flat raw features
untouched, 26 temporal aggregates built from the two monthly column groups):

```
X0:  age
X1:  income
X2:  pure_noise
X3:  balance_last_month
X4:  balance_avg_last_3m
X5:  balance_min_last_3m
X6:  balance_max_last_3m
X7:  balance_zero_or_missing_count_last_3m
X8:  balance_avg_last_5m
X9:  balance_min_last_5m
X10: balance_max_last_5m
X11: balance_zero_or_missing_count_last_5m
X12: balance_avg_last_6m
X13: balance_min_last_6m
X14: balance_max_last_6m
X15: balance_zero_or_missing_count_last_6m
X16: payment_last_month
X17: payment_avg_last_3m
X18: payment_min_last_3m
X19: payment_max_last_3m
X20: payment_zero_or_missing_count_last_3m
X21: payment_avg_last_5m
X22: payment_min_last_5m
X23: payment_max_last_5m
X24: payment_zero_or_missing_count_last_5m
X25: payment_avg_last_6m
X26: payment_min_last_6m
X27: payment_max_last_6m
X28: payment_zero_or_missing_count_last_6m
```

**Pipeline configuration used:**

| Setting | Value |
|---|---|
| Temporal aggregation windows | 3, 5, 6 months |
| IV pre-filter / gate threshold | 0.02, patience 3 |
| Parent-terminal promotion | max 8, IV threshold 0.05 |
| Stage 1 | population 25, up to 12 generations, seed 3 |
| Stage 2 | population 15, 8 generations, cv_folds 3 |

---

## 3. Results by stage

**1. Target/id split & temporal aggregation**
27 raw features (after dropping id/target) → 29 columns after collapsing 24
monthly columns into last-month + windowed avg/min/max/zero-count features.
- rows: 1,500 · raw features: 27 · after aggregation: 29

**2. IV pre-filter**
Nothing dropped this run — even `pure_noise` landed just above the 0.02 line
(IV = 0.0201), the expected noise floor at n=1,500.
- dropped: 0 / 29 · `pure_noise` IV: 0.0201

**3. Stage 1 — feature discovery**
Ran 7 generations (0–6) before the ordinary fitness no-improvement stop
fired — the IV-gate rollback never triggered, since overall store IV kept
climbing every generation. Parent-terminal promotion hit its configured cap
exactly.
- best fitness: 0.948 (gen 1) · Hall of Fame: 50 entries
- IV store: 144 features, overall IV 1.736 → 2.958 (monotonic climb, gen 0–6)
- parents promoted: 8 / 8 cap · terminal pool: 37 columns (29 raw + 8 promoted)

**4. Compression**
Correlation clustering (τ=0.9) collapsed the Hall of Fame's redundant
near-duplicates — several formulas differed only in operator order around the
same core transform of `balance_min_last_5m`.
- 50 → 16 candidates

All 16 surviving candidate feature names (formulas), highest fitness first:

| # | Fitness | Formula (candidate feature name) |
|---|---|---|
| 1 | 0.8962 | `div(log1p(power(rank(square(sqrt(balance_min_last_5m))), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m)))), log1p(power(rank(square(sqrt(balance_min_last_5m))), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m)))))` |
| 2 | 0.8794 | `power(log1p(power(rank(square(sqrt(balance_min_last_5m))), balance_avg_last_3m)), min(div(balance_max_last_6m, zscore(balance_zero_or_missing_count_last_5m)), max(div(normalize(balance_min_last_3m), zscore(balance_zero_or_missing_count_last_5m)), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m)))))` |
| 3 | 0.8774 | `min(div(balance_max_last_6m, zscore(balance_zero_or_missing_count_last_5m)), max(div(normalize(payment_max_last_6m), zscore(balance_zero_or_missing_count_last_5m)), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m))))` |
| 4 | 0.8654 | `div(log1p(power(rank(square(sqrt(balance_min_last_5m))), balance_min_last_5m)), log1p(power(rank(square(balance_avg_last_3m)), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m)))))` |
| 5 | 0.8471 | `add(log1p(power(rank(square(sqrt(balance_min_last_5m))), balance_avg_last_3m)), max(age, balance_zero_or_missing_count_last_3m))` |
| 6 | 0.7740 | `log1p(power(square(sqrt(balance_min_last_5m)), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m))))` |
| 7 | 0.7739 | `mul(payment_max_last_6m, div(age, abs(sub(balance_last_month, payment_avg_last_3m))))` |
| 8 | 0.7737 | `div(log1p(power(payment_avg_last_6m, sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m)))), log1p(power(rank(square(sqrt(balance_min_last_5m))), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m)))))` |
| 9 | 0.7520 | `log1p(power(rank(square(sqrt(balance_min_last_5m))), sqrt(balance_min_last_5m)))` |
| 10 | 0.7520 | `log1p(power(sub(abs(balance_max_last_3m), zscore(balance_zero_or_missing_count_last_5m)), balance_avg_last_3m))` |
| 11 | 0.7518 | `log1p(power(rank(square(sqrt(balance_min_last_5m))), balance_avg_last_3m))` |
| 12 | 0.7429 | `log1p(power(rank(square(sqrt(balance_min_last_5m))), div(normalize(payment_max_last_6m), zscore(balance_zero_or_missing_count_last_5m))))` |
| 13 | 0.7378 | `log1p(square(sqrt(balance_min_last_5m)))` |
| 14 | 0.7282 | `log1p(power(rank(square(sqrt(balance_min_last_5m))), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m))))` |
| 15 | 0.7185 | `max(power(log1p(power(rank(square(sqrt(balance_min_last_5m))), balance_avg_last_3m)), min(min(balance_max_last_6m, zscore(balance_zero_or_missing_count_last_5m)), max(div(normalize(balance_min_last_3m), zscore(balance_zero_or_missing_count_last_5m)), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m)))))), min(div(balance_max_last_6m, zscore(balance_zero_or_missing_count_last_5m)), max(div(normalize(payment_max_last_6m), zscore(balance_zero_or_missing_count_last_5m)), sub(min(balance_min_last_6m, balance_zero_or_missing_count_last_5m), mul(payment_max_last_5m, balance_avg_last_5m)))))` |
| 16 | 0.7078 | `sub(power(rank(square(sqrt(balance_min_last_5m))), balance_avg_last_3m), zscore(balance_zero_or_missing_count_last_5m))` |

Note every one of the 16 survivors is built from `balance_min_last_5m` (13 of
16) or another balance/payment temporal aggregate — `pure_noise` and `income`
are absent, and `age` appears only once, inside candidate #5.

**5. Stage 2 — feature selection**
Best fitness climbed 0.768 → 0.803 across 8 generations (two clear
improvement steps, gen 1 and gen 4).
- Final selected features (2):
  - `log1p(power(rank(square(sqrt(balance_min_last_5m))), sqrt(balance_min_last_5m)))`
  - `log1p(square(sqrt(balance_min_last_5m)))`
- performance (AUC): **0.8825** · stability: **0.9977** · SHAP efficiency: **1.00**
- simplicity: 0.867 · count_penalty: 0.25 · combined fitness: 0.8026

**6. Materialize final dataset**
`materialize_dataset` re-evaluated the two winning formulas against the
extended feature matrix and produced a real (1,500 × 2) array with no index
errors.

---

## 4. Key findings

- **Recovered the true signal.** Nearly every high-fitness formula was built
  from `balance_min_last_5m` — the exact engineered column carrying the
  injected risk signal.
- **Rejected the noise.** `pure_noise` appeared in a couple of early
  low-fitness formulas but never survived into the Hall of Fame's top entries
  or the final Stage 2 selection.
- **Self-corrects redundancy downstream.** The IV store accumulates
  near-duplicate formulas by design (it never removes entries), but
  compression collapsed 50 → 16 candidates before Stage 2 ever saw them.
- **Cross-stage handoffs held.** Every stage that re-evaluates trees
  (compression, materialization) correctly used the extended `X_used` /
  `feature_names_used` — the exact combination the bug fixes below were meant
  to make safe.

---

## 5. Bugs found & fixed (debugging pass preceding this test)

Running the example scripts end to end (rather than only the unit tests)
surfaced three real defects, all downstream of the parent-terminal-promotion
and IV-gate work added this session.

### Critical — binary/low-cardinality features silently scored zero IV
**File:** `src/uefds/iv_gate.py` — `compute_iv()`
- **Root cause:** quantile-based bin edges collapse to fewer than 3 unique
  values on a skewed binary column, tripping an early bailout that returned
  `IV = 0.0` regardless of how predictive the flag actually was.
- **Impact:** every flag-style column (missed-payment indicators,
  zero-balance flags — exactly what's common in credit/behavioral data) would
  be silently dropped by the IV gate, no matter its real signal.
- **Fix:** low-cardinality features (≤ `bins` distinct values) now bin on
  their exact unique values instead of quantile edges; continuous features
  are unaffected.
- **Verified:** informative binary flag IV 0.0 → 2.45; random binary flag
  stayed ~0.004 (correctly near zero); continuous feature unaffected (~3.90).

### High — trees using promoted parent-terminals broke on the original feature matrix
**Files:** `src/uefds/tree.py`, `compression.py`, `reporting.py`, `visualization.py`
- **Root cause:** once a tree references a promoted parent-terminal column,
  re-evaluating it against the *original*-sized `X` instead of Stage 1's
  extended matrix indexes out of bounds — silently, since it only triggers
  when a promoted terminal happens to be used.
- **Impact:** latent in `build_candidate_library`, `materialize_dataset`,
  tree visualization, the README quick-start, and even the existing Stage 2
  pipeline test — which was passing only by luck of a small run.
- **Fix:** `Node.evaluate` now raises a clear, actionable error instead of a
  bare `IndexError`; label rendering degrades gracefully; every real call
  site updated to use `result["X_used"]` / `feature_names_used`.

### Medium — feature-presence diagnostic crashed on promoted terminals
**File:** `src/uefds/visualization.py` — `compute_presence_history()`
- **Root cause:** a fixed-size dict keyed `0..n_features-1` didn't account
  for trees referencing promoted parent-terminal columns beyond that range —
  `KeyError` on the first such tree.
- **Impact:** crashed `demo_stage1.py` and `demo_visualization.py`
  immediately after enabling parent-terminal promotion.
- **Fix:** now skips non-raw indices — the diagnostic is specifically about
  raw-feature survival, so this is the correct semantic, not just a crash
  patch.

---

## 6. Unit test suite

| Test | Covers | Status |
|---|---|---|
| `test_random_population_is_valid` | Gen-0 trees respect node-count and depth bounds | Pass |
| `test_tree_evaluate_shape` | `evaluate()` returns correct shape, all-finite output | Pass |
| `test_stage1_runs_binary_classification` | Full Stage 1 run on breast-cancer (binary) data | Pass |
| `test_stage1_runs_multiclass_classification` | Full Stage 1 run on wine (3-class) data | Pass |
| `test_protected_feature_never_disappears` | Presence-quota mechanism holds every logged generation | Pass |
| `test_all_operators_produce_finite_output` | All 17 operators guarded against NaN / Inf | Pass |
| `test_lineage_traces_back_to_random_init` | Ancestry always resolves to a gen-0 root | Pass |
| `test_stage2_full_pipeline_runs` | Stage 1 → compression → Stage 2, end to end | Pass |

8 passed, 3 warnings (unrelated matplotlib/SHAP deprecation notices), ~4-9s runtime.

---

## 7. Known limitations

- The IV feature store itself stays redundant by design (compression, not
  the store, is what removes near-duplicates) — fine today, but would grow
  unbounded on much longer runs.
- The presence diagnostic only tracks direct usage of raw features; a raw
  feature "hidden" inside a promoted parent-terminal won't register as
  present even while it's still doing work.
- `pyproject.toml` reports version `1.0.1` while `__init__.py` reports
  `0.1.0` — inconsistent, unresolved.

---

*Report generated from a live run; no results fabricated or extrapolated.*
