# UEFDS Test Report — Credit Bureau Dataset

**Date:** 2026-07-10
**Package:** uefds
**Scope:** Second end-to-end pipeline run, this time on a dataset shaped like
real credit bureau data (tradeline-level monthly delinquency codes, utilization
trend, inquiries, derogatory marks, trade age) rather than the generic
balance/payment columns used in the first test (`TEST_REPORT.md`).

---

## 1. Summary

| Metric | Result |
|---|---|
| Final model performance (AUC) | 0.9114 |
| Final model stability | 0.9965 |
| Feature funnel | 124 (IV store) → 14 (compressed) → 3 (selected) |
| Non-informative raw columns rejected pre-Stage-1? | Yes — all 3 dropped by the IV pre-filter before the GA ever ran |
| True signal recovered? | Yes — all 3 final features built from genuinely informative bureau attributes |

This run differs from the first test in a meaningful way: last time the
noise-control column barely survived the IV threshold (0.0201 vs. 0.02) and
had to be rejected downstream by fitness. This time, with a credit-bureau
attribute mix (some genuinely uninformative demographic/count fields, not
just one noise column), **the IV pre-filter correctly rejected all 3
non-informative raw columns before Stage 1 even started.**

---

## 2. Dataset design

Built to resemble a real credit bureau extract rather than a generic
balance ledger: 2,000 borrowers, bureau-standard flat attributes, and two
monthly tradeline histories of *different* depths (12-month delinquency
status, 6-month utilization) to stress the temporal-aggregation
partial-window logic differently than the first test.

| Column(s) | Role | Signal design |
|---|---|---|
| `bureau_id` | ID (excluded) | Sequential, never used as a feature |
| `serious_delinquency_90d` | Binary target | `1` when a composite risk score exceeds its median, plus noise |
| `num_inquiries_last_6m` | Flat, informative | More inquiries → higher risk |
| `oldest_trade_age_months` | Flat, informative | Older credit history → protective (lower risk) |
| `num_derogatory_marks` | Flat, informative | More derogatory marks → higher risk |
| `debt_to_income_ratio` | Flat, informative | Higher DTI → higher risk |
| `num_open_trades` | Flat, **no true signal** | Count of open trades, uncorrelated with risk by design |
| `num_dependents` | Flat, **no true signal** | Demographic control, uncorrelated with risk by design |
| `random_bureau_noise` | Flat, **pure noise** | Gaussian noise, explicit control |
| `payment_status_m1`…`m12` | Wide monthly (12 months) | Delinquency status code 0–4; recent months drive risk |
| `utilization_m1`…`m6` | Wide monthly (6 months) | Revolving utilization ratio; recent months drive risk |

**Engineered feature names fed into Stage 1** (33 total before IV pre-filter
— 7 flat + 13 payment-status temporal aggregates + 13 utilization temporal
aggregates, using windows of 3/6/12 months):

```
X0:  num_open_trades
X1:  num_inquiries_last_6m
X2:  oldest_trade_age_months
X3:  num_derogatory_marks
X4:  debt_to_income_ratio
X5:  num_dependents
X6:  random_bureau_noise
X7:  payment_status_last_month
X8:  payment_status_avg_last_3m
X9:  payment_status_min_last_3m
X10: payment_status_max_last_3m
X11: payment_status_zero_or_missing_count_last_3m
X12: payment_status_avg_last_6m
X13: payment_status_min_last_6m
X14: payment_status_max_last_6m
X15: payment_status_zero_or_missing_count_last_6m
X16: payment_status_avg_last_12m
X17: payment_status_min_last_12m
X18: payment_status_max_last_12m
X19: payment_status_zero_or_missing_count_last_12m
X20: utilization_last_month
X21: utilization_avg_last_3m
X22: utilization_min_last_3m
X23: utilization_max_last_3m
X24: utilization_zero_or_missing_count_last_3m
X25: utilization_avg_last_6m
X26: utilization_min_last_6m
X27: utilization_max_last_6m
X28: utilization_zero_or_missing_count_last_6m
X29: utilization_avg_last_12m
X30: utilization_min_last_12m
X31: utilization_max_last_12m
X32: utilization_zero_or_missing_count_last_12m
```

Note the 12-month `utilization_*_last_12m` aggregates only had 6 months of
real history to draw from (`utilization_m1`…`m6`) — exercising the
partial-window fallback (uses whatever's available up to the window size)
on a shallower group than either group in the first test.

**Pipeline configuration used:**

| Setting | Value |
|---|---|
| Temporal aggregation windows | 3, 6, 12 months |
| IV pre-filter / gate threshold | 0.02, patience 3 |
| Parent-terminal promotion | max 6, IV threshold 0.05 |
| Stage 1 | population 25, up to 14 generations, seed 11 |
| Stage 2 | population 15, 8 generations, cv_folds 3 |

---

## 3. Results by stage

**1. Target/id split & temporal aggregation**
25 raw features (after dropping id/target) → 33 columns after collapsing 18
monthly columns (12 payment-status + 6 utilization) into last-month +
windowed avg/min/max/zero-count features.
- rows: 2,000 · raw features: 25 · after aggregation: 33

**2. IV pre-filter**
3 of 33 columns dropped — all 3 are exactly the columns designed to carry no
real signal:

| Column | IV | Verdict |
|---|---|---|
| `num_dependents` | 0.0089 | Dropped (designed with no true signal) |
| `num_open_trades` | 0.0122 | Dropped (designed with no true signal) |
| `random_bureau_noise` | 0.0134 | Dropped (pure noise control) |

**3. Stage 1 — feature discovery**
Ran 6 generations (0–5) before the ordinary fitness no-improvement stop
fired. Best fitness (0.9751) was actually found in generation 0 — a
random-init tree, `mul(utilization_last_month, utilization_avg_last_3m)`,
happened to land directly on the strongest signal in the dataset. The IV-gate
rollback never triggered; overall store IV climbed every generation.
- best fitness: 0.9751 (gen 0) · Hall of Fame: 50 entries
- IV store: 124 features, overall IV 2.397 → 3.732 (monotonic climb, gen 0–5)
- parents promoted: 6 / 6 cap · terminal pool: 36 columns (30 raw + 6 promoted)

**4. Compression**
Correlation clustering (τ=0.9) collapsed the Hall of Fame's redundant
near-duplicates — many formulas repeat the same
`mul(utilization_last_month, utilization_avg_last_3m)` core wrapped in
different outer operators.
- 50 → 14 candidates

All 14 surviving candidate feature names (formulas), highest fitness first:

| # | Fitness | Formula (candidate feature name) |
|---|---|---|
| 1 | 0.9751 | `mul(utilization_last_month, utilization_avg_last_3m)` |
| 2 | 0.8702 | `power(exp(max(normalize(payment_status_zero_or_missing_count_last_12m), utilization_avg_last_3m)), square(normalize(exp(add(payment_status_zero_or_missing_count_last_12m, utilization_zero_or_missing_count_last_12m)))))` |
| 3 | 0.8244 | `power(add(add(rank(add(add(mul(utilization_last_month, utilization_avg_last_3m), num_derogatory_marks), num_inquiries_last_6m)), num_derogatory_marks), num_inquiries_last_6m), add(add(log(add(add(mul(utilization_last_month, utilization_avg_last_3m), num_derogatory_marks), num_inquiries_last_6m)), num_derogatory_marks), num_inquiries_last_6m))` |
| 4 | 0.7625 | `add(add(mul(utilization_last_month, utilization_avg_last_3m), num_derogatory_marks), num_inquiries_last_6m)` |
| 5 | 0.7549 | `add(add(log(payment_status_avg_last_6m), num_derogatory_marks), num_inquiries_last_6m)` |
| 6 | 0.7256 | `log(abs(rank(utilization_avg_last_12m)))` |
| 7 | 0.7235 | `add(add(log(add(add(mul(utilization_last_month, utilization_avg_last_3m), num_derogatory_marks), num_inquiries_last_6m)), num_derogatory_marks), num_inquiries_last_6m)` |
| 8 | 0.7194 | `mul(utilization_last_month, add(add(log(payment_status_avg_last_6m), num_derogatory_marks), num_inquiries_last_6m))` |
| 9 | 0.7135 | `exp(square(abs(payment_status_min_last_3m)))` |
| 10 | 0.7115 | `add(mul(utilization_last_month, utilization_avg_last_3m), num_derogatory_marks)` |
| 11 | 0.7023 | `normalize(exp(add(payment_status_zero_or_missing_count_last_12m, mul(utilization_last_month, utilization_avg_last_3m))))` |
| 12 | 0.6958 | `power(exp(max(normalize(payment_status_zero_or_missing_count_last_12m), utilization_avg_last_3m)), square(normalize(exp(add(payment_status_zero_or_missing_count_last_12m, mul(utilization_last_month, utilization_avg_last_3m))))))` |
| 13 | 0.6823 | `log1p(min(utilization_avg_last_6m, normalize(utilization_min_last_6m)))` |
| 14 | 0.6753 | `mul(utilization_last_month, square(normalize(exp(add(payment_status_zero_or_missing_count_last_12m, utilization_zero_or_missing_count_last_12m)))))` |

**5. Stage 2 — feature selection**
Best fitness climbed 0.7815 → 0.7910 across 8 generations (improvements at
gen 1 and gen 3).
- Final selected features (3):
  - `add(add(mul(utilization_last_month, utilization_avg_last_3m), num_derogatory_marks), num_inquiries_last_6m)`
  - `add(add(log(payment_status_avg_last_6m), num_derogatory_marks), num_inquiries_last_6m)`
  - `normalize(exp(add(payment_status_zero_or_missing_count_last_12m, mul(utilization_last_month, utilization_avg_last_3m))))`
- performance (AUC): **0.9114** · stability: **0.9965** · SHAP efficiency: **1.00**
- simplicity: 0.733 · count_penalty: 0.375 · combined fitness: 0.7910

**6. Materialize final dataset**
`materialize_dataset` re-evaluated the three winning formulas against the
extended feature matrix and produced a real (2,000 × 3) array with no index
errors.

---

## 4. Key findings

- **IV pre-filter did real work this time.** All 3 columns engineered to
  carry no signal (`num_dependents`, `num_open_trades`,
  `random_bureau_noise`) were correctly dropped *before* Stage 1 ran at all
  — a cleaner rejection than the first test, where the noise control barely
  cleared the threshold and had to be filtered out downstream by fitness
  instead.
- **Recovered the true signal, from multiple sources.** All 3 final selected
  features are built from genuinely informative attributes:
  `utilization_last_month`/`avg_last_3m`, `num_derogatory_marks`,
  `num_inquiries_last_6m`, `payment_status_avg_last_6m`, and
  `payment_status_zero_or_missing_count_last_12m` — none touch a
  non-informative column.
- **A strong feature was found by chance in generation 0** — the top
  Hall-of-Fame formula (`mul(utilization_last_month, utilization_avg_last_3m)`,
  fitness 0.9751) was a random-init individual, not something bred over
  generations. Compression and Stage 2 still correctly recognized and kept
  building on it.
- **`debt_to_income_ratio` and `oldest_trade_age_months` survived the IV
  pre-filter but didn't make the final cut** — both are genuinely
  informative by design, but weaker relative to the utilization/derogatory/
  inquiry signal in this particular draw, and Stage 2 didn't select any
  candidate built from them. Not a defect — a reminder that "cleared IV
  screening" and "made the final model" are different bars.
- **Cross-stage handoffs held again**, now on a dataset with mismatched
  monthly-history depths across the two temporal groups (12 vs. 6 months) —
  no index errors through compression, Stage 2, or materialization.

---

*Report generated from a live run; no results fabricated or extrapolated.
See `TEST_REPORT.md` for the first (balance/payment) dataset test.*
