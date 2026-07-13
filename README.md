# UEFDS: Universal Evolutionary Feature Discovery and Selection Framework

UEFDS is a feature-evolution pipeline for automated feature engineering, purpose-built for credit/behavioral-scoring-style tabular data:

0. (Optional) Temporal aggregation collapses wide monthly history columns (e.g. `balance_m1..m12`) into last-month/windowed avg/min/max/occurrence features.
1. (Optional) IV pre-filter drops raw features with no real signal before Stage 1 ever runs.
2. Stage 1 creates many new feature formulas from your raw features, optionally gated by Information Value (IV) and reusing its own best formulas as new terminals ("parent-terminal promotion").
3. Compression keeps only distinct survivors (removes near-duplicates).
4. Stage 2 chooses the final survivor subset for model training and usage.

The goal is to produce a large, useful feature library for users to reuse, then a compact final subset for deployment, with lineage tracking so every surviving feature can be traced back to its parents.

## 1) What Problem This Solves

Many datasets need feature engineering before models perform well. Manually crafting features is slow and fragile. UEFDS automates this process by:

- Growing a large pool of derived feature formulas from raw inputs.
- Evolving and scoring formulas generation by generation.
- Keeping stronger, less redundant feature survivors.
- Returning both an expandable candidate library and a final selected subset.

## 2) End-to-End Pipeline

```mermaid
flowchart TD
    A[Raw X, y] --> B[Stage 1: Feature Discovery]
    B --> C[All Generated Features]
    C --> D[Hall of Fame Survivors]
    D --> E[Compression: Keep Distinct Survivors]
    E --> F[Candidate Feature Library for User]
    F --> G[Stage 2: Final Survivor Subset]
    G --> H[Best Subset + Final XGBoost Model]
```

### Feature Evolution View (What Survives)

```mermaid
flowchart LR
    R[Raw Features] --> G0[Gen 0: Random Features]
    G0 --> G1[Gen 1: New Derived Features]
    G1 --> G2[Gen 2: More Derived Features]
    G2 --> HF[Hall of Fame Survivors]
    HF --> CP[Compressed Survivors]
    CP --> S2[Stage 2 Subset Survivors]
```

Think of UEFDS as survival-of-the-most-useful-features, not survival-of-operations.

## 3) Installation

### Core + Dev + Visualization

```bash
pip install -e ".[dev,viz]"
```

Core dependencies include:

- numpy
- scikit-learn
- scipy
- xgboost
- shap

Optional extras:

- dev: pytest
- viz: matplotlib

## 4) Quick Start

```python
import numpy as np
from sklearn.datasets import load_breast_cancer

from uefds import (
    Stage1Config,
    run_stage1,
    build_candidate_library,
    Stage2Config,
    run_stage2,
)

# Load data
bundle = load_breast_cancer()
X, y = bundle.data, bundle.target
feature_names = list(bundle.feature_names)

# Stage 1: discover candidate formulas
stage1_result = run_stage1(
    X,
    y,
    feature_names,
    Stage1Config(
        population_size=40,
        n_generations=15,
        task="classification",
        protected_features=[0],
        presence_quota_k=2,
        seed=42,
    ),
)

print(stage1_result["hall_of_fame"].summary(n=5))

# Compress Hall of Fame into candidate library.
# Use X_used/feature_names_used, not the original X/feature_names: Stage 1
# may have promoted its own best formulas into the terminal pool
# (Stage1Config.include_parent_terminals, default on), so some trees
# reference columns beyond the original raw feature matrix.
candidates = build_candidate_library(
    stage1_result["hall_of_fame"],
    stage1_result["trees_by_id"],
    stage1_result["X_used"],
    stage1_result["feature_names_used"],
    tau=0.9,
    top_n=30,
)

X_candidates = np.column_stack([c.values for c in candidates])

# Stage 2: evolve best subset
stage2_result = run_stage2(
    candidates,
    X_candidates,
    y,
    Stage2Config(
        population_size=20,
        n_generations=10,
        task="classification",
        min_features=2,
        max_features=min(10, len(candidates)),
        cv_folds=3,
        seed=42,
    ),
)

print("Best formulas:")
for f in stage2_result["best_formulas"]:
    print(" ", f)

print("Final metrics:", stage2_result["final_metrics"])
```

## 5) Temporal Aggregation (Optional Preprocessing)

Behavioral/credit data is often wide-format monthly history: `balance_m1..m12`, `payment_status_m1..m12`, with `m1` = most recent month. `augment_with_temporal_features` auto-detects these groups and collapses each one into last-month plus windowed summary features, so Stage 1 gets compact, information-dense terminals instead of 12 raw monthly columns per attribute.

```python
from uefds import augment_with_temporal_features

X_aug, feature_names_aug = augment_with_temporal_features(
    X, feature_names, windows=(3, 5, 6), drop_raw_monthly_columns=True,
)
```

For a detected group `<base>_m<N>`, each window `w` produces:

- `<base>_last_month` (from `m1`, emitted once regardless of window list)
- `<base>_avg_last_{w}m`, `<base>_min_last_{w}m`, `<base>_max_last_{w}m`
- `<base>_zero_or_missing_count_last_{w}m`

If a group has fewer months than a requested window, the window falls back to whatever history is actually available (partial-window aggregation) rather than erroring. Detection uses the regex `^(?P<base>.+?)_[mM](?:onth)?(?P<n>\d+)$` by default (`detect_time_series_groups` exposes the raw grouping if you need to inspect it first).

## 6) IV Pre-Filter and In-Loop IV Gate (Optional, Binary Classification)

For credit/behavioral scoring, [Information Value (IV)](https://en.wikipedia.org/wiki/Weight_of_evidence) is a standard pre-modeling screen. UEFDS supports IV at two points:

**Pre-filter, before Stage 1 runs at all** — drop raw features with IV below a threshold so the GA never wastes generations on noise:

```python
from uefds import screen_raw_features

screen = screen_raw_features(X, y, feature_names, threshold=0.02)
X_kept, names_kept = screen["X"], screen["feature_names"]
print(f"{len(screen['dropped'])} columns dropped:", screen["dropped"])
```

**In-loop gate, during Stage 1** — every derived feature's IV is checked each generation; qualifiers accumulate in a growing `IVFeatureStore`, and the run tracks "overall IV" (mean IV across the store) generation by generation. If overall IV declines, or stays flat for `iv_patience` consecutive generations, Stage 1 rolls back to the best generation's feature store and stops early:

```python
from uefds import Stage1Config, run_stage1

config = Stage1Config(
    task="classification",
    enable_iv_gate=True,
    iv_threshold=0.02,       # per-feature IV floor to enter the store
    iv_bins=10,              # quantile bins for WOE/IV (falls back to exact-value bins when a feature has few unique values)
    iv_stability_epsilon=1e-4,  # overall-IV change below this counts as "stable", not "improving"
    iv_patience=3,            # consecutive non-improving generations before rollback + stop
)
result = run_stage1(X, y, feature_names, config)

store = result["iv_feature_store"]
print(f"IV store: {len(store)} features, overall IV={store.overall_iv():.4f}")
print(result["iv_gen_history"])  # per-generation overall IV trace
```

`compute_iv` (WOE/IV core) and `prepare_features_from_dataframe` (pandas convenience loader that splits off a target and optional id column) are also exported directly if you want to compute IV outside the gate.

## 7) Parent-Terminal Promotion (Stage 1 Terminal Pool Growth)

By default (`Stage1Config.include_parent_terminals=True`), each generation's elite trees are evaluated and appended to the working feature matrix as new columns, so later generations can reference a strong evolved formula directly as a single leaf — not only recombine it via whole-subtree crossover. This lets Stage 1 build on its own best discoveries instead of only ever combining raw features.

```python
config = Stage1Config(
    task="classification",
    include_parent_terminals=True,
    max_parent_terminals=6,        # cap on total promoted-parent columns (None = uncapped)
    parent_iv_threshold=0.05,      # optional: only promote elites whose IV clears this bar (binary target only)
)
result = run_stage1(X, y, feature_names, config)

print(f"parents promoted: {len(result['parent_terminal_ids'])}")
print(f"terminal pool size: {result['X_used'].shape[1]}")  # n_raw_features + promoted parents
```

Because the terminal pool can grow beyond the original raw `X`, always use `result["X_used"]` / `result["feature_names_used"]` — never the original `X`/`feature_names` — for anything downstream that re-evaluates Stage 1 trees (compression, `materialize_dataset`, visualization). `result["n_raw_features"]` tells you how many of those columns are original raw features vs. promoted parents.

## 7b) Evolution Mode: Elitism (default) vs. Generational

`Stage1Config.evolution_mode` selects how Stage 1 breeds each generation:

- `"elitism"` (default): tournament selection across the whole scored population; the reigning best individual(s) are cloned forward unchanged each round (elitism) until something beats them; breeding mixes subtree-swap crossover, combination-merge, and mutation-only. This is what every other example in this README uses.
- `"generational"`: a stricter, literal reading of "genetic algorithm". Generation 0 is one random operation applied directly to raw features (e.g. `log(age)`, not a randomly-grown deep tree). Every later generation is built *only* by combining 2-3 individuals sampled (fitness-weighted) from the immediately preceding generation — no elitism carryover, no cross-generation selection, no subtree-level crossover. Each combined parent is materialized as a new terminal column first (the same trick `include_parent_terminals` uses), so child tree depth stays constant across generations instead of compounding.

```python
config = Stage1Config(
    task="classification",
    evolution_mode="generational",
    generational_k_choices=(2, 3),   # how many previous-generation parents to fold into each child
    include_parent_terminals=False,  # generational mode already grows its own terminal pool each round
)
result = run_stage1(X, y, feature_names, config)
```

See `examples/demo_generational_mode.py` for a full run, and compare its generation-by-generation lineage (every champion's `parent_ids` trace back 2-3 individuals from the immediately preceding generation) against `demo_stage1.py`'s log under the default mode, where the same tree/tree_id often wins "best of generation" for several rounds in a row before anything beats it.

## 8) Column Reporting and Dataset Materialization

`Stage1Config(show_columns=True)` prints the input column names before Stage 1 starts, the newly created formulas each generation, and the final Hall of Fame formulas at the end — useful for following what the GA is actually building without digging through tree objects.

`Stage1Config(show_baseline_performance=True)` runs one extra step before Stage 1 starts: it trains on the raw, un-evolved feature set (k-fold CV via the same XGBoost model engine Stage 2 uses) and prints that baseline AUC/R² alongside the raw feature names. This gives you a fixed reference point to compare each stage's output against as it happens, instead of only seeing a final number after the whole pipeline finishes:

```python
config = Stage1Config(task="classification", show_baseline_performance=True, baseline_cv_folds=3)
result = run_stage1(X, y, feature_names, config)
```

Combine with `show_columns=True`, `show_best_tree_each_generation=True` (Stage 1) and `Stage2Config(show_best_subset_each_generation=True)` to see the raw-feature baseline, every generation's newly created formulas/subsets, and the final result — full progress end to end rather than just the final artifact. The same building blocks are exported individually:

```python
from uefds import print_input_columns, print_new_formulas, print_final_formulas, print_baseline_performance, materialize_dataset

print_baseline_performance(X, y, feature_names, task="classification")
print_input_columns(feature_names)
print_new_formulas(result["evolution_history"], generation=3, feature_names=result["feature_names_used"])
print_final_formulas(result["hall_of_fame"], n=10)

# Explicitly compute a real dataset from chosen formulas (raw feature values -> derived columns)
dataset = materialize_dataset(
    result["trees_by_id"], tree_ids=[result["best_tree_id"]],
    X=result["X_used"], feature_names=result["feature_names_used"],
    show_data=True, n_preview=5,
)
dataset["columns"]  # formula strings, one per selected tree
dataset["data"]     # ndarray, one column per selected tree
```

## 9) Stage 1: Feature Discovery

### What evolves in Stage 1

Each chromosome is one candidate feature formula (represented internally as an expression tree):

- Leaves reference raw feature indices.
- Internal structure defines how a new derived feature is computed.
- The output of each chromosome is a feature vector over all rows.

### Fitness function

Stage 1 fitness is a weighted sum:

$$
F_i = w_Q Q_i + w_D D_i + w_S S_i
$$

Where:

- $Q_i$: quality score (mutual information with target)
- $D_i$: diversity score ($1 - \max |corr|$ against already-kept features in evaluation pass)
- $S_i$: simplicity score from tree size

Default Stage 1 weights:

- quality: 0.5
- diversity: 0.3
- simplicity: 0.2

### How feature survivors are chosen each generation

- Every generated feature gets a fitness score (quality + diversity + simplicity).
- Top features survive directly via elitism.
- Additional features are created from survivors and re-scored.
- Over generations, weak/redundant features are naturally filtered out.

Internal breeding operators exist, but from a user perspective the key output is the survivor feature pool, not the operator details.

### Protection mechanism

You can protect important raw features by index using:

- protected_features
- presence_quota_k

UEFDS enforces a minimum population presence for protected features each generation.

### Stage 1 output keys

run_stage1 returns:

- hall_of_fame: top formulas archive
- operator_learner: operator success tracker
- evolution_history: generation and lineage records
- final_population: last generation trees
- trees_by_id: dictionary of created trees by tree_id
- best_tree_id: best overall tree_id from Hall of Fame
- iv_feature_store: cumulative `IVFeatureStore` of every feature that ever cleared the IV gate (populated even if `enable_iv_gate=False`, just without gating)
- iv_gen_history: per-generation overall-IV trace, or `None` if `enable_iv_gate=False`
- raw_feature_names_kept: raw feature names that survived the pre-Stage-1 IV filter (before any parent-terminal growth)
- X_used / feature_names_used: the feature matrix and names actually referenced by Stage 1 trees, including any promoted parent terminals — use these, not the original `X`/`feature_names`, for any downstream re-evaluation
- n_raw_features: how many leading columns of `X_used` are original raw features (the rest are promoted parents)
- parent_terminal_ids: tree_ids of elites that were promoted into the terminal pool

If your goal is to create more features for downstream usage, focus on:

- hall_of_fame (best discovered formulas)
- trees_by_id (full feature objects)
- build_candidate_library(...) output (clean, reusable candidate features)

## 10) Compression Layer

Compression keeps only distinct feature survivors before Stage 2.

### Method

1. Evaluate selected Hall-of-Fame trees on X.
2. Compute correlation matrix among candidate feature vectors.
3. Convert to distance:

$$
\text{distance}(f_i, f_j) = 1 - |corr(f_i, f_j)|
$$

4. Perform hierarchical clustering.
5. Keep one representative survivor per cluster (highest fitness).

### Protecting Raw Input Features From Elimination

By default, nothing guarantees a raw input feature survives all the way through: the IV pre-filter can drop it before Stage 1 even runs, and Stage 1's Hall of Fame practically never contains a raw feature on its own (every tree wraps at least one operator around its terminals), so compression/Stage 2 never see it as a candidate at all. Two settings close that gap end to end:

- `Stage1Config.protect_raw_features=True` (**default**): the IV pre-filter still computes and reports each raw feature's IV, but never actually drops a raw column from `X` — set `False` to restore the old drop-below-`iv_threshold` behavior.
- `build_candidate_library(..., n_protected_raw=result["n_raw_features"])`: adds the raw input features to the candidate library as their own identity candidates (formula = the feature's own name), unconditionally, bypassing correlation-clustering. They're prepended, so their indices are always `range(n_protected_raw)`.
- `Stage2Config(protected_candidate_indices=list(range(n_protected_raw)))`: forces those candidate indices to stay selected (`mask=True`) through every generation's crossover, union-merge, and mutation, so they can never be bred out of the final subset.

```python
n_raw = stage1_result["n_raw_features"]
candidates = build_candidate_library(
    stage1_result["hall_of_fame"], stage1_result["trees_by_id"],
    stage1_result["X_used"], stage1_result["feature_names_used"],
    tau=0.9, top_n=30, n_protected_raw=n_raw,
)
stage2_result = run_stage2(
    candidates, X_candidates, y,
    Stage2Config(task="classification", min_features=n_raw, max_features=10,
                 protected_candidate_indices=list(range(n_raw))),
)
```

See `examples/demo_raw_feature_protection.py` for a full run confirming every raw feature survives the IV pre-filter, compression, and all 8 Stage 2 generations into the final subset.

Each compressed candidate stores:

- tree_id
- formula
- fitness
- values
- complexity (tree node count)

## 11) Stage 2: Feature Subset Selection

Stage 2 chromosome = a subset choice over compressed feature survivors.

### Stage 2 fitness

Current Stage 2 fitness combines:

$$
F = w_P P + w_{St} St + w_{Sh} Sh + w_{Si} Si - w_C C
$$

Where:

- $P$: cross-validated model performance (AUC for classification, $R^2$ for regression)
- $St$: fold stability term
- $Sh$: SHAP efficiency score
- $Si$: simplicity term derived from candidate complexity
- $C$: feature count penalty

Default Stage 2 weights:

- performance: 0.50
- stability: 0.15
- shap: 0.15
- simplicity: 0.10
- count_penalty: 0.10

### Why this matters

- Performance ensures predictive power.
- Stability avoids fragile subsets.
- SHAP efficiency prefers non-redundant explanatory features.
- Simplicity favors less complex formulas.
- Count penalty discourages oversized subsets.

### Stage 2 output keys

run_stage2 returns:

- selection_history: subset lineage records
- best_subset_id
- best_feature_indices
- best_formulas
- final_model (trained XGBoost model)
- final_metrics

## 12) Lineage and Interpretability

UEFDS tracks ancestry in both stages.

- Stage 1: trace feature formulas back to random-init ancestors.
- Stage 2: trace winning subset ancestry by parent subset IDs.

Examples:

```python
stage1_result["evolution_history"].print_lineage(stage1_result["best_tree_id"])
stage2_result["selection_history"].print_lineage(stage2_result["best_subset_id"])
```

## 13) Visualization

Run the visualization demo:

```bash
python examples/demo_visualization.py
```

It generates figures in examples/viz_out for:

- best tree
- generation gallery
- fitness evolution
- feature presence curves
- lineage graph

## 14) Example Scripts

- examples/demo_stage1.py
  - Stage 1 only
  - prints Hall of Fame and feature presence summary

- examples/demo_full_pipeline.py
  - Stage 1 + Compression + Stage 2
  - prints final subset and final metrics

- examples/demo_visualization.py
  - Stage 1 with plotting pipeline

## 15) Running Tests

```bash
pytest -q
```

See `TEST_REPORT.md` and `TEST_REPORT_BUREAU.md` for full end-to-end runs (synthetic balance/payment data and synthetic credit-bureau data respectively) exercising the entire pipeline, including the IV gate, temporal aggregation, and parent-terminal promotion together, with real captured output.

## 16) Repository Layout

- src/uefds/operators.py: operator library and operator learner
- src/uefds/tree.py: expression-tree chromosome and genetic ops
- src/uefds/fitness.py: Stage 1 scoring
- src/uefds/hall_of_fame.py: top-discovery archive
- src/uefds/evolution_history.py: lineage and generation logs
- src/uefds/stage1_discovery.py: Stage 1 loop (IV gate, parent-terminal promotion)
- src/uefds/iv_gate.py: Information Value / WOE scoring, raw-feature pre-filter, cumulative IVFeatureStore
- src/uefds/temporal_features.py: monthly time-series column detection and windowed aggregation
- src/uefds/reporting.py: column/formula printing and materialize_dataset
- src/uefds/compression.py: correlation clustering compression
- src/uefds/model_engine.py: XGBoost training and CV scoring
- src/uefds/shap_layer.py: SHAP importance and redundancy logic
- src/uefds/stage2_selection.py: Stage 2 loop
- src/uefds/visualization.py: plotting utilities
- src/uefds/__init__.py: package API exports

## 17) Practical Notes

- Seed all runs for reproducibility using Stage1Config.seed and Stage2Config.seed.
- Candidate count and Stage 2 population size strongly affect runtime.
- Start with small generation counts while iterating.
- Increase top_n and Stage 2 generations for stronger final search when ready.
- IV gate and parent-terminal `parent_iv_threshold` both require a binary target — they raise if `task != "classification"` or `y` isn't binary.
- Whenever `include_parent_terminals=True` (the default), downstream code that re-evaluates trees must use `result["X_used"]`/`result["feature_names_used"]`, not the original `X`/`feature_names` — see section 7.

## 18) Minimal Troubleshooting

- Import errors for xgboost/shap: install with pip install -e ".[dev,viz]".
- Empty candidate library: increase top_n, reduce compression strictness (lower tau), or increase Stage 1 generations.
- Very slow Stage 2: reduce population_size, n_generations, or cv_folds.
- IndexError referencing a feature index during compression/visualization/materialization: you're passing the original `X`/`feature_names` instead of `result["X_used"]`/`result["feature_names_used"]` from a Stage 1 run that promoted parent terminals.
- IV gate raises on a non-binary target: IV/WOE is only defined for binary classification; leave `enable_iv_gate=False` and `parent_iv_threshold=None` for regression or multiclass tasks.

## 19) License

MIT
