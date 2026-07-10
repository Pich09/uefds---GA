import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine

from uefds import Stage1Config, run_stage1
from uefds.tree import random_population, ExpressionTree
from uefds.operators import OPERATORS


def test_random_population_is_valid():
    rng = np.random.default_rng(0)
    pop = random_population(20, n_features=5, rng=rng)
    assert len(pop) > 0
    for tree in pop:
        assert tree.is_valid()


def test_tree_evaluate_shape():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 5))
    pop = random_population(5, n_features=5, rng=rng)
    for tree in pop:
        out = tree.evaluate(X)
        assert out.shape == (100,)
        assert np.all(np.isfinite(out))


def test_stage1_runs_binary_classification():
    data = load_breast_cancer()
    X, y = data.data, data.target
    config = Stage1Config(population_size=15, n_generations=3, task="classification", seed=0)
    result = run_stage1(X, y, list(data.feature_names), config)
    assert result["hall_of_fame"].by_overall  # non-empty
    assert len(result["evolution_history"].generation_population_ids) > 0


def test_stage1_runs_multiclass_classification():
    data = load_wine()
    X, y = data.data, data.target
    config = Stage1Config(population_size=15, n_generations=3, task="classification", seed=0)
    result = run_stage1(X, y, list(data.feature_names), config)
    assert result["hall_of_fame"].by_overall


def test_protected_feature_never_disappears():
    data = load_breast_cancer()
    X, y = data.data, data.target
    config = Stage1Config(
        population_size=20, n_generations=5, task="classification",
        protected_features=[0], presence_quota_k=3, seed=1,
    )
    result = run_stage1(X, y, list(data.feature_names), config)
    for gen, ids in result["evolution_history"].generation_population_ids.items():
        trees = [result["trees_by_id"][i] for i in ids]
        count = sum(1 for t in trees if 0 in t.features_used())
        assert count > 0  # never fully vanished from any logged generation


def test_all_operators_produce_finite_output():
    rng = np.random.default_rng(0)
    a = rng.normal(size=50)
    b = rng.normal(size=50)
    for name, (func, arity) in OPERATORS.items():
        out = func(a, b) if arity == 2 else func(a)
        assert np.all(np.isfinite(out)), f"{name} produced non-finite output"


def test_lineage_traces_back_to_random_init():
    data = load_breast_cancer()
    X, y = data.data, data.target
    config = Stage1Config(population_size=15, n_generations=4, task="classification", seed=3)
    result = run_stage1(X, y, list(data.feature_names), config)
    history = result["evolution_history"]
    lineage = history.trace_lineage(result["best_tree_id"])
    assert lineage is not None

    def walk(node):
        if not node["parents"]:
            assert node["record"].origin_op in ("random_init",) or node["record"].generation == 0
            return
        for p in node["parents"]:
            walk(p)

    walk(lineage)


def test_stage2_full_pipeline_runs():
    from uefds import build_candidate_library, Stage2Config, run_stage2

    data = load_breast_cancer()
    X, y, names = data.data, data.target, list(data.feature_names)

    r1 = run_stage1(X, y, names, Stage1Config(population_size=15, n_generations=3, seed=0))
    # Stage 1 may promote prior formulas into the terminal pool
    # (include_parent_terminals defaults on), so trees can reference more
    # columns than the original raw X — re-evaluate against X_used/
    # feature_names_used, not the original X, to stay correct regardless.
    candidates = build_candidate_library(
        r1["hall_of_fame"], r1["trees_by_id"], r1["X_used"], r1["feature_names_used"], top_n=10
    )
    assert len(candidates) > 0

    X_cand = np.column_stack([c.values for c in candidates])
    r2 = run_stage2(candidates, X_cand, y, Stage2Config(
        population_size=8, n_generations=2, min_features=2,
        max_features=min(6, len(candidates)), cv_folds=2, seed=0,
    ))
    assert 2 <= len(r2["best_feature_indices"]) <= 6
    assert r2["final_model"] is not None
    assert 0.0 <= r2["final_metrics"]["performance"] <= 1.0
