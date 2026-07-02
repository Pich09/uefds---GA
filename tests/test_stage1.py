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
    assert len(result["presence_history"]) > 0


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
    for presence in result["presence_history"]:
        assert presence[0] > 0  # never fully vanished


def test_all_operators_produce_finite_output():
    rng = np.random.default_rng(0)
    a = rng.normal(size=50)
    b = rng.normal(size=50)
    for name, (func, arity) in OPERATORS.items():
        out = func(a, b) if arity == 2 else func(a)
        assert np.all(np.isfinite(out)), f"{name} produced non-finite output"
