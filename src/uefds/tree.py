"""
UEFDS Expression Tree (spec §5.1, §5.3)

A chromosome is one expression tree. Internal nodes are operators,
leaf nodes are input features (terminals). Implements generation,
evaluation, two-child crossover, combination-merge, and mutation
per spec §5.3.
"""

from __future__ import annotations
import copy
import numpy as np
from .operators import OPERATORS, OPERATOR_NAMES

MAX_DEPTH = 8
MAX_NODES = 100
MIN_NODES = 3


class Node:
    """A single node in an expression tree. Either a terminal (feature index)
    or an operator with 1-2 children."""

    __slots__ = ("op", "feature_idx", "children")

    def __init__(self, op: str | None = None, feature_idx: int | None = None,
                 children: list["Node"] | None = None):
        self.op = op                      # None if terminal
        self.feature_idx = feature_idx    # set if terminal
        self.children = children or []

    def is_terminal(self) -> bool:
        return self.op is None

    def clone(self) -> "Node":
        return copy.deepcopy(self)

    def node_count(self) -> int:
        return 1 + sum(c.node_count() for c in self.children)

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)

    def all_nodes(self) -> list["Node"]:
        nodes = [self]
        for c in self.children:
            nodes.extend(c.all_nodes())
        return nodes

    def operators_used(self) -> list[str]:
        ops = [] if self.is_terminal() else [self.op]
        for c in self.children:
            ops.extend(c.operators_used())
        return ops

    def features_used(self) -> set[int]:
        if self.is_terminal():
            return {self.feature_idx}
        s = set()
        for c in self.children:
            s |= c.features_used()
        return s

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """X: (n_samples, n_features) array. Returns (n_samples,) array."""
        if self.is_terminal():
            return X[:, self.feature_idx].astype(float)
        func, arity = OPERATORS[self.op]
        args = [c.evaluate(X) for c in self.children]
        return func(*args)

    def to_string(self, feature_names: list[str] | None = None) -> str:
        if self.is_terminal():
            if feature_names:
                return feature_names[self.feature_idx]
            return f"X{self.feature_idx}"
        args = ", ".join(c.to_string(feature_names) for c in self.children)
        return f"{self.op}({args})"

    def __repr__(self):
        return self.to_string()


class ExpressionTree:
    """Wraps a root Node; this is the 'chromosome' referenced throughout the spec."""

    def __init__(self, root: Node):
        self.root = root

    def node_count(self) -> int:
        return self.root.node_count()

    def depth(self) -> int:
        return self.root.depth()

    def operators_used(self) -> list[str]:
        return self.root.operators_used()

    def features_used(self) -> set[int]:
        return self.root.features_used()

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        return self.root.evaluate(X)

    def to_string(self, feature_names=None) -> str:
        return self.root.to_string(feature_names)

    def clone(self) -> "ExpressionTree":
        return ExpressionTree(self.root.clone())

    def is_valid(self) -> bool:
        n = self.node_count()
        return MIN_NODES <= n <= MAX_NODES and self.depth() <= MAX_DEPTH

    def __repr__(self):
        return self.to_string()


# ---------------------------------------------------------------------
# Random generation (spec §5.1: population of random expression trees)
# ---------------------------------------------------------------------

def random_terminal(n_features: int, rng: np.random.Generator) -> Node:
    return Node(feature_idx=int(rng.integers(0, n_features)))


def random_tree(n_features: int, rng: np.random.Generator, max_depth: int = MAX_DEPTH,
                 op_learner=None, terminal_prob: float = 0.3) -> Node:
    """Grow method: at each step, either stop at a terminal or expand an operator."""
    if max_depth <= 1 or rng.random() < terminal_prob:
        return random_terminal(n_features, rng)

    if op_learner is not None:
        op_name = op_learner.sample_operator(rng)
    else:
        op_name = rng.choice(OPERATOR_NAMES)
    _, arity = OPERATORS[op_name]

    children = [random_tree(n_features, rng, max_depth - 1, op_learner, terminal_prob)
                for _ in range(arity)]
    return Node(op=op_name, children=children)


def random_population(size: int, n_features: int, rng: np.random.Generator) -> list[ExpressionTree]:
    pop = []
    attempts = 0
    while len(pop) < size and attempts < size * 20:
        attempts += 1
        tree = ExpressionTree(random_tree(n_features, rng, max_depth=rng.integers(2, MAX_DEPTH)))
        if tree.is_valid():
            pop.append(tree)
    return pop


# ---------------------------------------------------------------------
# Breeding operators (spec §5.3): weighted choice of
#   subtree_swap_two_children (0.7) / combination_merge (0.2) / mutation_only (0.1)
# ---------------------------------------------------------------------

BREEDING_WEIGHTS = {
    "subtree_swap_two_children": 0.7,
    "combination_merge": 0.2,
    "mutation_only": 0.1,
}


def _pick_node(tree: ExpressionTree, rng: np.random.Generator,
                internal_bias: float = 0.9) -> Node:
    """Bias node selection toward internal nodes per spec §5.11 terminal-bias tuning."""
    nodes = tree.root.all_nodes()
    internals = [n for n in nodes if not n.is_terminal()]
    terminals = [n for n in nodes if n.is_terminal()]
    if internals and (not terminals or rng.random() < internal_bias):
        return rng.choice(internals)
    return rng.choice(terminals) if terminals else rng.choice(nodes)


def subtree_swap_two_children(parent_a: ExpressionTree, parent_b: ExpressionTree,
                               rng: np.random.Generator) -> tuple[ExpressionTree, ExpressionTree]:
    """Non-destructive two-child crossover (spec §5.3). Both children returned;
    nothing is silently dropped at the population level."""
    child_a = parent_a.clone()
    child_b = parent_b.clone()

    node_a = _pick_node(child_a, rng)
    node_b = _pick_node(child_b, rng)

    node_a.op, node_b.op = node_b.op, node_a.op
    node_a.feature_idx, node_b.feature_idx = node_b.feature_idx, node_a.feature_idx
    node_a.children, node_b.children = node_b.children, node_a.children

    return child_a, child_b


def combination_merge(parent_a: ExpressionTree, parent_b: ExpressionTree,
                       rng: np.random.Generator, op_learner=None) -> ExpressionTree:
    """Wrap both full parent trees under a new binary operator (spec §5.3)."""
    binary_ops = [n for n in OPERATOR_NAMES if OPERATORS[n][1] == 2]
    if op_learner is not None:
        op_name = op_learner.sample_operator(rng, arity=2)
    else:
        op_name = rng.choice(binary_ops)
    root = Node(op=op_name, children=[parent_a.root.clone(), parent_b.root.clone()])
    return ExpressionTree(root)


def mutate(tree: ExpressionTree, rng: np.random.Generator, n_features: int,
           op_learner=None, mutation_rate: float = 0.15) -> ExpressionTree:
    """Applies one mutation type from spec §5.3 with probability mutation_rate."""
    if rng.random() > mutation_rate:
        return tree

    child = tree.clone()
    target = _pick_node(child, rng, internal_bias=0.6)
    kind = rng.choice(["replace_operator", "replace_variable", "add_branch",
                        "remove_branch", "replace_subtree"])

    if kind == "replace_operator" and not target.is_terminal():
        _, arity = OPERATORS[target.op]
        target.op = (op_learner.sample_operator(rng, arity=arity) if op_learner
                     else rng.choice([n for n in OPERATOR_NAMES if OPERATORS[n][1] == arity]))

    elif kind == "replace_variable" and target.is_terminal():
        target.feature_idx = int(rng.integers(0, n_features))

    elif kind == "add_branch" and target.is_terminal():
        new_op = op_learner.sample_operator(rng, arity=2) if op_learner else rng.choice(
            [n for n in OPERATOR_NAMES if OPERATORS[n][1] == 2])
        target.op = new_op
        target.children = [Node(feature_idx=target.feature_idx),
                            random_terminal(n_features, rng)]
        target.feature_idx = None

    elif kind == "remove_branch" and not target.is_terminal():
        target.op, target.feature_idx, target.children = None, target.children[0].feature_idx if target.children[0].is_terminal() else None, []
        if target.feature_idx is None:
            target.feature_idx = int(rng.integers(0, n_features))

    elif kind == "replace_subtree":
        new_subtree = random_tree(n_features, rng, max_depth=3, op_learner=op_learner)
        target.op, target.feature_idx, target.children = new_subtree.op, new_subtree.feature_idx, new_subtree.children

    return child if child.is_valid() else tree
