"""
UEFDS Expression Tree (spec §5.1, §5.3)

A chromosome is one expression tree. Internal nodes are operators,
leaf nodes are input features (terminals). Implements generation,
evaluation, two-child crossover, combination-merge, and mutation
per spec §5.3 — plus lineage metadata (tree_id, parent_ids, generation,
origin_op) so every individual's ancestry can be traced back to the
original raw features.
"""

from __future__ import annotations
import copy
import itertools
import numpy as np
from .operators import OPERATORS, OPERATOR_NAMES

MAX_DEPTH = 8
MAX_NODES = 100
MIN_NODES = 3

_id_counter = itertools.count(1)


def _next_id() -> int:
    return next(_id_counter)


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
            if self.feature_idx >= X.shape[1]:
                raise IndexError(
                    f"feature_idx {self.feature_idx} is out of range for X with "
                    f"{X.shape[1]} columns. If Stage1Config.include_parent_terminals "
                    f"was enabled, this tree may reference a promoted parent-feature "
                    f"column — evaluate it against run_stage1()'s returned 'X_used' "
                    f"matrix (and 'feature_names_used' for labels), not the original raw X."
                )
            return X[:, self.feature_idx].astype(float)
        func, arity = OPERATORS[self.op]
        args = [c.evaluate(X) for c in self.children]
        return func(*args)

    def to_string(self, feature_names: list[str] | None = None) -> str:
        if self.is_terminal():
            if feature_names and self.feature_idx < len(feature_names):
                return feature_names[self.feature_idx]
            return f"X{self.feature_idx}"
        args = ", ".join(c.to_string(feature_names) for c in self.children)
        return f"{self.op}({args})"

    def ascii_tree(self, feature_names: list[str] | None = None,
                   prefix: str = "", is_last: bool = True, is_root: bool = True) -> str:
        """Box-drawing tree visualization, e.g.:

            divide
            ├─ mul
            │  ├─ X5
            │  └─ X9
            └─ sqrt
               └─ X2
        """
        label = (feature_names[self.feature_idx]
                  if (self.is_terminal() and feature_names and self.feature_idx < len(feature_names))
                  else (f"X{self.feature_idx}" if self.is_terminal() else self.op))
        connector = "" if is_root else ("└─ " if is_last else "├─ ")
        line = f"{prefix}{connector}{label}\n"

        if not self.children:
            return line

        child_prefix = prefix if is_root else prefix + ("   " if is_last else "│  ")
        for i, child in enumerate(self.children):
            line += child.ascii_tree(feature_names, child_prefix, i == len(self.children) - 1, is_root=False)
        return line

    def __repr__(self):
        return self.to_string()


class ExpressionTree:
    """Wraps a root Node; this is the 'chromosome' referenced throughout the spec.

    Carries lineage metadata so the full ancestry of any feature can be
    traced back to the original raw input features (spec §5.9).
    """

    def __init__(self, root: Node, tree_id: int | None = None, generation: int = 0,
                 parent_ids: list[int] | None = None, origin_op: str = "random_init"):
        self.root = root
        self.tree_id = tree_id if tree_id is not None else _next_id()
        self.generation = generation
        self.parent_ids = parent_ids or []
        self.origin_op = origin_op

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

    def ascii_tree(self, feature_names=None) -> str:
        return self.root.ascii_tree(feature_names)

    def clone(self) -> "ExpressionTree":
        """True identity-preserving copy — same tree_id/lineage. Used for
        elitism carryover, where the same individual persists unchanged
        into the next generation."""
        return ExpressionTree(self.root.clone(), tree_id=self.tree_id,
                               generation=self.generation,
                               parent_ids=list(self.parent_ids),
                               origin_op=self.origin_op)

    def derive(self, new_root: Node, parent_ids: list[int], origin_op: str,
               generation: int) -> "ExpressionTree":
        """Creates a brand-new individual (new tree_id) descended from parent_ids."""
        return ExpressionTree(new_root, tree_id=None, generation=generation,
                               parent_ids=parent_ids, origin_op=origin_op)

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
        tree = ExpressionTree(
            random_tree(n_features, rng, max_depth=rng.integers(2, MAX_DEPTH)),
            generation=0, parent_ids=[], origin_op="random_init",
        )
        if tree.is_valid():
            pop.append(tree)
    return pop


# ---------------------------------------------------------------------
# "Generational" evolution mode (Stage1Config.evolution_mode="generational"):
# gen 0 is one random operation applied straight to raw terminals (no
# random depth/growth), and every later generation is built purely by
# combining 2-3 individuals sampled *only* from the immediately preceding
# generation — no elitism carryover, no cross-generation tournament
# selection, no subtree-level crossover. A literal, biology-flavored
# reading of "genetic algorithm": each generation's genes come from
# combining its direct parent generation, nothing older.
#
# Combination works on MATERIALIZED terminal columns, not embedded parent
# subtrees: each chosen previous-generation individual is evaluated once and
# appended to the working feature matrix as a new terminal column (the same
# trick Stage1Config.include_parent_terminals already uses), and the child
# tree just references those new terminal indices. That keeps every child's
# depth constant (~2-3) regardless of generation number — embedding whole
# parent subtrees instead would compound depth every round (+1 per parent
# folded in) and blow past MAX_DEPTH within a handful of generations, at
# which point every combination attempt fails is_valid() forever.
# ---------------------------------------------------------------------

def random_atomic_tree(n_features: int, rng: np.random.Generator, op_learner=None) -> Node:
    """One random operation applied directly to raw terminals -- e.g.
    ``log(age)`` or ``div(balance, age)`` -- not a randomly-grown deep tree."""
    op_name = op_learner.sample_operator(rng) if op_learner is not None else rng.choice(OPERATOR_NAMES)
    _, arity = OPERATORS[op_name]
    children = [random_terminal(n_features, rng) for _ in range(arity)]
    return Node(op=op_name, children=children)


def random_atomic_population(size: int, n_features: int, rng: np.random.Generator,
                              op_learner=None) -> list[ExpressionTree]:
    return [ExpressionTree(random_atomic_tree(n_features, rng, op_learner),
                            generation=0, parent_ids=[], origin_op="random_init")
            for _ in range(size)]


def combine_terminal_indices(indices: list[int], parent_ids: list[int],
                              rng: np.random.Generator, generation: int,
                              op_learner=None) -> ExpressionTree:
    """Builds one new individual referencing the given (already-materialized)
    terminal column indices, nesting binary operators to fold k indices into
    one tree -- e.g. for k=3: op2(op1(X[i0], X[i1]), X[i2]). ``parent_ids``
    carries the originating tree_ids through for lineage tracing even though
    their subtrees aren't literally embedded."""
    binary_ops = [n for n in OPERATOR_NAMES if OPERATORS[n][1] == 2]

    def pick_binary_op():
        return (op_learner.sample_operator(rng, arity=2) if op_learner is not None
                else rng.choice(binary_ops))

    acc = Node(feature_idx=indices[0])
    for idx in indices[1:]:
        acc = Node(op=pick_binary_op(), children=[acc, Node(feature_idx=idx)])

    return ExpressionTree(acc, generation=generation, parent_ids=parent_ids,
                           origin_op="generational_combine")


# ---------------------------------------------------------------------
# Breeding operators (spec §5.3): weighted choice of
#   subtree_swap_two_children (0.7) / combination_merge (0.2) / mutation_only (0.1)
#
# Each produces new ExpressionTree individuals via .derive(), which
# records the correct parent_ids/origin_op/generation for lineage tracing.
# ---------------------------------------------------------------------

BREEDING_WEIGHTS = {
    "subtree_swap_two_children": 0.7,
    "combination_merge": 0.2,
    "mutation_only": 0.1,
}


def _pick_node(root: Node, rng: np.random.Generator, internal_bias: float = 0.9) -> Node:
    """Bias node selection toward internal nodes per spec §5.11 terminal-bias tuning."""
    nodes = root.all_nodes()
    internals = [n for n in nodes if not n.is_terminal()]
    terminals = [n for n in nodes if n.is_terminal()]
    if internals and (not terminals or rng.random() < internal_bias):
        return rng.choice(internals)
    return rng.choice(terminals) if terminals else rng.choice(nodes)


def subtree_swap_two_children(parent_a: ExpressionTree, parent_b: ExpressionTree,
                               rng: np.random.Generator, generation: int = 0
                               ) -> tuple[ExpressionTree, ExpressionTree]:
    """Non-destructive two-child crossover (spec §5.3). Both children returned;
    nothing is silently dropped at the population level."""
    root_a = parent_a.root.clone()
    root_b = parent_b.root.clone()

    node_a = _pick_node(root_a, rng)
    node_b = _pick_node(root_b, rng)

    node_a.op, node_b.op = node_b.op, node_a.op
    node_a.feature_idx, node_b.feature_idx = node_b.feature_idx, node_a.feature_idx
    node_a.children, node_b.children = node_b.children, node_a.children

    parent_ids = [parent_a.tree_id, parent_b.tree_id]
    child_a = parent_a.derive(root_a, parent_ids, "subtree_swap_two_children", generation)
    child_b = parent_a.derive(root_b, parent_ids, "subtree_swap_two_children", generation)
    return child_a, child_b


def combination_merge(parent_a: ExpressionTree, parent_b: ExpressionTree,
                       rng: np.random.Generator, op_learner=None, generation: int = 0
                       ) -> ExpressionTree:
    """Wrap both full parent trees under a new binary operator (spec §5.3)."""
    binary_ops = [n for n in OPERATOR_NAMES if OPERATORS[n][1] == 2]
    if op_learner is not None:
        op_name = op_learner.sample_operator(rng, arity=2)
    else:
        op_name = rng.choice(binary_ops)
    root = Node(op=op_name, children=[parent_a.root.clone(), parent_b.root.clone()])
    return parent_a.derive(root, [parent_a.tree_id, parent_b.tree_id], "combination_merge", generation)


def mutate(tree: ExpressionTree, rng: np.random.Generator, n_features: int,
           op_learner=None, mutation_rate: float = 0.15, generation: int | None = None
           ) -> ExpressionTree:
    """Applies one mutation type from spec §5.3 with probability mutation_rate.
    Returns the original tree unchanged (same identity) if no mutation fires."""
    if rng.random() > mutation_rate:
        return tree

    new_root = tree.root.clone()
    target = _pick_node(new_root, rng, internal_bias=0.6)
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
        fallback_feat = (target.children[0].feature_idx if target.children[0].is_terminal()
                          else int(rng.integers(0, n_features)))
        target.op, target.feature_idx, target.children = None, fallback_feat, []

    elif kind == "replace_subtree":
        new_subtree = random_tree(n_features, rng, max_depth=3, op_learner=op_learner)
        target.op, target.feature_idx, target.children = new_subtree.op, new_subtree.feature_idx, new_subtree.children

    gen = generation if generation is not None else tree.generation
    child = tree.derive(new_root, [tree.tree_id], f"mutation:{kind}", gen)
    return child if child.is_valid() else tree
