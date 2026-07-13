"""
UEFDS Visualization (companion to spec §5.1, §5.9, §5.12)

Everything needed to *see* what Stage 1 discovered, generation by generation:

  - plot_tree(...)               render a single expression tree
  - plot_generation_gallery(...) grid of the best tree per generation
  - plot_fitness_evolution(...)  best/avg fitness curve across generations
  - plot_feature_presence(...)   spec §5.12 presence diagnostic, per raw feature
  - plot_lineage(...)            ancestry graph for one formula, using the
                                  same trace_lineage() data as
                                  EvolutionHistory.print_lineage()

Requires matplotlib (`pip install "uefds[viz]"` or `pip install matplotlib`).
Nothing in uefds's core (tree.py, stage1_discovery.py, evolution_history.py, ...)
depends on this module or needs to change for it — everything here is read
directly off the `run_stage1()` result dict (`evolution_history`, `trees_by_id`),
so it stays compatible with Stage 2 / compression without any risk of drift.
"""

from __future__ import annotations
import math

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "uefds.visualization requires matplotlib. Install with "
        "`pip install \"uefds[viz]\"` or `pip install matplotlib`."
    ) from e

from .tree import ExpressionTree, Node

_OPERATOR_COLOR = "#4C72B0"
_TERMINAL_COLOR = "#DD8452"
_EDGE_COLOR = "#888888"
_BEST_LINE_COLOR = "#2CA02C"
_AVG_LINE_COLOR = "#7F7F7F"
_PROTECTED_COLOR = "#C44E52"


# =======================================================================
# 1. Single tree rendering
# =======================================================================

def _tree_layout(node: Node, feature_names=None, depth: int = 0, x_counter=None):
    """Leaves get sequential x positions left-to-right; internal nodes are
    centered above their children. y = -depth."""
    if x_counter is None:
        x_counter = [0]

    positions, edges = [], []

    if node.is_terminal():
        x = x_counter[0]
        x_counter[0] += 1
        label = (feature_names[node.feature_idx]
                  if feature_names and node.feature_idx < len(feature_names)
                  else f"X{node.feature_idx}")
        positions.append((node, x, -depth, label, True))
        return positions, edges, x

    child_xs = []
    for child in node.children:
        c_positions, c_edges, c_x = _tree_layout(child, feature_names, depth + 1, x_counter)
        positions.extend(c_positions)
        edges.extend(c_edges)
        child_xs.append((child, c_x))

    x = sum(cx for _, cx in child_xs) / len(child_xs)
    positions.append((node, x, -depth, node.op, False))
    for child, c_x in child_xs:
        edges.append(((x, -depth), (c_x, -(depth + 1))))

    return positions, edges, x


def plot_tree(tree, feature_names=None, ax=None, title=None,
              highlight_features=None, figsize=(7, 5)):
    """Render one expression tree.

    ``tree`` may be an ExpressionTree or a bare Node — e.g. any value from
    ``result["trees_by_id"]``. ``highlight_features`` (optional set of
    feature indices) draws those terminal nodes in a distinct color —
    useful for spotlighting protected features (spec §5.11).
    """
    root = tree.root if isinstance(tree, ExpressionTree) else tree
    highlight_features = highlight_features or set()

    positions, edges, _ = _tree_layout(root, feature_names)

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)

    for (x0, y0), (x1, y1) in edges:
        ax.plot([x0, x1], [y0, y1], color=_EDGE_COLOR, linewidth=1.2, zorder=1)

    for node, x, y, label, is_terminal in positions:
        if is_terminal:
            color = _PROTECTED_COLOR if node.feature_idx in highlight_features else _TERMINAL_COLOR
            shape = mpatches.FancyBboxPatch(
                (x - 0.38, y - 0.18), 0.76, 0.36,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=color, edgecolor="white", linewidth=1.2, zorder=2,
            )
        else:
            shape = mpatches.Circle((x, y), 0.34, facecolor=_OPERATOR_COLOR,
                                     edgecolor="white", linewidth=1.2, zorder=2)
        ax.add_patch(shape)
        ax.text(x, y, str(label), ha="center", va="center", color="white",
                 fontsize=8, fontweight="bold", zorder=3)

    xs = [p[1] for p in positions]
    ys = [p[2] for p in positions]
    ax.set_xlim(min(xs) - 1, max(xs) + 1)
    ax.set_ylim(min(ys) - 1, max(ys) + 1)
    ax.axis("off")

    if title is None and isinstance(tree, ExpressionTree):
        formula = tree.to_string(feature_names)
        title = formula if len(formula) < 70 else formula[:67] + "..."
    if title:
        ax.set_title(title, fontsize=9)

    if own_fig:
        fig.tight_layout()
        return fig, ax
    return ax


# =======================================================================
# 2. Generation-by-generation gallery
# =======================================================================

def plot_generation_gallery(evolution_history, trees_by_id, feature_names=None,
                             generations=None, n_cols=4, figsize_per_cell=(3.2, 2.6),
                             mode="new"):
    """Grid of one tree per chosen generation, reading directly from
    ``evolution_history`` + ``trees_by_id`` (both returned by ``run_stage1``)
    — no separate snapshot storage needed.

    ``mode``:
      - "new" (default): the best individual actually *created* that
        generation (``record.generation == gen``), i.e. what elitism/breeding
        produced this round. Under elitism, the running champion is cloned
        forward with its original tree_id/generation unchanged once nothing
        beats it, so "overall" mode below tends to repeat the same tree in
        every later cell — "new" instead shows the generation-by-generation
        evolution actually happening, even while the champion holds.
      - "overall": the best-of-run-so-far in that generation
        (``evolution_history.generation_best_id``) — the prior behavior.

    ``generations`` optionally restricts which generation indices to show
    (default: all of them, evenly subsampled to at most 12).
    """
    all_gens = sorted(evolution_history.generation_best_id.keys())
    n_total = len(all_gens)
    if generations is None:
        if n_total <= 12:
            generations = all_gens
        else:
            step = math.ceil(n_total / 12)
            generations = all_gens[::step]
            if generations[-1] != all_gens[-1]:
                generations.append(all_gens[-1])

    n = len(generations)
    n_cols = min(n_cols, n)
    n_rows = math.ceil(n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(figsize_per_cell[0] * n_cols, figsize_per_cell[1] * n_rows))
    axes = axes.flatten() if n > 1 else [axes]

    for ax_idx, gen in enumerate(generations):
        display_id = _pick_generation_display_id(evolution_history, gen, mode)
        tree = trees_by_id[display_id]
        rec = evolution_history.records[display_id]
        tag = "" if rec.generation == gen else f", from gen {rec.generation}"
        title = f"Gen {gen} (fit={rec.fitness:.3f}{tag})"
        plot_tree(tree, feature_names=feature_names, ax=axes[ax_idx], title=title)

    for ax_idx in range(len(generations), len(axes)):
        axes[ax_idx].axis("off")

    suptitle = ("Best newly-created feature per generation" if mode == "new"
                else "Best discovered feature per generation")
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    return fig, axes


def _pick_generation_display_id(evolution_history, gen, mode):
    if mode == "overall":
        return evolution_history.generation_best_id[gen]
    if mode != "new":
        raise ValueError(f"mode must be 'new' or 'overall', got {mode!r}")

    ids = evolution_history.generation_population_ids[gen]
    new_ids = [tid for tid in ids if evolution_history.records[tid].generation == gen]
    if not new_ids:
        # Degenerate case (e.g. every bred child was invalid this round and
        # the population is entirely elite carryovers): fall back to the
        # overall best rather than crashing.
        return evolution_history.generation_best_id[gen]
    return max(new_ids, key=lambda tid: evolution_history.records[tid].fitness
               if evolution_history.records[tid].fitness is not None else float("-inf"))


# =======================================================================
# 3. Fitness evolution
# =======================================================================

def plot_fitness_evolution(evolution_history, ax=None, figsize=(8, 4.5)):
    """Best-fitness and average-fitness curve across generations, computed
    directly from ``evolution_history`` (generation_population_ids +
    per-individual records) — no separate storage required."""
    gens = sorted(evolution_history.generation_population_ids.keys())
    best, avg = [], []
    for gen in gens:
        ids = evolution_history.generation_population_ids[gen]
        fitnesses = [evolution_history.records[i].fitness for i in ids
                     if evolution_history.records[i].fitness is not None]
        best.append(evolution_history.records[evolution_history.generation_best_id[gen]].fitness)
        avg.append(sum(fitnesses) / len(fitnesses) if fitnesses else float("nan"))

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)

    ax.plot(gens, best, color=_BEST_LINE_COLOR, marker="o", markersize=3, label="Best fitness")
    ax.plot(gens, avg, color=_AVG_LINE_COLOR, marker="o", markersize=3,
             linestyle="--", label="Average fitness")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness")
    ax.set_title("Stage 1 fitness evolution")
    ax.legend()
    ax.grid(alpha=0.3)

    if own_fig:
        fig.tight_layout()
        return fig, ax
    return ax


# =======================================================================
# 4. Feature presence diagnostic (spec §5.12)
# =======================================================================

def compute_presence_history(evolution_history, trees_by_id, n_features):
    """Derives Presence(x, g) for every raw feature x and generation g,
    directly from generation_population_ids + trees_by_id — this is the
    same data the framework already tracks, just reshaped for plotting.

    Only tracks indices < n_features (the original raw features). If
    Stage1Config.include_parent_terminals promoted prior formulas into the
    terminal pool, trees may also reference indices >= n_features — those
    are intentionally not counted here, since they aren't raw features
    (a raw feature "hidden" inside a promoted parent won't show as directly
    present even though it's still an ancestor of what's being used)."""
    presence_history = []
    for gen in sorted(evolution_history.generation_population_ids.keys()):
        ids = evolution_history.generation_population_ids[gen]
        pop_size = len(ids)
        counts = {i: 0 for i in range(n_features)}
        for tid in ids:
            for feat_idx in trees_by_id[tid].features_used():
                if feat_idx < n_features:
                    counts[feat_idx] += 1
        presence_history.append({i: counts[i] / pop_size for i in range(n_features)})
    return presence_history


def plot_feature_presence(evolution_history, trees_by_id, feature_names,
                           highlight_features=None, top_n=None, ax=None, figsize=(9, 5)):
    """Line plot of Presence(x, g) across generations for each raw feature
    (spec §5.12). A feature whose line trends to zero and never recovers,
    despite a strong standalone quality score, signals a protection-mechanism
    problem — not that the feature is unimportant.

    ``highlight_features``: feature indices to draw bold/colored (e.g. those
    passed as ``protected_features`` to Stage1Config).
    ``top_n``: if set, only plot the top_n features by final-generation
    presence (plus any highlighted ones), to avoid an unreadable spaghetti
    plot on wide datasets.
    """
    highlight_features = set(highlight_features or [])
    n_features = len(feature_names)
    presence_history = compute_presence_history(evolution_history, trees_by_id, n_features)
    gens = list(range(len(presence_history)))

    if top_n is not None and n_features > top_n:
        final = presence_history[-1]
        ranked = sorted(range(n_features), key=lambda i: final.get(i, 0), reverse=True)
        keep = set(ranked[:top_n]) | highlight_features
    else:
        keep = set(range(n_features))

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)

    for i in range(n_features):
        if i not in keep:
            continue
        series = [presence_history[g].get(i, 0.0) for g in gens]
        if i in highlight_features:
            ax.plot(gens, series, linewidth=2.4, color=_PROTECTED_COLOR,
                     label=f"{feature_names[i]} (protected)", zorder=3)
        else:
            ax.plot(gens, series, linewidth=1.0, alpha=0.6, label=feature_names[i], zorder=2)

    ax.set_xlabel("Generation")
    ax.set_ylabel("Presence  (fraction of population containing feature)")
    ax.set_title("Feature presence diagnostic (spec §5.12)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1.0))

    if own_fig:
        fig.tight_layout()
        return fig, ax
    return ax


# =======================================================================
# 5. Lineage graph (spec §5.9)
# =======================================================================

def _flatten_lineage(lineage_node):
    """Flattens the nested dict from EvolutionHistory.trace_lineage() into
    (nodes, edges) for graph layout. nodes: list of (tree_id, label, generation)."""
    nodes, edges, seen = [], [], set()

    def visit(node):
        if node is None:
            return None
        rec = node["record"]
        if rec.tree_id in seen:
            return rec.tree_id
        seen.add(rec.tree_id)
        label = rec.formula if len(rec.formula) < 40 else rec.formula[:37] + "..."
        nodes.append((rec.tree_id, label, rec.generation))
        for parent in node["parents"]:
            parent_id = visit(parent)
            if parent_id is not None:
                edges.append((parent_id, rec.tree_id))
        return rec.tree_id

    visit(lineage_node)
    return nodes, edges


def plot_lineage(evolution_history, tree_id, ax=None, figsize=(9, 6)):
    """Ancestry graph for a single feature: raw inputs / earlier discoveries
    feeding forward, generation by generation, into the given tree_id
    (spec §5.9) — uses the exact same trace_lineage() data as
    ``evolution_history.print_lineage()``, just rendered as a graph.
    """
    lineage_node = evolution_history.trace_lineage(tree_id)
    if lineage_node is None:
        raise ValueError(f"tree_id {tree_id} not found in evolution_history.")

    nodes, edges = _flatten_lineage(lineage_node)
    if len(nodes) == 1:
        raise ValueError(
            f"No ancestry recorded for tree_id {tree_id} — this is expected for "
            "a generation-0 individual with origin_op='random_init'."
        )

    by_gen = {}
    for node_id, label, gen in nodes:
        by_gen.setdefault(gen, []).append((node_id, label))

    pos = {}
    for gen, members in by_gen.items():
        for i, (node_id, _) in enumerate(members):
            pos[node_id] = (i - (len(members) - 1) / 2, gen)

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)

    for parent_id, child_id in edges:
        x0, y0 = pos[parent_id]
        x1, y1 = pos[child_id]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="->", color=_EDGE_COLOR, lw=1.2))

    labels = {node_id: label for node_id, label, _ in nodes}
    for node_id, (x, y) in pos.items():
        is_target = node_id == tree_id
        color = _BEST_LINE_COLOR if is_target else _OPERATOR_COLOR
        ax.scatter([x], [y], s=900, color=color, edgecolors="white", linewidths=1.5, zorder=3)
        ax.text(x, y, labels[node_id], ha="center", va="center", color="white",
                 fontsize=7, fontweight="bold", zorder=4, wrap=True)

    ax.set_ylabel("Generation")
    ax.set_yticks(sorted(by_gen.keys()))
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.set_title("Feature lineage (spec §5.9)")
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)

    if own_fig:
        fig.tight_layout()
        return fig, ax
    return ax
