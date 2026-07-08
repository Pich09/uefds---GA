"""
UEFDS Stage 1 Column Reporting + Dataset Materialization

Three checkpoints requested around Stage 1:
    - print_input_columns:   raw column names fed into the algorithm (before)
    - print_new_formulas:    formulas newly created in a given generation (during)
    - print_final_formulas:  the surviving Hall of Fame formulas (after)

materialize_dataset is a separate, explicit step: given a set of tree_ids
(e.g. from the Hall of Fame) it re-evaluates those expression trees on X and
returns the resulting feature matrix with formula strings as column names.
Nothing in Stage 1 calls this automatically — you run it when you actually
want the generated dataset.
"""

from __future__ import annotations
import numpy as np


def print_input_columns(feature_names: list[str]) -> None:
    print(f"\n=== Stage 1 input columns ({len(feature_names)}) ===")
    for i, name in enumerate(feature_names):
        print(f"  X{i}: {name}")


def print_new_formulas(history, generation: int, feature_names: list[str] | None = None) -> None:
    """Prints only the formulas whose tree.generation == this generation, i.e.
    individuals actually created this round (excludes elites carried over
    unchanged from a prior generation, which keep their original generation
    number and tree_id)."""
    ids = history.generation_population_ids.get(generation, [])
    new_ids = [tid for tid in ids if history.records[tid].generation == generation]
    print(f"\n--- Stage 1 gen {generation}: {len(new_ids)} new formula(s) ---")
    for tid in new_ids:
        rec = history.records[tid]
        fit_str = f"{rec.fitness:.4f}" if rec.fitness is not None else "n/a"
        print(f"  id={tid:>5}  fitness={fit_str}  origin={rec.origin_op}  {rec.formula}")


def print_final_formulas(hof, n: int | None = None) -> None:
    entries = hof.by_overall if n is None else hof.by_overall[:n]
    print(f"\n=== Stage 1 output columns ({len(entries)} Hall of Fame survivors) ===")
    for e in entries:
        print(f"  id={e.tree_id:>5}  fitness={e.fitness:.4f}  {e.formula}")


def materialize_dataset(trees_by_id: dict, tree_ids: list[int], X: np.ndarray,
                         feature_names: list[str] | None = None,
                         show_data: bool = False, n_preview: int = 5):
    """Executes the given trees' operations against X to produce a new dataset.

    Returns {"columns": [formula strings], "data": ndarray of shape
    (n_samples, len(tree_ids))}. Column order matches tree_ids order.

    show_data=True also prints the column names and the first n_preview rows.
    """
    columns = [trees_by_id[tid].to_string(feature_names) for tid in tree_ids]
    data = np.column_stack([trees_by_id[tid].evaluate(X) for tid in tree_ids])

    if show_data:
        print(f"\n=== Materialized dataset: {data.shape[0]} rows x {data.shape[1]} columns ===")
        print("  columns:", columns)
        header = "  " + "  ".join(f"{c[:12]:>12}" for c in columns)
        print(header)
        for row in data[:n_preview]:
            print("  " + "  ".join(f"{v:>12.4f}" for v in row))
        if data.shape[0] > n_preview:
            print(f"  ... ({data.shape[0] - n_preview} more rows)")

    return {"columns": columns, "data": data}
