"""
UEFDS — Universal Evolutionary Feature Discovery and Selection Framework

Stage 1 (feature discovery) and Stage 2 (feature selection) public API.

Quick start:

    import numpy as np
    from uefds import Stage1Config, run_stage1

    result = run_stage1(X, y, feature_names, Stage1Config(task="classification"))
    print(result["hall_of_fame"].summary())
"""

from .stage1_discovery import Stage1Config, run_stage1
from .tree import ExpressionTree, Node
from .operators import OPERATORS, OPERATOR_NAMES, OperatorLearner
from .fitness import (
    quality_score_classification,
    quality_score_regression,
    diversity_score,
    simplicity_score,
    combined_fitness,
)
from .hall_of_fame import HallOfFame, HallOfFameEntry
from .compression import CandidateFeature, compress_features, build_candidate_library
from .stage2_selection import Stage2Config, SubsetChromosome, run_stage2
from .reporting import (
    print_input_columns,
    print_new_formulas,
    print_final_formulas,
    print_baseline_performance,
    print_data_head,
    materialize_dataset,
)
from .iv_gate import (
    compute_iv,
    screen_raw_features,
    prepare_features_from_dataframe,
    IVFeatureStore,
)
from .temporal_features import (
    detect_time_series_groups,
    build_temporal_features,
    augment_with_temporal_features,
)
from .html_report import generate_run_report

__version__ = "0.1.0"

__all__ = [
    "Stage1Config",
    "run_stage1",
    "ExpressionTree",
    "Node",
    "OPERATORS",
    "OPERATOR_NAMES",
    "OperatorLearner",
    "quality_score_classification",
    "quality_score_regression",
    "diversity_score",
    "simplicity_score",
    "combined_fitness",
    "HallOfFame",
    "HallOfFameEntry",
    "CandidateFeature",
    "compress_features",
    "build_candidate_library",
    "Stage2Config",
    "SubsetChromosome",
    "run_stage2",
    "print_input_columns",
    "print_new_formulas",
    "print_final_formulas",
    "print_baseline_performance",
    "print_data_head",
    "materialize_dataset",
    "compute_iv",
    "screen_raw_features",
    "prepare_features_from_dataframe",
    "IVFeatureStore",
    "detect_time_series_groups",
    "build_temporal_features",
    "augment_with_temporal_features",
    "generate_run_report",
]
