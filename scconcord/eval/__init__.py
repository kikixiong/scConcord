"""Frozen annotation probes, unseen expression-swap diagnostics, and Han hESC GRN evaluation."""

from scconcord.eval.annotation import (
    DATASETS,
    SEEDS,
    build_splits,
    compute_classification_metrics,
    evaluate_annotation_suite,
    evaluate_one,
    evaluate_pca_baseline,
    evaluate_pca_suite,
    extract_features,
    extract_pooling_features,
    fixed_epoch_linear_probe,
    l2_normalize,
    paired_wilcoxon_10ds,
    prepare_batch,
)
from scconcord.eval.grn_han import (
    GeneTokenQKCapture,
    build_all_expressed_batch,
    compute_coexpression_baselines,
    compute_head_features,
    extract_shared_qk,
    load_han_prepared,
    score_han_features,
)
from scconcord.eval.perturb import (
    PERTURBATION_MODES,
    eval_unseen_perturbations,
    perturb_view,
)

__all__ = [
    "DATASETS",
    "SEEDS",
    "l2_normalize",
    "compute_classification_metrics",
    "fixed_epoch_linear_probe",
    "evaluate_one",
    "build_splits",
    "prepare_batch",
    "extract_features",
    "extract_pooling_features",
    "evaluate_pca_baseline",
    "evaluate_pca_suite",
    "paired_wilcoxon_10ds",
    "evaluate_annotation_suite",
    "PERTURBATION_MODES",
    "perturb_view",
    "eval_unseen_perturbations",
    "load_han_prepared",
    "build_all_expressed_batch",
    "GeneTokenQKCapture",
    "extract_shared_qk",
    "compute_head_features",
    "compute_coexpression_baselines",
    "score_han_features",
]
