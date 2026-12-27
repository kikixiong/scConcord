"""Reconstruction-gated delayed contrastive scheduling, sentinel probing, and training loop."""

from scconcord.training.controller import (
    CompetenceGPCController,
    FixedOnsetController,
    GPCTagController,
    HomeoGPCController,
    NeverController,
    ProbeMetrics,
    ReadinessConfig,
    ReadinessGate,
    compute_embedding_metrics,
    cosine_controller_class,
    gpc_threshold,
    make_controller,
    stratified_sentinel_split,
)
from scconcord.training.reconstruction import RECONSTRUCTION_PROTOCOL, reconstruction_metrics

__all__ = [
    "RECONSTRUCTION_PROTOCOL",
    "reconstruction_metrics",
    "gpc_threshold",
    "ProbeMetrics",
    "ReadinessConfig",
    "ReadinessGate",
    "compute_embedding_metrics",
    "stratified_sentinel_split",
    "GPCTagController",
    "CompetenceGPCController",
    "NeverController",
    "FixedOnsetController",
    "HomeoGPCController",
    "cosine_controller_class",
    "make_controller",
]
