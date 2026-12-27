"""Unit tests for composite MLM+MVC metrics, ReadinessGate, and onset controllers."""

from __future__ import annotations

import numpy as np
import pytest

from scconcord.training.controller import (
    CompetenceGPCController,
    FixedOnsetController,
    NeverController,
    ProbeMetrics,
    ReadinessConfig,
    ReadinessGate,
    compute_embedding_metrics,
    gpc_threshold,
    make_controller,
    stratified_sentinel_split,
)
from scconcord.training.reconstruction import reconstruction_metrics


def test_reconstruction_metrics_sums_mlm_and_mvc_independently() -> None:
    mlm = dict(view1_sum=6.0, view1_count=2.0, view2_sum=12.0, view2_count=4.0,
               hub_sum=9.0, hub_count=3.0, peripheral_sum=9.0, peripheral_count=3.0)
    mvc = dict(view1_sum=10.0, view1_count=2.0, view2_sum=20.0, view2_count=4.0,
               hub_sum=12.0, hub_count=3.0, peripheral_sum=18.0, peripheral_count=3.0)
    result = reconstruction_metrics(mlm, mvc)
    assert result["mlm"] == 3.0
    assert result["mvc"] == 5.0
    assert result["reconstruction"] == 8.0
    assert result["reconstruction_hub"] == 7.0
    assert result["reconstruction_peripheral"] == 9.0


def test_reconstruction_metrics_rejects_mismatched_counts() -> None:
    base = dict(view1_sum=2.0, view1_count=1.0, view2_sum=2.0, view2_count=1.0,
                hub_sum=2.0, hub_count=1.0, peripheral_sum=2.0, peripheral_count=1.0)
    with pytest.raises(ValueError):
        reconstruction_metrics(base, {**base, "view1_count": 2.0})


def test_composite_gate_blocks_until_reconstruction_ratio_met_and_roundtrips() -> None:
    gate = ReadinessGate(
        ReadinessConfig(
            warmup_steps=0,
            calibration_probes=2,
            fast_decay=0.0,
            slow_decay=0.0,
            min_scale=0.0,
            plateau_window=2,
            patience=1,
            reconstruction_max_ratio=0.85,
            absolute_gpc_floor=1.0,
        )
    )

    def observe(step: int, mlm: float, mvc: float):
        return gate.observe(ProbeMetrics(step, 1.5, mlm + mvc, 1.0, 1.0, 4.0))

    observe(0, 5.0, 5.0)
    observe(1, 5.0, 5.0)
    assert gate.reconstruction_anchor == 10.0
    res = observe(2, 2.0, 7.0)  # sum=9.0 -> ratio=0.90 > 0.85
    assert res["reconstruction_ok"] is False
    assert gate.triggered is False
    res = observe(3, 2.0, 6.0)  # sum=8.0 -> ratio=0.80 <= 0.85
    assert res["reconstruction_ok"] is True
    assert gate.triggered is True
    assert gate.trigger_step == 3

    restored = ReadinessGate.from_state_dict(gate.state_dict())
    assert restored.reconstruction_anchor == 10.0
    assert restored.trigger_step == 3


def test_controllers_schedules_and_beta_ramps() -> None:
    cfg = ReadinessConfig(warmup_steps=0, calibration_probes=2, plateau_window=2, patience=1)
    c_never = make_controller("never", readiness_config=cfg, total_steps=100)
    assert isinstance(c_never, NeverController)
    assert c_never.beta_at(50) == 0.0

    c_0k = make_controller("fixed0k", readiness_config=cfg, total_steps=100, beta_max=1.0, ramp_fraction=0.3)
    assert isinstance(c_0k, FixedOnsetController)
    assert c_0k.beta_at(0) == 0.0
    assert 0.0 < c_0k.beta_at(15) < 1.0
    assert np.isclose(c_0k.beta_at(30), 1.0)

    c_gpc = make_controller("competence_gpc", readiness_config=cfg, total_steps=100)
    assert isinstance(c_gpc, CompetenceGPCController)
    assert c_gpc.beta_at(50) == 0.0
    assert gpc_threshold(0.5, 0.1, 3.0, 1.0) == 1.0
    assert np.isclose(gpc_threshold(0.5, 0.1, 3.0, None), 0.8)


def test_embedding_metrics_and_stratified_sentinel_split() -> None:
    rng = np.random.default_rng(0)
    z1 = rng.normal(size=(32, 16))
    z2 = z1 + 0.1 * rng.normal(size=(32, 16))
    m = compute_embedding_metrics(z1, z2)
    assert m["gpc"] > 2.0
    assert m["effective_rank"] > 1.0

    split = stratified_sentinel_split(
        row_indices=np.arange(200),
        nonzero_count=rng.integers(50, 1000, size=200),
        hub_fraction=rng.random(200),
        gate_size=32,
        audit_size=32,
        seed=42,
    )
    assert len(split["gate_indices"]) == 32
    assert len(split["audit_indices"]) == 32
    assert np.intersect1d(split["gate_indices"], split["audit_indices"]).size == 0
