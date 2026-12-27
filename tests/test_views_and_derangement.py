"""Unit tests for weighted50 view sampling, pair collation, Sattolo derangements, and InfoNCE."""

from __future__ import annotations

import numpy as np
import torch

from scconcord.data.views import (
    DeterministicPairCollator,
    build_value_derangements,
    infonce_with_hard_negatives,
    sample_view,
)


def test_sample_view_deterministic_and_weighted50_branches() -> None:
    genes = np.arange(200, dtype=np.int64)
    vals = np.linspace(0.1, 10.0, 200, dtype=np.float32)

    g1, v1, m1 = sample_view(genes, vals, 32, "weighted50", seed=123)
    g2, v2, m2 = sample_view(genes, vals, 32, "weighted50", seed=123)
    np.testing.assert_array_equal(g1, g2)
    np.testing.assert_array_equal(v1, v2)
    assert m1 == m2
    assert len(np.unique(g1)) == 32

    branches = {sample_view(genes, vals, 32, "weighted50", seed=s)[2]["branch"] for s in range(50)}
    assert branches == {"uniform", "weighted"}


def test_pair_collator_disjoint_views_and_batch_shared_panel() -> None:
    vocab_size = 128
    pad_id = 125
    panel = np.array([i % 2 for i in range(vocab_size)], dtype=np.int8)
    collator = DeterministicPairCollator(
        vocab_size=vocab_size,
        max_seq_len=32,
        mask_ratio=0.4,
        mask_value=-1.0,
        pad_token_id=pad_id,
        pad_value=0.0,
        panel=panel,
        perturb_rate=0.05,
        view_sampler="weighted50",
        seed=42,
    )
    batch = [
        {"row_index": i, "genes": np.arange(100, dtype=np.int64), "exprs": np.linspace(1.0, 5.0, 100, dtype=np.float32), "valid": 1}
        for i in range(4)
    ]
    out = collator(batch)
    assert int(out["valid"].sum().item()) == 4
    # Within each cell, view 1 and view 2 gene sets are strictly disjoint
    for row in range(4):
        g1 = set(out["gene_1"][row].tolist()) - {pad_id}
        g2 = set(out["gene_2"][row].tolist()) - {pad_id}
        assert g1.isdisjoint(g2)
        assert len(g1) > 0 and len(g2) > 0


def test_value_derangements_fixed_point_free_and_preserves_masks_and_pads() -> None:
    pad_id = 99
    mask_val = -1.0
    genes = torch.tensor([[1, 2, 3, 4, 5, 6, pad_id, pad_id]], dtype=torch.long)
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0]], dtype=torch.float32)
    masked = torch.tensor([[1.0, mask_val, 3.0, 4.0, mask_val, 6.0, 0.0, 0.0]], dtype=torch.float32)

    hard = build_value_derangements(
        genes, values, masked, pad_token_id=pad_id, mask_value=mask_val, k=4, seed=7
    )
    assert bool(hard.valid_rows[0].item()) is True
    assert hard.diagnostics["position_fixed_fraction"] == 0.0
    assert hard.genes.shape == (1, 4, 8)
    for k in range(4):
        # Exact same gene IDs
        assert torch.equal(hard.genes[0, k], genes[0])
        # Masked and padded positions remain untouched
        assert hard.masked_values[0, k, 1].item() == mask_val
        assert hard.masked_values[0, k, 4].item() == mask_val
        assert hard.masked_values[0, k, 6].item() == 0.0
        # Visible positions strictly moved (no fixed points) while preserving value multiset
        vis = [0, 2, 3, 5]
        orig_vis = masked[0, vis]
        pert_vis = hard.masked_values[0, k, vis]
        assert bool(torch.all(pert_vis != orig_vis).item())
        assert torch.equal(torch.sort(orig_vis).values, torch.sort(pert_vis).values)


def test_infonce_with_and_without_hard_negatives_grad_flow() -> None:
    torch.manual_seed(0)
    z1 = torch.nn.functional.normalize(torch.randn(8, 32, requires_grad=True), dim=-1)
    z2 = torch.nn.functional.normalize(torch.randn(8, 32, requires_grad=True), dim=-1)
    hard_z1 = torch.nn.functional.normalize(torch.randn(8, 4, 32), dim=-1)
    hard_z2 = torch.nn.functional.normalize(torch.randn(8, 4, 32), dim=-1)
    logit_scale = torch.tensor(3.0, requires_grad=True)

    loss_k0, diag_k0 = infonce_with_hard_negatives(z1, z2, logit_scale, use_same_view_negatives=True)
    assert torch.isfinite(loss_k0) and diag_k0["hard_denominator_mass"] == 0.0

    loss_k4, diag_k4 = infonce_with_hard_negatives(
        z1, z2, logit_scale, hard_z1=hard_z1, hard_z2=hard_z2, use_same_view_negatives=True
    )
    assert torch.isfinite(loss_k4) and 0.0 < diag_k4["hard_denominator_mass"] < 1.0
    loss_k4.backward()
    assert logit_scale.grad is not None and torch.isfinite(logit_scale.grad)
