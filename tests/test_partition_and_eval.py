"""Unit tests for MaxCut partitioning, frozen annotation probes, unseen swaps, and Han GRN QK."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy import sparse
import torch

from scconcord.data.partition import (
    audit_heldout_cut_preservation,
    build_balanced_random_partition,
    build_coexpression_graph,
    build_maxcut_partition,
)
from scconcord.eval.annotation import (
    _aggregate_macro_within_seed,
    evaluate_one,
    evaluate_pca_baseline,
    load_benchmark_payload,
    paired_wilcoxon_10ds,
)
from scconcord.eval.grn_han import (
    compute_coexpression_baselines,
    compute_head_features,
    extract_shared_qk,
    score_han_features,
)
from scconcord.eval.perturb import evaluate_perturbation_pairs
from scconcord.model.backbone import FrozenEncoder


def test_maxcut_beats_random_on_synthetic_coexpression_modules() -> None:
    rng = np.random.default_rng(42)
    vocab_size = 160
    # Sparse hub-and-spoke regulatory programs: 8 hubs each strongly co-expressed with 19 targets
    # (avoids dense complete cliques whose algebraic MaxCut ceiling is ~0.51)
    cells = []
    for i in range(400):
        hub = (i % 8) * 20
        targets = hub + 1 + rng.choice(19, size=6, replace=False)
        bg = rng.choice(vocab_size, size=24, replace=False)
        genes = np.unique(np.concatenate([[hub], targets, bg]))
        in_prog = (genes == hub) | np.isin(genes, targets)
        exprs = np.where(in_prog, rng.uniform(6.0, 10.0, size=len(genes)), rng.uniform(0.5, 2.0, size=len(genes)))
        cells.append({"genes": genes, "exprs": exprs.astype(np.float32), "valid": 1})

    src, dst, weight, degree = build_coexpression_graph(
        cells[:300], vocab_size=vocab_size, top_genes_per_cell=10, topk_neighbors=8, min_cell_size=20
    )
    maxcut = build_maxcut_partition(vocab_size, src, dst, weight, degree=degree, seed=42)
    rand = build_balanced_random_partition(
        vocab_size, reference_panel=maxcut.panel, src=src, dst=dst, weight=weight, degree=degree, seed=42
    )
    assert maxcut.cut_fraction > rand.cut_fraction + 0.05
    assert maxcut.cut_fraction_unweighted > rand.cut_fraction_unweighted + 0.05

    audit = audit_heldout_cut_preservation(
        cells[300:],
        maxcut_panel=maxcut.panel,
        src_build=src,
        dst_build=dst,
        weight_build=weight,
        degree_build=degree,
        random_panels={"rand42": rand.panel},
        top_genes_per_cell=10,
        topk_neighbors=8,
        min_cell_size=20,
        exclude_top_hubs=4,
    )
    assert audit["metrics"]["heldout_build_edges_top100"]["maxcut"] > audit["metrics"]["heldout_build_edges_top100"]["rand42"] + 0.03

    # Verify isolated zero-degree tokens follow independent seeded Bernoulli draws (exact CNIC behavior)
    iso = build_maxcut_partition(2000, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), seed=42)
    c0, c1 = int((iso.panel == 0).sum()), int((iso.panel == 1).sum())
    assert c0 + c1 == 2000 and c0 != c1 and abs(c0 - c1) < 150


def test_annotation_probe_rare_recall_and_pca_baseline() -> None:
    rng = np.random.default_rng(0)
    # 120 cells, 3 classes (class 2 has 4 cells -> <5% prevalence; plus test truncation stratification)
    y = np.array([0] * 60 + [1] * 56 + [2] * 4, dtype=np.int64)
    centers = np.eye(3, 16, dtype=np.float32) * 3.0
    feats = centers[y] + 0.2 * rng.normal(size=(len(y), 16)).astype(np.float32)
    raw_len = np.where(np.arange(len(y)) % 2 == 0, 600, 300).astype(np.int32)

    tr = np.concatenate([np.arange(0, 42), np.arange(60, 100), np.arange(116, 118)])
    te = np.setdiff1d(np.arange(len(y)), tr)
    res = evaluate_one(
        feats, y, train_indices=tr, eval_indices=te, seed=42,
        knn_k=5, linear_epochs=10, linear_batch_size=16, linear_lr=0.05,
        num_classes=3, raw_gene_counts=raw_len,
    )
    assert res["knn_accuracy"] > 90.0
    assert res["linear_accuracy_epoch_final"] > 90.0
    assert res["linear_rare_recall_5pct"] is not None
    assert res["linear_rare_recall_5pct_train"] is not None
    assert not np.isnan(res["knn_acc_trunc"]) and not np.isnan(res["knn_acc_untrunc"])
    assert torch.are_deterministic_algorithms_enabled() is False

    vocab = {f"G{i}": i for i in range(64)}
    vocab["<pad>"] = 64
    vocab["<cls>"] = 65
    payload = {
        "cls_name": [f"C{c}" for c in y],
        "genes": [np.arange(20, dtype=np.int64) for _ in y],
        "expressions": [rng.uniform(0.1, 5.0, size=20).astype(np.float32) + float(c) for c in y],
    }
    pca_res = evaluate_pca_baseline(payload, vocab, weighted=False, n_components=8, budget=16, seeds=(42, 43))
    assert "linear_accuracy_epoch_final" in pca_res

    # Verify per-seed macro aggregation + paired Wilcoxon
    by_seed_a = {f"D{i}": {42: {"m": 80.0 + i}, 43: {"m": 81.0 + i}} for i in range(4)}
    by_seed_b = {f"D{i}": {42: {"m": 78.0 + i}, 43: {"m": 79.0 + i}} for i in range(4)}
    mac_a = _aggregate_macro_within_seed(by_seed_a, list(by_seed_a), seeds=(42, 43))
    assert np.isclose(mac_a["m"]["mean"], 82.0) and mac_a["m"]["std"] > 0.0
    w = paired_wilcoxon_10ds(
        {k: {"m": {"mean": 80.0 + i}} for i, k in enumerate(by_seed_a)},
        {k: {"m": {"mean": 78.0 + i}} for i, k in enumerate(by_seed_b)},
        metric="m",
        datasets=list(by_seed_a),
    )
    assert w["wins"] == 4 and w["losses"] == 0 and np.isclose(w["mean_diff"], 2.0)

    # Verify benchmark .pt loader requires explicit allow_unsafe_pickle=True
    import pytest
    with pytest.raises(ValueError, match="allow_unsafe_pickle=True"):
        load_benchmark_payload(Path("nonexistent.pt"))


def test_unseen_perturbation_order_only_exact_invariance() -> None:
    torch.manual_seed(0)
    pad_id, cls_id = 60, 61
    model = FrozenEncoder(vocab_size=64, pad_id=pad_id, d_model=32, nheads=4, nlayers=2, dropout=0.0).eval()
    rng = np.random.default_rng(1)
    n_cells, seq_len = 16, 12
    g1 = np.array([rng.choice(30, size=seq_len, replace=False) for _ in range(n_cells)], dtype=np.int64)
    g2 = np.array([30 + rng.choice(30, size=seq_len, replace=False) for _ in range(n_cells)], dtype=np.int64)
    e1 = rng.uniform(0.5, 5.0, size=(n_cells, seq_len)).astype(np.float32)
    e2 = rng.uniform(0.5, 5.0, size=(n_cells, seq_len)).astype(np.float32)

    res = evaluate_perturbation_pairs(
        model, gene_1=g1, expr_1=e1, gene_2=g2, expr_2=e2,
        pad_id=pad_id, cls_id=cls_id, device=torch.device("cpu"), k_pool=4,
    )
    # Without positional embeddings, permuting intact (gene, value) token order must give self-cosine == 1.0000
    assert np.isclose(res["perturbations"]["neg_ctrl_order_only"]["self_cos_z2_to_pert"], 1.0, atol=1e-5)
    assert set(res["perturbations"].keys()) == {
        "full_derangement", "partial_swap_50", "partial_swap_25",
        "partial_swap_10", "expr_matched_swap", "neg_ctrl_order_only",
    }


def test_grn_han_qk_batch_parity_and_scoring() -> None:
    torch.manual_seed(0)
    vocab = {f"G{i}": i for i in range(40)}
    vocab["<pad>"] = 40
    vocab["<cls>"] = 41
    model = FrozenEncoder(vocab_size=42, pad_id=40, d_model=32, nheads=4, nlayers=2, dropout=0.0).eval()

    rng = np.random.default_rng(3)
    X = sparse.csr_matrix(np.maximum(0.0, rng.normal(0.5, 1.0, size=(12, 20))).astype(np.float32))
    gene_ids = np.arange(20, dtype=np.int64)
    source_rows = np.array([0, 1, 2, 3], dtype=np.int64)
    truth = rng.random((4, 20)) < 0.25
    truth[0, 1] = True

    m1, c1, cls1, _ = extract_shared_qk(model, vocab, X[:4], gene_ids, batch_size=1)
    m4, c4, cls4, _ = extract_shared_qk(model, vocab, X[:4], gene_ids, batch_size=4)
    np.testing.assert_array_equal(c1, c4)
    assert float(np.abs(m1 - m4).max()) < 1e-4
    assert float(np.abs(cls1 - cls4).max()) < 1e-4

    means, counts, _, _ = extract_shared_qk(model, vocab, X, gene_ids, batch_size=4)
    features = compute_head_features(means, counts, source_rows)
    assert features.shape == (4, 20, 8)
    scores = score_han_features(features, truth)
    assert scores["head_selection"]["positive_class_weight_source"] == "train_split_only"
    assert 0.0 <= scores["heldout"]["all_heads_mean"]["auprc"] <= 1.0
    assert len(scores["heldout"]["per_head_distribution"]["values"]) == 8

    # Verify coexpression baselines zero self-edges (TF == target gene)
    X_diag = sparse.csr_matrix(np.eye(20, dtype=np.float32) + 0.1 * rng.uniform(size=(20, 20)).astype(np.float32))
    truth_self = np.zeros((4, 20), dtype=bool)
    truth_self[np.arange(4), source_rows] = True
    truth_self[0, 10] = True
    coexpr_self = compute_coexpression_baselines(X_diag, source_rows, truth_self)
    assert coexpr_self["pearson_abs"]["full"]["sklearn_auprc"] < 0.5

    coexpr = compute_coexpression_baselines(X, source_rows, truth)
    assert "pearson_abs" in coexpr and "spearman_abs" in coexpr
