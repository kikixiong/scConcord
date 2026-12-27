"""Co-expression MaxCut gene partitioning, balanced random baseline, and held-out cut audit."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

import numpy as np
from scipy import sparse


@dataclass
class PartitionArtifact:
    """Serialized gene-panel bipartition and underlying sparse co-occurrence graph."""

    panel: np.ndarray  # int8 [vocab_size] in {0, 1}
    degree: np.ndarray  # float32 [vocab_size] incident edge weight sum
    src: np.ndarray  # int32 [E] undirected upper-triangular endpoints
    dst: np.ndarray  # int32 [E]
    weight: np.ndarray  # float32 [E]
    cut_fraction: float
    cut_fraction_unweighted: float
    panel_type: str = "maxcut"
    seed: int = 42
    panel_build_rows: Optional[np.ndarray] = None
    panel_build_rows_sha256: str = ""
    common_manifest_sha256: str = ""

    def save_npz(self, path: Union[str, Path]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "panel": self.panel.astype(np.int8),
            "degree": self.degree.astype(np.float32),
            "src": self.src.astype(np.int32),
            "dst": self.dst.astype(np.int32),
            "weight": self.weight.astype(np.float32),
            "cut_fraction": np.asarray(self.cut_fraction, dtype=np.float64),
            "cut_fraction_unweighted": np.asarray(self.cut_fraction_unweighted, dtype=np.float64),
            "panel_type": np.asarray(self.panel_type),
            "method": np.asarray(
                "raw_cooccurrence_greedy_maxcut" if self.panel_type == "maxcut" else "balanced_random"
            ),
            "seed": np.asarray(int(self.seed), dtype=np.int64),
        }
        if self.panel_build_rows is not None:
            rows = np.asarray(self.panel_build_rows, dtype=np.int64)
            payload["panel_build_rows"] = rows
            row_hash = self.panel_build_rows_sha256 or hashlib.sha256(rows.tobytes()).hexdigest()
            payload["panel_build_rows_sha256"] = np.asarray(row_hash)
        elif self.panel_build_rows_sha256:
            payload["panel_build_rows_sha256"] = np.asarray(self.panel_build_rows_sha256)
        if self.common_manifest_sha256:
            payload["common_manifest_sha256"] = np.asarray(self.common_manifest_sha256)
        np.savez_compressed(target, **payload)


def weighted_cut_fraction(
    src: np.ndarray,
    dst: np.ndarray,
    weight: np.ndarray,
    panel: np.ndarray,
) -> float:
    """Fraction of total edge weight crossing the bipartition panel[u] != panel[v]."""
    ps = panel[src]
    pd = panel[dst]
    valid = (ps >= 0) & (pd >= 0) & (weight > 0)
    total = float(weight[valid].sum())
    if total <= 0.0:
        return float("nan")
    cut = valid & (ps != pd)
    return float(weight[cut].sum() / total)


def extract_topk_undirected_edges(
    cooc: sparse.csr_matrix,
    *,
    topk: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retain each gene's top-k co-occurrence neighbors and symmetrize into undirected edges."""
    cooc = cooc.tocsr(copy=True)
    cooc.setdiag(0)
    cooc.eliminate_zeros()

    n = cooc.shape[0]
    indptr, indices, data = cooc.indptr, cooc.indices, cooc.data
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []

    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        if e <= s:
            continue
        ci = indices[s:e]
        vi = data[s:e]
        if len(vi) > topk:
            # Deterministic tie-breaking matching reference: descending weight, then ascending gene ID
            ord_idx = np.lexsort((ci, -vi))[:topk]
            ci, vi = ci[ord_idx], vi[ord_idx]
        rows_list.append(np.full(len(ci), i, dtype=np.int32))
        cols_list.append(ci.astype(np.int32))
        vals_list.append(vi.astype(np.float64))

    if not rows_list:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )

    r = np.concatenate(rows_list)
    c = np.concatenate(cols_list)
    v = np.concatenate(vals_list)
    u = np.minimum(r, c)
    w_dst = np.maximum(r, c)
    order = np.lexsort((w_dst, u))
    u, w_dst, v = u[order], w_dst[order], v[order]
    keys = u.astype(np.int64) * n + w_dst.astype(np.int64)
    _, first_idx = np.unique(keys, return_index=True)
    return u[first_idx], w_dst[first_idx], v[first_idx]


def build_coexpression_graph(
    cells: Iterable[Mapping[str, Any]],
    *,
    vocab_size: int,
    top_genes_per_cell: int = 100,
    topk_neighbors: int = 64,
    min_cell_size: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build sparse undirected top-k co-occurrence graph from cell top-expressed gene sets.

    Matches Section 2.2: counts how often genes co-occur among the top-100 expressed
    genes of each sampled cell, retaining each gene's top-64 co-occurrence neighbors.
    """
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    n_valid = 0

    for item in cells:
        if int(item.get("valid", 1)) == 0:
            continue
        genes = np.asarray(item["genes"], dtype=np.int64)
        exprs = np.asarray(item.get("exprs", item.get("expressions")), dtype=np.float64)
        keep = (genes >= 0) & (genes < vocab_size) & np.isfinite(exprs) & (exprs > 0.0)
        genes, exprs = genes[keep], exprs[keep]
        if len(genes) < min_cell_size:
            continue
        if len(genes) > top_genes_per_cell:
            top_idx = np.argpartition(exprs, -top_genes_per_cell)[-top_genes_per_cell:]
            genes = genes[top_idx]
        genes = np.unique(genes)
        rows.append(np.full(len(genes), n_valid, dtype=np.int32))
        cols.append(genes.astype(np.int32))
        n_valid += 1

    if n_valid == 0:
        raise ValueError("No valid cells provided to build co-expression graph")

    X = sparse.csr_matrix(
        (
            np.ones(sum(len(c) for c in cols), dtype=np.float32),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(n_valid, vocab_size),
    )
    cooc = (X.T @ X).tocsr()
    src, dst, weight = extract_topk_undirected_edges(cooc, topk=topk_neighbors)

    degree = np.zeros(vocab_size, dtype=np.float64)
    np.add.at(degree, src, weight)
    np.add.at(degree, dst, weight)
    return src, dst, weight.astype(np.float32), degree.astype(np.float32)


def build_maxcut_partition(
    vocab_size: int,
    src: np.ndarray,
    dst: np.ndarray,
    weight: np.ndarray,
    *,
    degree: np.ndarray | None = None,
    seed: int = 42,
    panel_build_rows: Optional[np.ndarray] = None,
    common_manifest_sha256: str = "",
) -> PartitionArtifact:
    """Weighted-degree greedy count-based MaxCut bipartition (Section 2.2 & Supp. S2.1).

    Matches the exact reference implementation: genes are ordered by decreasing incident
    co-occurrence weight via stable argsort and placed opposite the panel holding more
    already-assigned neighbors (counting each neighbor once regardless of weight). Exact
    ties (including isolated zero-degree vocabulary tokens) are broken by independent
    seeded Bernoulli draws ``rng.integers(0, 2)``, yielding a naturally near-balanced
    bipartition (30,436 vs. 30,261 on the 60,697-token vocabulary).
    """
    src = np.asarray(src, dtype=np.int32)
    dst = np.asarray(dst, dtype=np.int32)
    weight = np.asarray(weight, dtype=np.float32)
    if degree is None:
        deg = np.zeros(vocab_size, dtype=np.float64)
        if len(src):
            np.add.at(deg, src, weight)
            np.add.at(deg, dst, weight)
    else:
        deg = np.asarray(degree, dtype=np.float64)

    adj = sparse.csr_matrix(
        (
            np.ones(2 * len(src), dtype=np.int8),
            (np.concatenate([src, dst]), np.concatenate([dst, src])),
        ),
        shape=(vocab_size, vocab_size),
    )
    indptr, indices = adj.indptr, adj.indices

    order = np.argsort(-deg, kind="stable")
    panel = np.full(vocab_size, -1, dtype=np.int8)
    rng = np.random.default_rng(int(seed))

    for node in order.tolist():
        s, e = indptr[node], indptr[node + 1]
        c0 = 0
        c1 = 0
        for nb in indices[s:e]:
            side = panel[nb]
            if side == 0:
                c0 += 1
            elif side == 1:
                c1 += 1
        if c0 > c1:
            panel[node] = 1
        elif c1 > c0:
            panel[node] = 0
        else:
            panel[node] = int(rng.integers(0, 2))

    cut_w = weighted_cut_fraction(src, dst, weight.astype(np.float64), panel)
    cut_u = weighted_cut_fraction(src, dst, np.ones_like(weight, dtype=np.float64), panel)
    row_hash = (
        hashlib.sha256(np.asarray(panel_build_rows, dtype=np.int64).tobytes()).hexdigest()
        if panel_build_rows is not None
        else ""
    )
    return PartitionArtifact(
        panel=panel,
        degree=deg.astype(np.float32),
        src=src,
        dst=dst,
        weight=weight,
        cut_fraction=cut_w,
        cut_fraction_unweighted=cut_u,
        panel_type="maxcut",
        seed=int(seed),
        panel_build_rows=panel_build_rows,
        panel_build_rows_sha256=row_hash,
        common_manifest_sha256=common_manifest_sha256,
    )


def build_balanced_random_partition(
    vocab_size: int,
    *,
    reference_panel: np.ndarray | None = None,
    src: np.ndarray | None = None,
    dst: np.ndarray | None = None,
    weight: np.ndarray | None = None,
    degree: np.ndarray | None = None,
    seed: int = 42,
    panel_build_rows: Optional[np.ndarray] = None,
    common_manifest_sha256: str = "",
) -> PartitionArtifact:
    """Create a cardinality-matched balanced random bipartition (Table 2 Rows G & H)."""
    rng = np.random.default_rng(int(seed))
    if reference_panel is not None:
        ref = np.asarray(reference_panel, dtype=np.int8)
        n0 = int((ref == 0).sum())
    else:
        n0 = vocab_size // 2
    perm = rng.permutation(vocab_size)
    panel = np.ones(vocab_size, dtype=np.int8)
    panel[perm[:n0]] = 0

    src_arr = np.empty(0, dtype=np.int32) if src is None else np.asarray(src, dtype=np.int32)
    dst_arr = np.empty(0, dtype=np.int32) if dst is None else np.asarray(dst, dtype=np.int32)
    w_arr = np.empty(0, dtype=np.float32) if weight is None else np.asarray(weight, dtype=np.float32)
    deg_arr = np.zeros(vocab_size, dtype=np.float32) if degree is None else np.asarray(degree, dtype=np.float32)
    cut_w = weighted_cut_fraction(src_arr, dst_arr, w_arr.astype(np.float64), panel) if len(src_arr) else float("nan")
    cut_u = weighted_cut_fraction(src_arr, dst_arr, np.ones_like(w_arr, dtype=np.float64), panel) if len(src_arr) else float("nan")
    row_hash = (
        hashlib.sha256(np.asarray(panel_build_rows, dtype=np.int64).tobytes()).hexdigest()
        if panel_build_rows is not None
        else ""
    )
    return PartitionArtifact(
        panel=panel,
        degree=deg_arr,
        src=src_arr,
        dst=dst_arr,
        weight=w_arr,
        cut_fraction=cut_w,
        cut_fraction_unweighted=cut_u,
        panel_type="balanced_random",
        seed=int(seed),
        panel_build_rows=panel_build_rows,
        panel_build_rows_sha256=row_hash,
        common_manifest_sha256=common_manifest_sha256,
    )


def audit_heldout_cut_preservation(
    heldout_cells: Iterable[Mapping[str, Any]],
    *,
    maxcut_panel: np.ndarray,
    src_build: np.ndarray,
    dst_build: np.ndarray,
    weight_build: np.ndarray,
    degree_build: np.ndarray,
    random_panels: Mapping[str, np.ndarray],
    top_genes_per_cell: int = 100,
    topk_neighbors: int = 64,
    min_cell_size: int = 50,
    exclude_top_hubs: int = 100,
) -> dict[str, Any]:
    """Audit sparse co-expression cut preservation on strictly held-out cells (Supp. Section S4.5)."""
    n_genes = len(maxcut_panel)
    panels: dict[str, np.ndarray] = {"maxcut": np.asarray(maxcut_panel, dtype=np.int8)}
    for name, pan in random_panels.items():
        panels[name] = np.asarray(pan, dtype=np.int8)

    top_r: list[np.ndarray] = []
    top_c: list[np.ndarray] = []
    all_r: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    n_valid = 0

    for item in heldout_cells:
        if int(item.get("valid", 1)) == 0:
            continue
        genes = np.asarray(item["genes"], dtype=np.int64)
        exprs = np.asarray(item.get("exprs", item.get("expressions")), dtype=np.float64)
        keep = (genes >= 0) & (genes < n_genes) & np.isfinite(exprs) & (exprs > 0.0)
        genes, exprs = genes[keep], exprs[keep]
        if len(genes) < min_cell_size:
            continue
        if len(genes) > top_genes_per_cell:
            idx = np.argpartition(exprs, -top_genes_per_cell)[-top_genes_per_cell:]
            g_top = genes[idx]
        else:
            g_top = genes
        top_r.append(np.full(len(g_top), n_valid, dtype=np.int32))
        top_c.append(g_top.astype(np.int32))
        all_r.append(np.full(len(genes), n_valid, dtype=np.int32))
        all_c.append(genes.astype(np.int32))
        n_valid += 1

    if n_valid == 0:
        raise ValueError("No valid held-out cells available for cut-preservation audit")

    X_top = sparse.csr_matrix(
        (np.ones(sum(len(c) for c in top_c), dtype=np.float32), (np.concatenate(top_r), np.concatenate(top_c))),
        shape=(n_valid, n_genes),
    )
    X_all = sparse.csr_matrix(
        (np.ones(sum(len(c) for c in all_c), dtype=np.float32), (np.concatenate(all_r), np.concatenate(all_c))),
        shape=(n_valid, n_genes),
    )
    C_top = (X_top.T @ X_top).tocsr()
    C_all = (X_all.T @ X_all).tocsr()

    w_ho_top = np.asarray(C_top[src_build, dst_build]).ravel().astype(np.float64)
    w_ho_all = np.asarray(C_all[src_build, dst_build]).ravel().astype(np.float64)
    f_src, f_dst, f_w = extract_topk_undirected_edges(C_top, topk=topk_neighbors)

    hub_ids = set(np.argsort(-np.asarray(degree_build, dtype=np.float64))[:exclude_top_hubs].tolist())
    nonhub_mask = np.array(
        [(int(u) not in hub_ids) and (int(v) not in hub_ids) for u, v in zip(f_src, f_dst)],
        dtype=bool,
    )

    ones_b = np.ones_like(weight_build, dtype=np.float64)
    results: dict[str, dict[str, float]] = {
        "build_graph_weighted": {},
        "build_graph_unweighted": {},
        "heldout_build_edges_top100": {},
        "heldout_build_edges_all_expr": {},
        "fresh_heldout_topk64_top100_all": {},
        "fresh_heldout_topk64_top100_excl_top100_hubs": {},
    }
    for name, pan in panels.items():
        results["build_graph_weighted"][name] = weighted_cut_fraction(src_build, dst_build, np.asarray(weight_build, dtype=np.float64), pan)
        results["build_graph_unweighted"][name] = weighted_cut_fraction(src_build, dst_build, ones_b, pan)
        results["heldout_build_edges_top100"][name] = weighted_cut_fraction(src_build, dst_build, w_ho_top, pan)
        results["heldout_build_edges_all_expr"][name] = weighted_cut_fraction(src_build, dst_build, w_ho_all, pan)
        results["fresh_heldout_topk64_top100_all"][name] = weighted_cut_fraction(f_src, f_dst, f_w, pan)
        results["fresh_heldout_topk64_top100_excl_top100_hubs"][name] = weighted_cut_fraction(
            f_src[nonhub_mask], f_dst[nonhub_mask], f_w[nonhub_mask], pan
        )

    return {
        "n_valid_cells": int(n_valid),
        "fresh_heldout_edge_count": int(len(f_src)),
        "fresh_heldout_nonhub_edge_count": int(nonhub_mask.sum()),
        "metrics": results,
    }
