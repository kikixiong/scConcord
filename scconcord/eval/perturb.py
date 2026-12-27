"""Unseen expression-value perturbation diagnostics (Table 3).

Evaluates gene-value correspondence sensitivity on held-out cells using temperature-free
cosine similarity margin and 9-way R@1 (k_pool=8 negatives per anchor, chance=11.1%) across:
  - full_derangement:     100% visible value derangement (matches K=4 training corruption)
  - partial_swap_50/25/10: unseen partial visible value derangements
  - expr_matched_swap:    unseen within-cell 4-quartile expression swaps (Quartile-Swap)
  - neg_ctrl_order_only:  intact (gene, value) token-order permutation negative control
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from scconcord.data.views import (
    DeterministicPairCollator,
    IndexedRawDataset,
    ParquetBlockRawDataset,
    SparseParquetRawDataset,
)
from scconcord.model.backbone import FrozenEncoder
from scconcord.training.sentinel import python_indices
from scconcord.vocab import atomic_json_write

PERTURBATION_MODES: tuple[str, ...] = (
    "full_derangement",
    "partial_swap_50",
    "partial_swap_25",
    "partial_swap_10",
    "expr_matched_swap",
    "neg_ctrl_order_only",
)


def _derange_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    if n < 2:
        return np.arange(n)
    for _ in range(32):
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm
    return np.roll(np.arange(n), 1)


def perturb_view(
    genes_row: np.ndarray,
    vals_row: np.ndarray,
    pad_id: int,
    mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one unseen expression-value perturbation (or order-only negative control)."""
    g = np.asarray(genes_row, dtype=np.int64).copy()
    v = np.asarray(vals_row, dtype=np.float32).copy()
    vis = np.flatnonzero(g != int(pad_id))
    m = len(vis)
    if m < 4:
        return g, v
    if mode == "full_derangement":
        perm = _derange_indices(m, rng)
        v[vis] = v[vis[perm]]
    elif mode.startswith("partial_swap_"):
        frac = float(mode.split("_")[-1]) / 100.0
        k = min(max(2, int(round(m * frac))), m)
        sub = rng.choice(vis, size=k, replace=False)
        perm = _derange_indices(k, rng)
        v[sub] = v[sub[perm]]
    elif mode == "expr_matched_swap":
        # Swap values strictly within each of 4 within-cell expression quartiles
        order = vis[np.argsort(v[vis])]
        for chunk in np.array_split(order, 4):
            if len(chunk) >= 2:
                perm = _derange_indices(len(chunk), rng)
                v[chunk] = v[chunk[perm]]
    elif mode == "neg_ctrl_order_only":
        # Negative control: preserve every (gene, value) pair intact, permute token order only
        perm = rng.permutation(m)
        g[vis] = g[vis[perm]]
        v[vis] = v[vis[perm]]
    else:
        raise ValueError(f"Unknown perturbation mode: {mode!r}")
    return g, v


@torch.inference_mode()
def evaluate_perturbation_pairs(
    model: FrozenEncoder,
    *,
    gene_1: np.ndarray,
    expr_1: np.ndarray,
    gene_2: np.ndarray,
    expr_2: np.ndarray,
    pad_id: int,
    cls_id: int,
    device: torch.device,
    k_pool: int = 8,
    batch_size: int = 256,
    modes: Sequence[str] = PERTURBATION_MODES,
) -> dict[str, Any]:
    """Score temperature-free cosine margin and R@1 on paired complementary views."""
    model.eval()
    n = len(gene_1)
    if n < k_pool + 1:
        raise ValueError(f"Need at least k_pool+1={k_pool + 1} valid cells, got {n}")

    def _encode(gn: np.ndarray, ex: np.ndarray) -> np.ndarray:
        chunks = []
        for s in range(0, len(gn), batch_size):
            e = min(s + batch_size, len(gn))
            bs = e - s
            tok = torch.full((bs, gn.shape[1] + 1), pad_id, dtype=torch.long, device=device)
            val = torch.zeros((bs, gn.shape[1] + 1), dtype=torch.float32, device=device)
            tok[:, 0] = cls_id
            tok[:, 1:] = torch.from_numpy(gn[s:e]).to(device)
            val[:, 1:] = torch.from_numpy(ex[s:e]).to(device)
            z = F.normalize(model(tok, val, tok.eq(pad_id)).float(), dim=-1)
            chunks.append(z.cpu().numpy())
        return np.concatenate(chunks, axis=0)

    z1 = _encode(gene_1, expr_1)
    z2 = _encode(gene_2, expr_2)
    pos_cos = np.sum(z1 * z2, axis=1)

    rng_other = np.random.default_rng(777)
    sim_mat = z1 @ z2.T
    other_margins, other_r1 = [], []
    for i in range(n):
        cands = rng_other.choice(n - 1, size=k_pool, replace=False)
        cands = np.where(cands >= i, cands + 1, cands)
        mx = float(np.max(sim_mat[i, cands]))
        other_margins.append(float(pos_cos[i] - mx))
        other_r1.append(float(pos_cos[i] > mx))

    results: dict[str, Any] = {
        "n_valid_cells": int(n),
        "k_pool": int(k_pool),
        "pos_cos_mean": float(np.mean(pos_cos)),
        "other_cell_baseline": {
            "cosine_margin_mean": float(np.mean(other_margins)),
            "r_at_1": float(np.mean(other_r1) * 100.0),
        },
        "perturbations": {},
    }

    for mi, mode in enumerate(modes):
        rng = np.random.default_rng(20261220 + mi * 1000)
        pg = np.empty((n * k_pool, gene_2.shape[1]), dtype=gene_2.dtype)
        pe = np.empty((n * k_pool, expr_2.shape[1]), dtype=expr_2.dtype)
        for i in range(n):
            for k in range(k_pool):
                g_p, e_p = perturb_view(gene_2[i], expr_2[i], pad_id, mode, rng)
                pg[i * k_pool + k] = g_p
                pe[i * k_pool + k] = e_p
        zp = _encode(pg, pe).reshape(n, k_pool, -1)
        neg_sims = np.einsum("nd,nkd->nk", z1, zp)
        max_neg = np.max(neg_sims, axis=1)
        mean_neg = np.mean(neg_sims, axis=1)
        margin = pos_cos - max_neg
        r1 = float(np.mean(pos_cos > max_neg) * 100.0)
        self_sims = np.einsum("nd,nkd->nk", z2, zp)
        results["perturbations"][mode] = {
            "cosine_margin_mean": float(np.mean(margin)),
            "cosine_margin_std": float(np.std(margin)),
            "r_at_1": r1,
            "mean_neg_cos": float(np.mean(mean_neg)),
            "max_neg_cos": float(np.mean(max_neg)),
            "self_cos_z2_to_pert": float(np.mean(self_sims)),
            "r1_gap_vs_other_cell": float(results["other_cell_baseline"]["r_at_1"] - r1),
        }
    return results


def eval_unseen_perturbations(
    *,
    model: FrozenEncoder,
    vocab: dict[str, int],
    manifest_path: Path,
    panel_path: Path,
    out_path: Path,
    sentinel_cache_path: Path | None = None,
    train_path: Path | None = None,
    device: torch.device = torch.device("cpu"),
    n_cells: int = 1024,
    k_pool: int = 8,
    max_seq_len: int = 512,
) -> dict[str, Any]:
    """Run Table 3 unseen expression-value perturbation diagnostics from held-out gate cells.

    Accepts either a materialized ``sentinel_cache_path`` (written by
    ``scripts/build_sentinel_manifest.py --write-sentinel-cache``) OR ``train_path`` directly.
    Note: Table 3 uses rejection-sampled uniform fixed-point-free derangements for Full Derang
    (training K=4 uses single-cycle Sattolo derangements; both have zero fixed positions).
    """
    if sentinel_cache_path is None and train_path is None:
        raise ValueError("Provide either sentinel_cache_path or train_path")
    t0 = time.time()
    pad_id = int(vocab["<pad>"])
    cls_id = int(vocab["<cls>"])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    panel = np.load(panel_path, allow_pickle=False)["panel"].astype(np.int8)
    gate_idx = np.asarray([x["row_index"] for x in manifest["gate"][:n_cells]], dtype=np.int64)
    if sentinel_cache_path is not None and sentinel_cache_path.is_file():
        raw_source: Any = SparseParquetRawDataset(
            sentinel_cache_path, total_rows=int(manifest["dataset"]["rows"])
        )
    elif train_path is not None:
        raw_source = ParquetBlockRawDataset(train_path)
    else:
        raise FileNotFoundError(f"Sentinel cache {sentinel_cache_path} not found and --train-path not set")
    ds = Subset(IndexedRawDataset(raw_source, min_cell_size=50, dataset_maxseq=8192, seed=42), python_indices(gate_idx))
    collator = DeterministicPairCollator(
        vocab_size=len(vocab),
        max_seq_len=max_seq_len,
        mask_ratio=0.0,
        mask_value=-1.0,
        pad_token_id=pad_id,
        pad_value=0.0,
        panel=panel,
        perturb_rate=0.05,
        view_sampler="weighted50",
        seed=12345,
    )
    items = [ds[i] for i in range(len(ds))]
    batch = collator(items)
    valid = batch["valid"].bool().numpy()

    results = evaluate_perturbation_pairs(
        model,
        gene_1=batch["gene_1"].numpy()[valid],
        expr_1=batch["expr_1"].numpy()[valid],
        gene_2=batch["gene_2"].numpy()[valid],
        expr_2=batch["expr_2"].numpy()[valid],
        pad_id=pad_id,
        cls_id=cls_id,
        device=device,
        k_pool=k_pool,
    )
    results["elapsed_seconds"] = round(time.time() - t0, 2)
    atomic_json_write(out_path, results)
    return results
