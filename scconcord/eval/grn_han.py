"""Zero-leakage Han hESC QK-attention GRN evaluation (Table 4 & Supp. Table S5).

Protocol:
  1. Strict backbone loading via FrozenEncoder (all decoder/projector keys discarded).
  2. All-expressed mapped candidate gene encoding per cell (no 512 subsampling, zero GT access).
  3. FP32 Q/K pre-hook capture across all 6 layers x 8 heads (48 heads) with MHA fastpath disabled.
  4. Gene-space softmax over [CLS] + covered genes -> features [N_TF, N_gene, 48].
  5. Zero-shot all48_mean scored via upstream BenGRN 1.2.4 (`pip install bengrn==1.2.4`) when
     available, plus exact scikit-learn held-out AUPRC/AP.
  6. 50/50 random-edge holdout non-negative RidgeClassifier head selection (random_state=0,
     alpha=0.5, positive=True, class_weight={1: w_train, 0: 1} with w_train computed strictly
     on training-half edges only -> w=18 on Han hESC).
  7. Expression-only Pearson |r| and Spearman |rho| co-expression reference baselines.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import auc, average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
import torch
import torch.nn.functional as F

from scconcord.vocab import file_sha256

PROTOCOL_ID = "scconcord_grn_han_qk48_all_expressed_zero_leakage_v2"


def load_han_prepared(prepare_dir: Path) -> dict[str, Any]:
    """Load prepared Han hESC expression matrix, gene IDs, source TF indices, and truth."""
    meta = json.loads((prepare_dir / "metadata.json").read_text(encoding="utf-8"))
    uni = np.load(prepare_dir / "universe.npz", allow_pickle=True)
    X = sparse.load_npz(prepare_dir / "input_lognorm1e4.npz").tocsr()

    genes = list(meta["genes"])
    gene_ids = np.asarray(uni["gene_ids"], dtype=np.int64)
    row_ids = np.asarray(uni["row_ids"], dtype=np.int64)
    source_rows = np.asarray(uni["source_rows"], dtype=np.int64)
    truth = np.asarray(uni["truth"], dtype=bool)

    if X.shape != (len(row_ids), len(gene_ids)):
        raise ValueError(f"Han expression shape {X.shape} != ({len(row_ids)}, {len(gene_ids)})")
    if len(genes) != len(gene_ids) or truth.shape != (len(source_rows), len(gene_ids)):
        raise ValueError("Han universe/truth shape mismatch")

    mapped_mask = (gene_ids >= 0) & (gene_ids < 60694)
    return {
        "genes": genes,
        "gene_ids": gene_ids,
        "row_ids": row_ids,
        "source_rows": source_rows,
        "truth": truth,
        "expression": X,
        "mapped_count": int(mapped_mask.sum()),
        "mapped_tf_count": int(mapped_mask[source_rows].sum()),
        "positive_edges": int(truth.sum()),
        "stamps": {
            "metadata_sha256": file_sha256(prepare_dir / "metadata.json"),
            "universe_sha256": file_sha256(prepare_dir / "universe.npz"),
            "input_sha256": file_sha256(prepare_dir / "input_lognorm1e4.npz"),
        },
    }


def build_all_expressed_batch(
    x_csr: sparse.csr_matrix,
    gene_ids: np.ndarray,
    vocab: Mapping[str, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Build padded [B, 1+L_max] tensors containing all expressed mapped candidate genes per cell."""
    pad_id = int(vocab["<pad>"])
    cls_id = int(vocab["<cls>"])
    mapped = (gene_ids >= 0) & (gene_ids < pad_id)

    rows_cand: list[np.ndarray] = []
    rows_tok: list[np.ndarray] = []
    rows_val: list[np.ndarray] = []
    max_len = 0

    for i in range(x_csr.shape[0]):
        start, stop = x_csr.indptr[i], x_csr.indptr[i + 1]
        cols = x_csr.indices[start:stop]
        vals = x_csr.data[start:stop]
        keep = (vals > 0.0) & mapped[cols]
        c_keep = cols[keep].astype(np.int64, copy=False)
        v_keep = vals[keep].astype(np.float32, copy=False)
        t_keep = gene_ids[c_keep].astype(np.int64, copy=False)
        rows_cand.append(c_keep)
        rows_tok.append(t_keep)
        rows_val.append(v_keep)
        if len(c_keep) > max_len:
            max_len = len(c_keep)

    if max_len == 0:
        raise ValueError("Batch has zero expressed mapped candidate genes")

    bs = x_csr.shape[0]
    tokens = np.full((bs, max_len + 1), pad_id, dtype=np.int64)
    values = np.zeros((bs, max_len + 1), dtype=np.float32)
    cand_map = np.full((bs, max_len), -1, dtype=np.int64)
    tokens[:, 0] = cls_id

    for i in range(bs):
        n = len(rows_cand[i])
        if n > 0:
            tokens[i, 1 : n + 1] = rows_tok[i]
            values[i, 1 : n + 1] = rows_val[i]
            cand_map[i, :n] = rows_cand[i]

    t_tok = torch.from_numpy(tokens)
    t_val = torch.from_numpy(values)
    return t_tok, t_val, t_tok.eq(pad_id), cand_map


class GeneTokenQKCapture:
    """Capture exact FP32 per-layer Q/K projections from Transformer self_attn pre-hooks."""

    def __init__(self, model: torch.nn.Module, num_candidates: int) -> None:
        self.model = model
        self.num_layers = len(model.encoder.layers)
        first_attn = model.encoder.layers[0].self_attn
        self.num_heads = int(first_attn.num_heads)
        self.head_dim = int(first_attn.embed_dim // self.num_heads)
        self.num_candidates = int(num_candidates)
        self.sums = np.zeros(
            (self.num_layers, 2, self.num_candidates + 1, self.num_heads, self.head_dim),
            dtype=np.float64,
        )
        self.calls = [0] * self.num_layers
        self._handles: list[Any] = []
        self._cand_flat: torch.Tensor | None = None
        self._pos_mask: torch.Tensor | None = None
        self._prev_fastpath = True

    def set_batch(self, cand_map: np.ndarray, device: torch.device) -> None:
        self.calls = [0] * self.num_layers
        cmap = torch.as_tensor(cand_map, dtype=torch.long, device=device)
        self._pos_mask = cmap >= 0
        self._cand_flat = cmap[self._pos_mask]

    def _make_hook(self, layer_idx: int):
        def _pre_hook(mod: torch.nn.MultiheadAttention, inputs: tuple[Any, ...]) -> None:
            x = inputs[0].detach().float()
            w = mod.in_proj_weight.detach().float()
            b = mod.in_proj_bias.detach().float() if mod.in_proj_bias is not None else None
            q, k, _ = F.linear(x, w, b).chunk(3, dim=-1)
            bs, seq_len, _ = q.shape
            q = q.view(bs, seq_len, self.num_heads, self.head_dim)
            k = k.view(bs, seq_len, self.num_heads, self.head_dim)
            assert self._pos_mask is not None and self._cand_flat is not None
            mask = self._pos_mask
            cand_idx = self._cand_flat
            for kind, tensor in ((0, q), (1, k)):
                self.sums[layer_idx, kind, 0] += tensor[:, 0].double().sum(dim=0).cpu().numpy()
                gene_vecs = tensor[:, 1:][mask].double()
                gene_acc = torch.zeros(
                    (self.num_candidates, self.num_heads, self.head_dim),
                    dtype=torch.float64,
                    device=tensor.device,
                )
                gene_acc.index_add_(0, cand_idx, gene_vecs)
                self.sums[layer_idx, kind, 1:] += gene_acc.cpu().numpy()
            self.calls[layer_idx] += 1

        return _pre_hook

    def __enter__(self) -> "GeneTokenQKCapture":
        self._prev_fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        for idx, layer in enumerate(self.model.encoder.layers):
            self._handles.append(layer.self_attn.register_forward_pre_hook(self._make_hook(idx)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        torch.backends.mha.set_fastpath_enabled(self._prev_fastpath)


def extract_shared_qk(
    model: torch.nn.Module,
    vocab: Mapping[str, int],
    x_csr: sparse.csr_matrix,
    gene_ids: np.ndarray,
    *,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract cell-averaged FP32 Q/K vectors across all layers and heads without GT access."""
    n_cells, n_genes = x_csr.shape
    counts = np.zeros(n_genes, dtype=np.int64)
    cls_rows: list[np.ndarray] = []
    seq_lens: list[int] = []

    with GeneTokenQKCapture(model, n_genes) as cap, torch.inference_mode():
        for start in range(0, n_cells, batch_size):
            stop = min(start + batch_size, n_cells)
            tok, val, mask, cand_map = build_all_expressed_batch(x_csr[start:stop], gene_ids, vocab)
            valid_cands = cand_map[cand_map >= 0]
            counts += np.bincount(valid_cands, minlength=n_genes)
            seq_lens.extend((cand_map >= 0).sum(axis=1).tolist())

            cap.set_batch(cand_map, device)
            cls = model(tok.to(device), val.to(device), mask.to(device))
            if cap.calls != [1] * cap.num_layers or not torch.isfinite(cls).all():
                raise RuntimeError(f"QK capture integrity failure: calls={cap.calls}")
            cls_rows.append(cls.float().cpu().numpy())

    denom = np.r_[n_cells, np.maximum(counts, 1)].astype(np.float64)
    means = (cap.sums / denom[None, None, :, None, None]).astype(np.float32)
    diag = {
        "cells": int(n_cells),
        "genes": int(n_genes),
        "covered_genes": int((counts > 0).sum()),
        "uncovered_genes": int((counts == 0).sum()),
        "seq_len_min": int(min(seq_lens)),
        "seq_len_median": float(np.median(seq_lens)),
        "seq_len_max": int(max(seq_lens)),
    }
    return means, counts, np.concatenate(cls_rows, axis=0), diag


def compute_head_features(
    means: np.ndarray,
    counts: np.ndarray,
    source_rows: np.ndarray,
    *,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """Compute per-head gene-space softmax features [N_TF, N_gene, L*H] (source -> target)."""
    n_layers, _, _, n_heads, head_dim = means.shape
    n_genes = len(counts)
    n_sources = len(source_rows)
    covered = np.flatnonzero(counts > 0)
    if len(covered) == 0:
        raise ValueError("Zero covered candidate genes")

    cov_pos = np.full(n_genes, -1, dtype=np.int64)
    cov_pos[covered] = np.arange(len(covered), dtype=np.int64)
    active_sources = np.flatnonzero(cov_pos[source_rows] >= 0)
    source_positions = cov_pos[source_rows[active_sources]] + 1
    valid = np.r_[0, covered + 1]

    features = np.zeros((n_sources, n_genes, n_layers * n_heads), dtype=np.float32)
    scale = math.sqrt(float(head_dim))
    with torch.inference_mode():
        for layer in range(n_layers):
            for head in range(n_heads):
                q = torch.as_tensor(means[layer, 0, valid, head], device=device, dtype=torch.float32)
                k = torch.as_tensor(means[layer, 1, valid, head], device=device, dtype=torch.float32)
                weights = torch.softmax((q @ k.T) / scale, dim=1)
                raw = np.zeros((n_sources, n_genes), dtype=np.float32)
                raw[np.ix_(active_sources, covered)] = weights[1:, source_positions].T.cpu().numpy()
                features[:, :, layer * n_heads + head] = raw
    return features


def _score_full_universe(
    scores: np.ndarray,
    truth: np.ndarray,
    *,
    require_bengrn: bool = False,
) -> dict[str, Any]:
    """Score full TF x gene matrix; uses upstream BenGRN 1.2.4 if installed, else sklearn."""
    scores_f = np.asarray(scores, dtype=np.float64)
    truth_b = np.asarray(truth, dtype=bool)
    p, r, _ = precision_recall_curve(truth_b.ravel(), scores_f.ravel())
    prev = float(truth_b.mean())
    sk_auprc = float(auc(r, p))
    sk_ap = float(average_precision_score(truth_b.ravel(), scores_f.ravel()))

    out: dict[str, Any] = {
        "sklearn_auprc": sk_auprc,
        "sklearn_auprc_above_random": sk_auprc - prev,
        "sklearn_ap": sk_ap,
        "random_prevalence": prev,
        "positive_edges": int(truth_b.sum()),
    }
    try:
        from bengrn.base import compute_pr  # type: ignore[import-not-found]

        ben = compute_pr(scores_f, truth_b, do_auc=True, doplot=False)
        auprc_raw = float(ben["auprc"])
        rand_p = float(ben["rand_precision"])
        epr = float(ben["epr"]) if np.isfinite(ben["epr"]) else None
        out.update(
            {
                "scorer": "bengrn_1_2_4",
                "auprc_raw": auprc_raw,
                "auprc_above_random": auprc_raw - rand_p,
                "ap": float(ben["ap"]),
                "epr": epr,
                "rand_precision": rand_p,
            }
        )
    except (ImportError, AttributeError) as err:
        if require_bengrn:
            raise RuntimeError(
                "Authoritative Table 4 ZS-Full/EPR scoring requires upstream bengrn==1.2.4 "
                "with NumPy <2.4 (install via `pip install -e \".[grn]\"`)."
            ) from err
        out.update(
            {
                "scorer": "sklearn_fallback_install_bengrn_1_2_4_numpy_lt_2_4_for_legacy_epr",
                "auprc_raw": sk_auprc,
                "auprc_above_random": sk_auprc - prev,
                "ap": sk_ap,
                "epr": None,
            }
        )
    return out


def score_han_features(
    features: np.ndarray,
    truth: np.ndarray,
    *,
    require_bengrn: bool = False,
) -> dict[str, Any]:
    """Score zero-shot mean attention, 48-head held-out distribution, and 50/50 Ridge selection."""
    n_heads_total = features.shape[-1]
    observed_mean = features.mean(axis=-1)
    x = features.reshape(-1, n_heads_total)
    y = np.asarray(truth, dtype=bool).ravel()

    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        random_state=0,
        train_size=0.5,
        shuffle=True,
    )
    train_truth_flat = np.zeros_like(y)
    train_truth_flat[train_idx] = y[train_idx]
    train_truth_mat = train_truth_flat.reshape(truth.shape)
    train_pos = int(train_truth_mat.sum())
    if train_pos <= 0:
        raise ValueError("Zero positive training edges in Han GRN split")

    train_support_sources = int(np.count_nonzero(train_truth_mat.sum(1)))
    train_support_targets = int(np.count_nonzero(train_truth_mat.sum(0)))
    weight = int(train_support_sources * train_support_targets / train_pos)

    clf = RidgeClassifier(
        alpha=0.5,
        fit_intercept=False,
        class_weight={1: weight, 0: 1},
        max_iter=200,
        positive=True,
    )
    clf.fit(x[train_idx], y[train_idx])
    coefs = np.asarray(clf.coef_, dtype=np.float64).ravel()
    selected = [int(i) for i, c in enumerate(coefs.tolist()) if c > 0.0]
    chosen = features[:, :, selected].mean(axis=-1) if selected else None

    def _heldout_metrics(vals: np.ndarray) -> dict[str, Any]:
        p, r, _ = precision_recall_curve(y[test_idx], vals)
        prev = float(y[test_idx].mean())
        auprc_val = float(auc(r, p))
        return {
            "auprc": auprc_val,
            "auprc_above_random": auprc_val - prev,
            "average_precision": float(average_precision_score(y[test_idx], vals)),
            "random_prevalence": prev,
            "positive_edges": int(y[test_idx].sum()),
            "entries": int(len(test_idx)),
        }

    # Per-head held-out AUPRC distribution (Supplementary Table S5)
    per_head_auprc: list[float] = []
    for h_idx in range(n_heads_total):
        p_h, r_h, _ = precision_recall_curve(y[test_idx], x[test_idx, h_idx])
        per_head_auprc.append(float(auc(r_h, p_h)))
    ph_arr = np.asarray(per_head_auprc, dtype=np.float64)

    return {
        "zero_shot_full": _score_full_universe(observed_mean, truth, require_bengrn=require_bengrn),
        "heldout": {
            "all_heads_mean": _heldout_metrics(observed_mean.ravel()[test_idx]),
            "selected_mean": _heldout_metrics(chosen.ravel()[test_idx]) if chosen is not None else None,
            "ridge_decision_diagnostic": _heldout_metrics(clf.decision_function(x[test_idx])),
            "per_head_distribution": {
                "values": per_head_auprc,
                "min": float(ph_arr.min()),
                "q25": float(np.quantile(ph_arr, 0.25)),
                "median": float(np.median(ph_arr)),
                "q75": float(np.quantile(ph_arr, 0.75)),
                "max": float(ph_arr.max()),
                "mean": float(ph_arr.mean()),
            },
        },
        "head_selection": {
            "split": {
                "kind": "random_edge_50_50",
                "random_state": 0,
                "train_count": int(len(train_idx)),
                "test_count": int(len(test_idx)),
                "train_positives": int(y[train_idx].sum()),
                "test_positives": int(y[test_idx].sum()),
            },
            "positive_class_weight": int(weight),
            "positive_class_weight_source": "train_split_only",
            "selected_heads": selected,
            "selected_count": len(selected),
            "coefficients": [float(c) for c in coefs.tolist()],
        },
    }


def compute_coexpression_baselines(
    x_csr: sparse.csr_matrix,
    source_rows: np.ndarray,
    truth: np.ndarray,
    *,
    require_bengrn: bool = False,
) -> dict[str, Any]:
    """Compute expression-only Pearson |r| and Spearman |rho| baselines with self-edges zeroed (Table 4)."""
    X_dense = x_csr.toarray().astype(np.float64)
    y = np.asarray(truth, dtype=bool).ravel()
    _, test_idx = train_test_split(np.arange(len(y)), random_state=0, train_size=0.5, shuffle=True)

    def _corr_matrix(mat: np.ndarray) -> np.ndarray:
        centered = mat - mat.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(centered, axis=0, keepdims=True)
        safe = np.where(norms > 1e-12, centered / np.maximum(norms, 1e-12), 0.0)
        corr = np.abs(safe[:, source_rows].T @ safe)
        corr[np.arange(len(source_rows)), source_rows] = 0.0
        return corr

    pearson_scores = _corr_matrix(X_dense)
    ranks = np.apply_along_axis(rankdata, 0, X_dense)
    spearman_scores = _corr_matrix(ranks)

    out: dict[str, Any] = {}
    for name, mat in (("pearson_abs", pearson_scores), ("spearman_abs", spearman_scores)):
        p, r, _ = precision_recall_curve(y[test_idx], mat.ravel()[test_idx])
        prev = float(y[test_idx].mean())
        ho_auprc = float(auc(r, p))
        out[name] = {
            "full": _score_full_universe(mat, truth, require_bengrn=require_bengrn),
            "heldout": {
                "auprc": ho_auprc,
                "auprc_above_random": ho_auprc - prev,
                "average_precision": float(average_precision_score(y[test_idx], mat.ravel()[test_idx])),
            },
        }
    return out
