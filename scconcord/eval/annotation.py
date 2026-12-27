"""Matched-protocol 5-seed frozen cell-type annotation evaluation (Tables 1 & 2, Supp. S6-S10).

Implements:
- Fixed-budget weighted512, uniform512, and weighted256 input sampling (seed=42)
- L2-normalized frozen CLS (and optional concat CLS+mean) feature extraction
- Shared 5-seed (42..46) 70/30 unstratified and stratified splits
- 10-NN cosine/Euclidean classifier & 50-epoch Adam linear probe (bs=64, lr=0.005)
- Accuracy, present/full Macro-F1, Balanced Accuracy, <1% & <5% Rare Recall
- Truncation-stratified accuracy (>512 vs <=512 raw expressed genes)
- Split-fitted PCA-256 non-foundation-model reference baseline
- Paired Wilcoxon signed-rank tests across the 10 benchmarks
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import statistics
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from scipy import sparse
from scipy.stats import wilcoxon
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scconcord.model.backbone import FrozenEncoder, load_encoder
from scconcord.vocab import atomic_json_write, file_sha256

DATASETS: tuple[str, ...] = (
    "Multiple_Sclerosis",
    "Myeloid",
    "pancread",
    "lupus",
    "dengue",
    "ircolitis",
    "leptomeningeal",
    "myasthenia",
    "scanorama",
    "scfoundation",
)
SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)


def l2_normalize(features: np.ndarray) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("Features must be a finite rank-2 array")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Features contain a zero-norm row")
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def _set_deterministic_seed(seed: int, device: torch.device) -> bool:
    prev_det = torch.are_deterministic_algorithms_enabled()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    return prev_det


def load_benchmark_payload(path: Path, *, allow_unsafe_pickle: bool = False) -> dict[str, Any]:
    """Load SCBenchmark `<dataset>_data.pt` payload (requires explicit allow_unsafe_pickle=True)."""
    if not allow_unsafe_pickle:
        raise ValueError(
            f"Refusing unrestricted pickle load for {path}; pass allow_unsafe_pickle=True "
            f"(or --trust-scbenchmark-pt on the CLI) for trusted SCBenchmark .pt files."
        )
    data = torch.load(path, map_location="cpu", weights_only=False)
    n = len(data["cls_name"])
    if n < 2 or any(len(data[k]) != n for k in ("genes", "expressions")):
        raise ValueError(f"Inconsistent dataset fields in {path}")
    return data


def build_splits(
    labels: np.ndarray,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Build exact 70/30 unstratified (torch.randperm) and stratified splits."""
    n = len(labels)
    out: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {
        "legacy_unstratified": {},
        "stratified": {},
    }
    counts = np.bincount(labels)
    singleton_classes = set(np.flatnonzero(counts == 1).tolist())
    singleton_idx = (
        np.flatnonzero(np.isin(labels, list(singleton_classes)))
        if singleton_classes
        else np.empty(0, dtype=np.int64)
    )
    multi_idx = (
        np.flatnonzero(~np.isin(labels, list(singleton_classes)))
        if singleton_classes
        else np.arange(n, dtype=np.int64)
    )

    for seed in seeds:
        order = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed))).numpy()
        split_pt = int(n * 0.7)
        out["legacy_unstratified"][int(seed)] = (
            order[:split_pt].astype(np.int64),
            order[split_pt:].astype(np.int64),
        )
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=int(seed))
        tr_rel, te_rel = next(sss.split(multi_idx, labels[multi_idx]))
        tr = np.concatenate([multi_idx[tr_rel], singleton_idx]).astype(np.int64)
        te = multi_idx[te_rel].astype(np.int64)
        out["stratified"][int(seed)] = (tr, te)
    return out


def prepare_batch(
    payload: Mapping[str, Any],
    rows: Sequence[int],
    *,
    weighted: bool,
    vocab: Mapping[str, int],
    budget: int = 512,
    embedding_seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically sample up to `budget` expressed genes per cell with [CLS] prepended."""
    pad_id = int(vocab["<pad>"])
    cls_id = int(vocab["<cls>"])
    tokens = torch.full((len(rows), budget + 1), pad_id, dtype=torch.long)
    values = torch.zeros((len(rows), budget + 1), dtype=torch.float32)
    tokens[:, 0] = cls_id

    for pos, row in enumerate(rows):
        raw_genes = np.asarray(payload["genes"][row], dtype=np.int64)
        raw_values = np.asarray(payload["expressions"][row], dtype=np.float32)
        if (
            raw_genes.ndim != 1
            or raw_values.shape != raw_genes.shape
            or len(raw_genes) == 0
            or not np.isfinite(raw_values).all()
            or np.any(raw_genes < 0)
            or np.any(raw_genes >= pad_id)
            or np.any(raw_values < 0)
        ):
            raise ValueError(f"Invalid prepared benchmark row {row}")
        genes = torch.as_tensor(raw_genes)
        expressions = torch.as_tensor(raw_values)
        generator = torch.Generator().manual_seed(embedding_seed * 1_000_003 + int(row))
        if len(genes) >= budget:
            if weighted:
                weights = expressions - expressions.min() + 1e-5
                select = torch.multinomial(weights, budget, replacement=False, generator=generator)
            else:
                select = torch.randperm(len(genes), generator=generator)[:budget]
            genes, expressions = genes[select], expressions[select]
        tokens[pos, 1 : len(genes) + 1] = genes
        values[pos, 1 : len(genes) + 1] = expressions
    return tokens, values, tokens.eq(pad_id)


def extract_features(
    payload: Mapping[str, Any],
    model: FrozenEncoder,
    vocab: Mapping[str, int],
    *,
    weighted: bool,
    device: torch.device,
    budget: int = 512,
    batch_size: int = 64,
) -> np.ndarray:
    n = len(payload["cls_name"])
    features = np.empty((n, 256), dtype=np.float32)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        genes, values, mask = prepare_batch(
            payload, range(start, stop), weighted=weighted, vocab=vocab, budget=budget
        )
        with torch.inference_mode():
            out = model(genes.to(device), values.to(device), mask.to(device))
            if not torch.isfinite(out).all() or torch.any(out.norm(dim=1) <= 1e-12):
                raise ValueError("Non-finite or zero-norm cell embedding")
            features[start:stop] = out.float().cpu().numpy()
    return features


def extract_pooling_features(
    payload: Mapping[str, Any],
    model: FrozenEncoder,
    vocab: Mapping[str, int],
    *,
    weighted: bool,
    device: torch.device,
    budget: int = 512,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    n = len(payload["cls_name"])
    out = {
        "cls_last": np.empty((n, 256), dtype=np.float32),
        "cls_penult": np.empty((n, 256), dtype=np.float32),
        "mean_vis": np.empty((n, 256), dtype=np.float32),
        "avg_cls_mean": np.empty((n, 256), dtype=np.float32),
        "concat_cls_mean": np.empty((n, 512), dtype=np.float32),
    }
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        genes, values, mask = prepare_batch(
            payload, range(start, stop), weighted=weighted, vocab=vocab, budget=budget
        )
        with torch.inference_mode():
            bundle = model.forward_pooling_bundle(genes.to(device), values.to(device), mask.to(device))
            for mode, tensor in bundle.items():
                out[mode][start:stop] = tensor.float().cpu().numpy()
    return out


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    num_classes: int,
    rare_classes_1pct: np.ndarray | None = None,
    rare_classes_5pct: np.ndarray | None = None,
    rare_classes_5pct_train: np.ndarray | None = None,
    prefix: str = "",
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    present = np.unique(y_true)
    all_labels = np.arange(int(num_classes), dtype=np.int64)

    acc = float(np.mean(y_pred == y_true) * 100.0)
    macro_f1_present = float(
        f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0) * 100.0
    )
    macro_f1_full = float(
        f1_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0) * 100.0
    )
    bal_acc = float(balanced_accuracy_score(y_true, y_pred) * 100.0)

    def _rare_recall(cls_ids: np.ndarray | None) -> tuple[float | None, int]:
        if cls_ids is None or len(cls_ids) == 0:
            return None, 0
        recalls = []
        for cid in cls_ids:
            mask = y_true == int(cid)
            if np.any(mask):
                recalls.append(float(np.mean(y_pred[mask] == int(cid)) * 100.0))
        if not recalls:
            return None, 0
        return float(np.mean(recalls)), len(recalls)

    rare_1, n_rare_1 = _rare_recall(rare_classes_1pct)
    rare_5, n_rare_5 = _rare_recall(rare_classes_5pct)
    rare_5_tr, n_rare_5_tr = _rare_recall(rare_classes_5pct_train)
    return {
        f"{prefix}accuracy": acc,
        f"{prefix}macro_f1_present": macro_f1_present,
        f"{prefix}macro_f1_full": macro_f1_full,
        f"{prefix}balanced_accuracy": bal_acc,
        f"{prefix}rare_recall": rare_1,
        f"{prefix}n_rare_classes_eval": n_rare_1,
        f"{prefix}rare_recall_5pct": rare_5,
        f"{prefix}n_rare_classes_5pct_eval": n_rare_5,
        f"{prefix}rare_recall_5pct_train": rare_5_tr,
        f"{prefix}n_rare_classes_5pct_train_eval": n_rare_5_tr,
    }


def fixed_epoch_linear_probe(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    train_indices: np.ndarray,
    eval_indices: np.ndarray,
    seed: int,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 0.005,
    device: torch.device = torch.device("cpu"),
    num_classes: int | None = None,
    return_predictions: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], np.ndarray]:
    """Train a linear head on frozen features and evaluate once at the final epoch."""
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("Linear probe arguments must be positive")
    prev_det = _set_deterministic_seed(seed, device)
    try:
        n_cls = int(num_classes) if num_classes is not None else int(labels.max()) + 1
        train_features = torch.from_numpy(features[train_indices])
        train_labels = torch.from_numpy(labels[train_indices])
        eval_features = torch.from_numpy(features[eval_indices]).to(device)
        eval_labels = torch.from_numpy(labels[eval_indices]).to(device)

        loader = DataLoader(
            TensorDataset(train_features, train_labels),
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            num_workers=0,
            drop_last=False,
        )
        linear = nn.Linear(features.shape[1], n_cls).to(device)
        optimizer = torch.optim.Adam(linear.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        final_train_loss = float("nan")
        for _ in range(epochs):
            linear.train()
            loss_sum = 0.0
            examples = 0
            for bx, by in loader:
                bx = bx.to(device)
                by = by.to(device)
                loss = criterion(linear(bx), by)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                cnt = int(by.numel())
                loss_sum += float(loss.detach().item()) * cnt
                examples += cnt
            final_train_loss = loss_sum / max(1, examples)

        linear.eval()
        with torch.inference_mode():
            pred = linear(eval_features).argmax(dim=1)
            accuracy = float(pred.eq(eval_labels).float().mean().item() * 100.0)
            pred_np = pred.cpu().numpy().astype(np.int64)
        out = {
            "linear_accuracy_epoch_final": accuracy,
            "linear_final_train_loss": final_train_loss,
        }
        if return_predictions:
            return out, pred_np
        return out
    finally:
        torch.use_deterministic_algorithms(prev_det)


def evaluate_one(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    train_indices: np.ndarray,
    eval_indices: np.ndarray,
    seed: int,
    knn_k: int = 10,
    linear_epochs: int = 50,
    linear_batch_size: int = 64,
    linear_lr: float = 0.005,
    device: torch.device = torch.device("cpu"),
    num_classes: int | None = None,
    raw_gene_counts: np.ndarray | None = None,
    return_predictions: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run exact 10-NN and 50-epoch linear probes on one train/test split."""
    normalized = l2_normalize(features)
    n_cls = int(num_classes) if num_classes is not None else int(labels.max()) + 1
    counts = np.bincount(labels, minlength=n_cls)
    prevalence = counts / max(len(labels), 1)
    rare_1pct = np.flatnonzero((counts > 0) & (prevalence < 0.01))
    rare_5pct = np.flatnonzero((counts > 0) & (prevalence < 0.05))
    tr_counts = np.bincount(labels[train_indices], minlength=n_cls)
    tr_prev = tr_counts / max(len(train_indices), 1)
    rare_5pct_train = np.flatnonzero((tr_counts > 0) & (tr_prev < 0.05))

    knn = KNeighborsClassifier(n_neighbors=min(knn_k, len(train_indices)), algorithm="auto", n_jobs=4)
    knn.fit(normalized[train_indices], labels[train_indices])
    y_true = labels[eval_indices].astype(np.int64)
    y_pred_knn = knn.predict(normalized[eval_indices]).astype(np.int64)
    knn_metrics = compute_classification_metrics(
        y_true, y_pred_knn, num_classes=n_cls,
        rare_classes_1pct=rare_1pct,
        rare_classes_5pct=rare_5pct,
        rare_classes_5pct_train=rare_5pct_train,
        prefix="knn_",
    )

    lin_base, y_pred_lin = fixed_epoch_linear_probe(
        normalized, labels,
        train_indices=train_indices, eval_indices=eval_indices,
        seed=seed, epochs=linear_epochs, batch_size=linear_batch_size,
        learning_rate=linear_lr, device=device, num_classes=n_cls, return_predictions=True,
    )
    lin_extra = compute_classification_metrics(
        y_true, y_pred_lin, num_classes=n_cls,
        rare_classes_1pct=rare_1pct,
        rare_classes_5pct=rare_5pct,
        rare_classes_5pct_train=rare_5pct_train,
        prefix="linear_",
    )
    lin_extra.pop("linear_accuracy", None)

    metrics: dict[str, Any] = {
        **knn_metrics,
        **lin_base,
        **lin_extra,
        "n_classes_total": n_cls,
        "n_rare_classes_dataset": int(len(rare_1pct)),
        "n_rare_classes_5pct_dataset": int(len(rare_5pct)),
    }
    if raw_gene_counts is not None:
        rl_te = np.asarray(raw_gene_counts, dtype=np.int32)[eval_indices]
        for tag, mask in (("trunc", rl_te > 512), ("untrunc", rl_te <= 512)):
            cnt = int(mask.sum())
            metrics[f"n_test_{tag}"] = cnt
            if cnt > 0:
                metrics[f"knn_acc_{tag}"] = float(np.mean(y_pred_knn[mask] == y_true[mask]) * 100.0)
                metrics[f"lin_acc_{tag}"] = float(np.mean(y_pred_lin[mask] == y_true[mask]) * 100.0)
            else:
                metrics[f"knn_acc_{tag}"] = float("nan")
                metrics[f"lin_acc_{tag}"] = float("nan")

    if return_predictions:
        return metrics, {
            "test_idx": np.asarray(eval_indices, dtype=np.int64),
            "y_true": y_true,
            "y_pred_knn": y_pred_knn,
            "y_pred_linear": y_pred_lin,
        }
    return metrics


def _aggregate_macro_within_seed(
    per_dataset_by_seed: Mapping[str, Mapping[int, Mapping[str, Any]]],
    datasets: Sequence[str],
    seeds: Sequence[int] = SEEDS,
) -> dict[str, Any]:
    """Compute equal-weight dataset macro within each seed, then mean and ddof=1 SD across seeds."""
    all_keys = sorted(
        {
            k
            for ds in datasets
            if ds in per_dataset_by_seed
            for s in seeds
            if int(s) in per_dataset_by_seed[ds]
            for k in per_dataset_by_seed[ds][int(s)].keys()
        }
    )
    macro: dict[str, Any] = {}
    for key in all_keys:
        seed_macros = []
        n_contrib = []
        for s in seeds:
            vals = []
            for ds in datasets:
                v = per_dataset_by_seed.get(ds, {}).get(int(s), {}).get(key)
                if isinstance(v, (int, float)) and not math.isnan(float(v)):
                    vals.append(float(v))
            if vals:
                seed_macros.append(float(statistics.mean(vals)))
                n_contrib.append(len(vals))
        if seed_macros:
            macro[key] = {
                "mean": float(statistics.mean(seed_macros)),
                "std": float(statistics.stdev(seed_macros)) if len(seed_macros) > 1 else 0.0,
                "n_seeds": len(seed_macros),
                "n_datasets_min": min(n_contrib),
            }
    return macro


def evaluate_pca_baseline(
    payload: Mapping[str, Any],
    vocab: Mapping[str, int],
    *,
    weighted: bool,
    n_components: int = 256,
    budget: int = 512,
    seeds: Sequence[int] = SEEDS,
    scheme: str = "legacy_unstratified",
    device: torch.device = torch.device("cpu"),
    return_per_seed: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Split-fitted PCA-256 baseline fitting TruncatedSVD strictly on training cells per split."""
    names = sorted(set(payload["cls_name"]))
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    labels = np.asarray([name_to_idx[x] for x in payload["cls_name"]], dtype=np.int64)
    raw_len = np.asarray([len(g) for g in payload["genes"]], dtype=np.int32)
    n_cells = len(labels)
    pad_id = int(vocab["<pad>"])

    rows_l, cols_l, vals_l = [], [], []
    for start in range(0, n_cells, 1024):
        stop = min(start + 1024, n_cells)
        toks, vals, _ = prepare_batch(payload, range(start, stop), weighted=weighted, vocab=vocab, budget=budget)
        t_np = toks[:, 1:].numpy()
        v_np = vals[:, 1:].numpy()
        valid = t_np != pad_id
        rr, cc = np.nonzero(valid)
        rows_l.append(rr.astype(np.int32) + start)
        cols_l.append(t_np[rr, cc].astype(np.int32))
        vals_l.append(v_np[rr, cc].astype(np.float32))

    X = sparse.csr_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(n_cells, pad_id),
    )
    splits = build_splits(labels, seeds)
    by_seed: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        tr, te = splits[scheme][int(seed)]
        k_comp = min(int(n_components), max(1, min(len(tr) - 1, X.shape[1] - 1)))
        svd = TruncatedSVD(n_components=k_comp, random_state=int(seed))
        z_tr = svd.fit_transform(X[tr]).astype(np.float32)
        z_te = svd.transform(X[te]).astype(np.float32)
        full_z = np.zeros((n_cells, k_comp), dtype=np.float32)
        full_z[tr] = z_tr
        full_z[te] = z_te
        norms = np.linalg.norm(full_z, axis=1, keepdims=True)
        full_z[norms[:, 0] <= 1e-12, 0] = 1.0
        by_seed[int(seed)] = evaluate_one(
            full_z, labels,
            train_indices=tr, eval_indices=te,
            seed=int(seed), device=device, num_classes=len(names), raw_gene_counts=raw_len,
        )
    agg = _aggregate_seed_dicts([by_seed[int(s)] for s in seeds])
    if return_per_seed:
        return agg, by_seed
    return agg


def evaluate_pca_suite(
    *,
    vocab_path: Path,
    data_dir: Path,
    out_dir: Path,
    protocols: Sequence[str] = ("weighted512", "uniform512"),
    datasets: Sequence[str] = DATASETS,
    schemes: Sequence[str] = ("legacy_unstratified",),
    n_components: int = 256,
    device: torch.device = torch.device("cpu"),
    trust_benchmark_payloads: bool = False,
) -> dict[str, Any]:
    """Run split-fitted PCA-256 reference baseline across protocols and datasets (Table 1)."""
    t0 = time.time()
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    protocols_out: dict[str, Any] = {}
    for proto in protocols:
        weighted = proto.startswith("weighted")
        budget = 256 if proto.endswith("256") else 512
        schemes_out: dict[str, Any] = {}
        for scheme in schemes:
            per_dataset: dict[str, Any] = {}
            per_ds_by_seed: dict[str, dict[int, dict[str, Any]]] = {}
            for ds in datasets:
                payload = load_benchmark_payload(
                    data_dir / f"{ds}_data.pt", allow_unsafe_pickle=trust_benchmark_payloads
                )
                agg, by_seed = evaluate_pca_baseline(
                    payload, vocab, weighted=weighted, n_components=n_components,
                    budget=budget, seeds=SEEDS, scheme=scheme, device=device, return_per_seed=True,
                )
                per_dataset[ds] = agg
                per_ds_by_seed[ds] = by_seed
            schemes_out[scheme] = {
                "per_dataset": per_dataset,
                "macro_10ds": _aggregate_macro_within_seed(per_ds_by_seed, datasets, SEEDS),
            }
        protocols_out[proto] = schemes_out

    summary = {
        "complete": True,
        "mode": f"pca{n_components}",
        "elapsed_seconds": round(time.time() - t0, 2),
        "protocols": protocols_out,
    }
    atomic_json_write(out_dir / "pca_annotation_summary.json", summary)
    return summary


def _aggregate_seed_dicts(seed_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in seed_metrics[0].keys():
        vals = [
            float(sm[key])
            for sm in seed_metrics
            if isinstance(sm.get(key), (int, float)) and not math.isnan(float(sm[key]))
        ]
        if vals:
            out[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
    return out


def paired_wilcoxon_10ds(
    per_dataset_a: Mapping[str, Mapping[str, Any]],
    per_dataset_b: Mapping[str, Mapping[str, Any]],
    *,
    metric: str,
    datasets: Sequence[str] = DATASETS,
) -> dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank test across datasets (A minus B)."""
    diffs = []
    for ds in datasets:
        va = per_dataset_a.get(ds, {}).get(metric)
        vb = per_dataset_b.get(ds, {}).get(metric)
        if va is not None and vb is not None:
            diffs.append(float(va["mean"]) - float(vb["mean"]))
    if len(diffs) < 2:
        return {"n": len(diffs), "mean_diff": None, "p_value": None, "wins": 0, "losses": 0}
    arr = np.asarray(diffs, dtype=np.float64)
    pval = 1.0 if np.all(arr == 0) else float(wilcoxon(arr, alternative="two-sided", zero_method="wilcox")[1])
    return {
        "n": len(diffs),
        "mean_diff": round(float(arr.mean()), 4),
        "median_diff": round(float(np.median(arr)), 4),
        "p_value": pval,
        "wins": int(np.sum(arr > 0)),
        "losses": int(np.sum(arr < 0)),
    }


def evaluate_annotation_suite(
    *,
    checkpoint_path: Path,
    vocab_path: Path,
    data_dir: Path,
    out_dir: Path,
    protocols: Sequence[str] = ("weighted512", "uniform512"),
    datasets: Sequence[str] = DATASETS,
    schemes: Sequence[str] = ("legacy_unstratified",),
    eval_concat: bool = True,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 128,
    allow_unsafe_pickle: bool = False,
    trust_benchmark_payloads: bool = False,
) -> dict[str, Any]:
    """Run full matched-protocol 5-seed frozen annotation evaluation across benchmarks."""
    t0 = time.time()
    model, vocab, audit = load_encoder(
        checkpoint_path, vocab_path, device=device, allow_unsafe_pickle=allow_unsafe_pickle
    )
    protocols_out: dict[str, Any] = {}

    for proto in protocols:
        weighted = proto.startswith("weighted")
        budget = 256 if proto.endswith("256") else 512
        schemes_out: dict[str, Any] = {}

        per_ds_feats: dict[str, tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, int, dict[str, Any]]] = {}
        for ds in datasets:
            payload = load_benchmark_payload(
                data_dir / f"{ds}_data.pt", allow_unsafe_pickle=trust_benchmark_payloads
            )
            names = sorted(set(payload["cls_name"]))
            name_to_idx = {nm: i for i, nm in enumerate(names)}
            labels = np.asarray([name_to_idx[x] for x in payload["cls_name"]], dtype=np.int64)
            raw_len = np.asarray([len(g) for g in payload["genes"]], dtype=np.int32)
            splits = build_splits(labels, SEEDS)
            if eval_concat:
                bundle = extract_pooling_features(
                    payload, model, vocab, weighted=weighted, device=device, budget=budget, batch_size=batch_size
                )
                feats = {"cls": bundle["cls_last"], "concat": bundle["concat_cls_mean"]}
            else:
                feats = {
                    "cls": extract_features(
                        payload, model, vocab, weighted=weighted, device=device, budget=budget, batch_size=batch_size
                    )
                }
            per_ds_feats[ds] = (feats, labels, raw_len, len(names), splits)

        for scheme in schemes:
            per_dataset: dict[str, Any] = {}
            per_dataset_concat: dict[str, Any] = {}
            cls_by_seed: dict[str, dict[int, dict[str, Any]]] = {}
            concat_by_seed: dict[str, dict[int, dict[str, Any]]] = {}
            for ds in datasets:
                feats, labels, raw_len, n_cls, splits = per_ds_feats[ds]
                cls_by_seed[ds] = {}
                concat_by_seed[ds] = {}
                for seed in SEEDS:
                    tr, te = splits[scheme][seed]
                    cls_by_seed[ds][int(seed)] = evaluate_one(
                        feats["cls"], labels,
                        train_indices=tr, eval_indices=te, seed=seed,
                        device=device, num_classes=n_cls, raw_gene_counts=raw_len,
                    )
                    if eval_concat:
                        concat_by_seed[ds][int(seed)] = evaluate_one(
                            feats["concat"], labels,
                            train_indices=tr, eval_indices=te, seed=seed,
                            device=device, num_classes=n_cls, raw_gene_counts=raw_len,
                        )
                per_dataset[ds] = _aggregate_seed_dicts([cls_by_seed[ds][int(s)] for s in SEEDS])
                if eval_concat:
                    per_dataset_concat[ds] = _aggregate_seed_dicts([concat_by_seed[ds][int(s)] for s in SEEDS])

            entry: dict[str, Any] = {
                "per_dataset": per_dataset,
                "macro_10ds": _aggregate_macro_within_seed(cls_by_seed, datasets, SEEDS),
            }
            if eval_concat:
                entry["per_dataset_concat"] = per_dataset_concat
                entry["macro_10ds_concat"] = _aggregate_macro_within_seed(concat_by_seed, datasets, SEEDS)
            schemes_out[scheme] = entry
        protocols_out[proto] = schemes_out

    summary = {
        "complete": True,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "audit": audit,
        "elapsed_seconds": round(time.time() - t0, 2),
        "protocols": protocols_out,
    }
    atomic_json_write(out_dir / "annotation_summary.json", summary)
    return summary
