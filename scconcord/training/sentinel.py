"""Held-out sentinel manifest construction and no-gradient sentinel probe runtime."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from scconcord.data.views import DeterministicPairCollator
from scconcord.training.controller import compute_embedding_metrics, stratified_sentinel_split
from scconcord.training.reconstruction import reconstruction_metrics
from scconcord.vocab import file_sha256


def python_indices(indices: Iterable[int]) -> list[int]:
    return [int(index) for index in indices]


def candidate_indices(n_rows: int, candidate_size: int, *, seed: int) -> np.ndarray:
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if candidate_size <= 0 or candidate_size > n_rows:
        raise ValueError("candidate_size must be in [1, n_rows]")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=candidate_size, replace=False).astype(np.int64))


def read_parquet_rows(
    path: Path,
    row_indices: np.ndarray,
    *,
    batch_size: int = 10_000,
) -> list[Dict[str, Any]]:
    """Read selected Parquet rows in one sequential pass without caching the full dataset."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    requested = np.asarray(row_indices, dtype=np.int64)
    parquet = pq.ParquetFile(path)
    n_rows = parquet.metadata.num_rows
    if requested.ndim != 1:
        raise ValueError("row_indices must be one-dimensional")
    if requested.size != np.unique(requested).size:
        raise ValueError("row_indices must be unique")
    if requested.size and (requested.min() < 0 or requested.max() >= n_rows):
        raise ValueError("Requested row is outside Parquet bounds")
    if requested.size == 0:
        return []

    order = np.argsort(requested)
    sorted_rows = requested[order]
    output: list[Optional[Dict[str, Any]]] = [None] * len(requested)
    global_start = 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["genes", "expressions"]):
        global_end = global_start + len(batch)
        left = int(np.searchsorted(sorted_rows, global_start, side="left"))
        right = int(np.searchsorted(sorted_rows, global_end, side="left"))
        if right > left:
            local_rows = sorted_rows[left:right] - global_start
            selected = batch.take(pa.array(local_rows))
            for offset, record in enumerate(selected.to_pylist()):
                output[int(order[left + offset])] = record
        global_start = global_end
        if right == len(sorted_rows):
            break
    if any(record is None for record in output):
        raise RuntimeError("Failed to read every requested Parquet row")
    return [record for record in output if record is not None]


def compute_candidate_features(
    records: Iterable[Mapping[str, Sequence[float]]],
    panel: np.ndarray,
    degree: np.ndarray,
) -> Dict[str, np.ndarray]:
    panel = np.asarray(panel, dtype=np.int8)
    degree = np.asarray(degree, dtype=np.float64)
    if panel.ndim != 1 or degree.ndim != 1 or len(panel) != len(degree):
        raise ValueError("panel and degree must be equal-length vectors")
    hub_threshold = float(np.quantile(degree, 0.80, method="lower"))

    nonzero_count: list[int] = []
    expression_mass: list[float] = []
    hub_fraction: list[float] = []
    panel_side1_fraction: list[float] = []
    for record in records:
        genes = np.asarray(record["genes"], dtype=np.int64)
        expressions = np.asarray(record["expressions"], dtype=np.float64)
        if genes.shape != expressions.shape:
            raise ValueError("genes and expressions must have equal shape")
        valid = (genes >= 0) & (genes < len(panel)) & np.isfinite(expressions)
        genes = genes[valid]
        expressions = expressions[valid]
        nonzero_count.append(int(np.count_nonzero(expressions)))
        expression_mass.append(float(expressions.sum()))
        if genes.size:
            hub_fraction.append(float((degree[genes] >= hub_threshold).mean()))
            panel_side1_fraction.append(float((panel[genes] == 1).mean()))
        else:
            hub_fraction.append(0.0)
            panel_side1_fraction.append(0.0)

    return {
        "nonzero_count": np.asarray(nonzero_count, dtype=np.int32),
        "expression_mass": np.asarray(expression_mass, dtype=np.float64),
        "hub_fraction": np.asarray(hub_fraction, dtype=np.float64),
        "panel_side1_fraction": np.asarray(panel_side1_fraction, dtype=np.float64),
    }


def complement_training_indices(
    n_rows: int,
    *,
    gate_indices: Sequence[int],
    audit_indices: Sequence[int],
    panel_audit_indices: Sequence[int] = (),
) -> np.ndarray:
    """Return sorted training row indices strictly disjoint from gate, audit, and panel-audit rows."""
    gate = np.asarray(gate_indices, dtype=np.int64)
    audit = np.asarray(audit_indices, dtype=np.int64)
    panel_audit = np.asarray(panel_audit_indices, dtype=np.int64)
    if np.intersect1d(gate, audit).size:
        raise ValueError("gate and audit indices overlap")
    excluded = np.concatenate([gate, audit, panel_audit])
    if excluded.size != np.unique(excluded).size:
        raise ValueError("Held-out sentinel/audit indices contain duplicates")
    if excluded.size and (excluded.min() < 0 or excluded.max() >= n_rows):
        raise ValueError("Held-out index lies outside dataset bounds")
    keep = np.ones(n_rows, dtype=bool)
    keep[excluded] = False
    return np.flatnonzero(keep).astype(np.int64)


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    cleaned = dict(manifest)
    cleaned.pop("manifest_sha256", None)
    canonical = json.dumps(
        cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def sampled_file_sha256(path: Path, sample_bytes: int = 1024 * 1024) -> str:
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        digest.update(handle.read(sample_bytes))
        if size > sample_bytes:
            handle.seek(max(size - sample_bytes, 0))
            digest.update(handle.read(sample_bytes))
    digest.update(str(size).encode("ascii"))
    return digest.hexdigest()


def build_sentinel_manifest(
    *,
    train_path: Path,
    panel_path: Path,
    view_sampler: str = "weighted50",
    candidate_size: int = 50_000,
    gate_size: int = 2_048,
    audit_size: int = 2_048,
    panel_audit_size: int = 5_000,
    selection_seed: int = 20_260_714,
) -> Dict[str, Any]:
    """Build deterministic held-out gate, audit, and panel-audit manifest from training Parquet."""
    import pyarrow.parquet as pq

    panel_data = np.load(panel_path)
    panel = panel_data["panel"].astype(np.int8)
    degree = panel_data["degree"].astype(np.float64)

    parquet = pq.ParquetFile(train_path)
    n_rows = int(parquet.metadata.num_rows)
    fingerprint = {
        "rows": n_rows,
        "row_groups": int(parquet.metadata.num_row_groups),
        "size_bytes": int(train_path.stat().st_size),
        "sampled_sha256": sampled_file_sha256(train_path),
    }
    candidates = candidate_indices(n_rows, min(candidate_size, n_rows), seed=selection_seed)
    records = read_parquet_rows(train_path, candidates)
    features = compute_candidate_features(records, panel, degree)
    split = stratified_sentinel_split(
        row_indices=candidates,
        nonzero_count=features["nonzero_count"],
        hub_fraction=features["hub_fraction"],
        gate_size=gate_size,
        audit_size=audit_size,
        seed=selection_seed,
    )

    used = set(split["gate_indices"].tolist()) | set(split["audit_indices"].tolist())
    remaining = np.array([r for r in candidates.tolist() if r not in used], dtype=np.int64)
    rng_pa = np.random.default_rng(selection_seed + 99)
    n_pa = min(int(panel_audit_size), len(remaining))
    panel_audit_rows = np.sort(rng_pa.choice(remaining, size=n_pa, replace=False)) if n_pa > 0 else np.empty(0, dtype=np.int64)

    pos_by_row = {int(r): i for i, r in enumerate(candidates.tolist())}
    nonzero_bins = np.digitize(features["nonzero_count"], np.quantile(features["nonzero_count"], [0.25, 0.50, 0.75]), right=True)
    hub_bins = np.digitize(features["hub_fraction"], np.quantile(features["hub_fraction"], [0.25, 0.50, 0.75]), right=True)
    strata = (4 * nonzero_bins + hub_bins).astype(np.int8)

    def _pack(indices: np.ndarray) -> list[Dict[str, Any]]:
        return [
            {
                "row_index": int(r),
                "nonzero_count": int(features["nonzero_count"][pos_by_row[int(r)]]),
                "expression_mass": float(features["expression_mass"][pos_by_row[int(r)]]),
                "hub_fraction": float(features["hub_fraction"][pos_by_row[int(r)]]),
                "panel_side1_fraction": float(features["panel_side1_fraction"][pos_by_row[int(r)]]),
                "stratum": int(strata[pos_by_row[int(r)]]),
            }
            for r in indices.tolist()
        ]

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "view_sampler": view_sampler,
        "selection_seed": int(selection_seed),
        "candidate_size": int(len(candidates)),
        "gate_size": int(gate_size),
        "audit_size": int(audit_size),
        "dataset": fingerprint,
        "panel": {
            "sha256": file_sha256(panel_path),
            "vocab_size": int(len(panel)),
            "cut_fraction": float(panel_data["cut_fraction"]),
        },
        "probe_seeds": {
            "primary_view": int(selection_seed),
            "primary_mask": int(selection_seed + 1),
            "robustness_view": int(selection_seed + 2),
            "robustness_mask": int(selection_seed + 3),
        },
        "gate": _pack(split["gate_indices"]),
        "audit": _pack(split["audit_indices"]),
        "panel_audit_rows": [int(r) for r in panel_audit_rows.tolist()],
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    return manifest


def load_and_validate_manifest(
    path: Path,
    *,
    train_rows: int,
    panel_path: Path,
    view_sampler: str,
) -> Dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_sha256") != manifest_digest(manifest):
        raise ValueError(f"Manifest digest mismatch at {path}")
    if int(manifest["dataset"]["rows"]) != int(train_rows):
        raise ValueError("Manifest row count mismatch")
    if manifest["panel"]["sha256"] != file_sha256(panel_path):
        raise ValueError(f"Manifest panel sha256 mismatch: {panel_path}")
    if manifest.get("view_sampler", view_sampler) != view_sampler:
        raise ValueError("Manifest view_sampler mismatch")
    return manifest


def _prepare_inputs(
    genes: torch.Tensor,
    values: torch.Tensor,
    masked_values: torch.Tensor,
    *,
    cls_token_id: int,
    pad_token_id: int,
    cls_value: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = genes.size(0)
    cls_genes = torch.full((batch_size, 1), cls_token_id, dtype=torch.long, device=genes.device)
    cls_values = torch.full((batch_size, 1), cls_value, dtype=torch.float32, device=genes.device)
    input_gene_ids = torch.cat([cls_genes, genes], dim=1)
    input_values = torch.cat([cls_values, masked_values], dim=1)
    target_values = torch.cat([cls_values, values], dim=1)
    padding_mask = input_gene_ids.eq(pad_token_id)
    return input_gene_ids, input_values, target_values, padding_mask


def _accumulate_errors(
    accumulator: Dict[str, float],
    *,
    prediction: torch.Tensor,
    target: torch.Tensor,
    masked_input: torch.Tensor,
    input_gene_ids: torch.Tensor,
    valid_rows: torch.Tensor,
    mask_value: float,
    degree: torch.Tensor,
    hub_threshold: float,
    view_name: str,
) -> None:
    masked = masked_input.eq(mask_value) & valid_rows[:, None]
    squared_error = (prediction.float() - target.float()).square()
    accumulator[f"{view_name}_sum"] += float(squared_error[masked].sum().item())
    accumulator[f"{view_name}_count"] += int(masked.sum().item())

    in_range = (input_gene_ids >= 0) & (input_gene_ids < len(degree))
    safe_ids = input_gene_ids.clamp(0, len(degree) - 1)
    is_hub = in_range & degree[safe_ids].ge(hub_threshold)
    hub_mask = masked & is_hub
    peripheral_mask = masked & in_range & ~is_hub
    accumulator["hub_sum"] += float(squared_error[hub_mask].sum().item())
    accumulator["hub_count"] += int(hub_mask.sum().item())
    accumulator["peripheral_sum"] += float(squared_error[peripheral_mask].sum().item())
    accumulator["peripheral_count"] += int(peripheral_mask.sum().item())


def _mean_or_nan(total: float, count: float) -> float:
    return float(total / count) if count else float("nan")


def run_sentinel_probe(
    *,
    model: torch.nn.Module,
    dataset: Sequence[Any],
    collator: DeterministicPairCollator,
    batch_size: int,
    device: torch.device,
    cls_token_id: int,
    pad_token_id: int,
    cls_value: float,
    mask_value: float,
    degree: np.ndarray,
    fp16: bool,
) -> Dict[str, float]:
    """Evaluate fixed sentinel cohort without gradients or RNG side effects."""
    if len(dataset) < 2:
        raise ValueError("Sentinel dataset must contain at least two cells")
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    numpy_rng_state = np.random.get_state()
    was_training = model.training

    degree_array = np.asarray(degree, dtype=np.float32)
    positive_degree = degree_array[degree_array > 0]
    hub_reference = positive_degree if positive_degree.size else degree_array
    hub_threshold = float(np.quantile(hub_reference, 0.80, method="lower"))
    degree_tensor = torch.as_tensor(degree_array, device=device)

    embeddings_1: list[np.ndarray] = []
    embeddings_2: list[np.ndarray] = []
    accumulator: Dict[str, float] = {
        "view1_sum": 0.0,
        "view1_count": 0.0,
        "view2_sum": 0.0,
        "view2_count": 0.0,
        "hub_sum": 0.0,
        "hub_count": 0.0,
        "peripheral_sum": 0.0,
        "peripheral_count": 0.0,
    }
    mvc_accumulator = dict(accumulator)
    view1_sizes: list[float] = []
    view2_sizes: list[float] = []
    valid_count = 0

    try:
        model.eval()
        collator.reset()
        with torch.no_grad():
            for start in range(0, len(dataset), batch_size):
                items = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
                batch = collator(items)
                view1_sizes.append(float(batch["_v1_avg"].item()))
                view2_sizes.append(float(batch["_v2_avg"].item()))
                batch = {
                    k: v.to(device)
                    for k, v in batch.items()
                    if isinstance(v, torch.Tensor) and not k.startswith("_")
                }
                valid_rows = batch["valid"].bool()
                valid_count += int(valid_rows.sum().item())
                inputs_1 = _prepare_inputs(
                    batch["gene_1"], batch["expr_1"], batch["masked_1"],
                    cls_token_id=cls_token_id, pad_token_id=pad_token_id, cls_value=cls_value,
                )
                inputs_2 = _prepare_inputs(
                    batch["gene_2"], batch["expr_2"], batch["masked_2"],
                    cls_token_id=cls_token_id, pad_token_id=pad_token_id, cls_value=cls_value,
                )
                amp_ctx = (
                    torch.amp.autocast("cuda") if fp16 and device.type == "cuda" else nullcontext()
                )
                with amp_ctx:
                    out_1 = model(inputs_1[0], inputs_1[1], src_key_padding_mask=inputs_1[3])
                    out_2 = model(inputs_2[0], inputs_2[1], src_key_padding_mask=inputs_2[3])
                embeddings_1.append(F.normalize(out_1["cell_emb"][valid_rows].float(), dim=-1).cpu().numpy())
                embeddings_2.append(F.normalize(out_2["cell_emb"][valid_rows].float(), dim=-1).cpu().numpy())

                for view, out, inp in (("view1", out_1, inputs_1), ("view2", out_2, inputs_2)):
                    _accumulate_errors(
                        accumulator,
                        prediction=out["mlm_output"], target=inp[2], masked_input=inp[1],
                        input_gene_ids=inp[0], valid_rows=valid_rows, mask_value=mask_value,
                        degree=degree_tensor, hub_threshold=hub_threshold, view_name=view,
                    )
                    _accumulate_errors(
                        mvc_accumulator,
                        prediction=out["mvc_output"], target=inp[2], masked_input=inp[1],
                        input_gene_ids=inp[0], valid_rows=valid_rows, mask_value=mask_value,
                        degree=degree_tensor, hub_threshold=hub_threshold, view_name=view,
                    )

        if valid_count < 2:
            raise RuntimeError("Fewer than two valid sentinel cells")
        z1 = np.concatenate(embeddings_1, axis=0)
        z2 = np.concatenate(embeddings_2, axis=0)
        metrics = compute_embedding_metrics(z1, z2)
        total_sum = accumulator["view1_sum"] + accumulator["view2_sum"]
        total_count = accumulator["view1_count"] + accumulator["view2_count"]
        metrics.update(
            {
                "mlm": _mean_or_nan(total_sum, total_count),
                "mlm_view1": _mean_or_nan(accumulator["view1_sum"], accumulator["view1_count"]),
                "mlm_view2": _mean_or_nan(accumulator["view2_sum"], accumulator["view2_count"]),
                "mlm_hub": _mean_or_nan(accumulator["hub_sum"], accumulator["hub_count"]),
                "mlm_peripheral": _mean_or_nan(accumulator["peripheral_sum"], accumulator["peripheral_count"]),
                "masked_count": int(total_count),
                "hub_masked_count": int(accumulator["hub_count"]),
                "peripheral_masked_count": int(accumulator["peripheral_count"]),
                "valid_cells": int(valid_count),
                "view1_avg_genes": float(np.mean(view1_sizes)),
                "view2_avg_genes": float(np.mean(view2_sizes)),
            }
        )
        metrics.update(reconstruction_metrics(accumulator, mvc_accumulator))
        return metrics
    finally:
        model.train(was_training)
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
        np.random.set_state(numpy_rng_state)
