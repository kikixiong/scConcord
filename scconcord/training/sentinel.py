"""Held-out sentinel manifest construction, cache materialization, and no-gradient sentinel probes."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from scconcord.data.views import DeterministicPairCollator, ParquetBlockRawDataset
from scconcord.training.controller import compute_embedding_metrics, stratified_sentinel_split
from scconcord.training.reconstruction import reconstruction_metrics
from scconcord.vocab import file_sha256


def python_indices(indices: Iterable[int]) -> list[int]:
    return [int(index) for index in indices]


def candidate_indices(
    n_rows: int,
    candidate_size: int,
    *,
    seed: int,
    excluded_rows: Sequence[int] = (),
) -> np.ndarray:
    """Sample sorted candidate row indices strictly disjoint from excluded_rows."""
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    excluded = np.unique(np.asarray(excluded_rows, dtype=np.int64)) if len(excluded_rows) else np.empty(0, dtype=np.int64)
    if excluded.size and (excluded.min() < 0 or excluded.max() >= n_rows):
        raise ValueError("Excluded row index lies outside dataset bounds")
    available_count = n_rows - int(excluded.size)
    if candidate_size <= 0 or candidate_size > available_count:
        raise ValueError(f"candidate_size={candidate_size} must be in [1, {available_count}]")
    rng = np.random.default_rng(int(seed))
    if excluded.size == 0:
        return np.sort(rng.choice(n_rows, size=candidate_size, replace=False).astype(np.int64))
    mask = np.ones(n_rows, dtype=bool)
    mask[excluded] = False
    pool = np.flatnonzero(mask).astype(np.int64)
    return np.sort(rng.choice(pool, size=candidate_size, replace=False).astype(np.int64))


def read_parquet_rows(
    path: Path,
    row_indices: np.ndarray,
    *,
    batch_size: int = 10_000,
) -> list[Dict[str, Any]]:
    """Read selected Parquet rows sequentially from a single file OR sharded `_split/` layout."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    requested = np.asarray(row_indices, dtype=np.int64)
    if requested.ndim != 1:
        raise ValueError("row_indices must be one-dimensional")
    if requested.size != np.unique(requested).size:
        raise ValueError("row_indices must be unique")
    if requested.size == 0:
        return []

    raw_ds = ParquetBlockRawDataset(path)
    n_rows = len(raw_ds)
    if requested.min() < 0 or requested.max() >= n_rows:
        raise ValueError("Requested row is outside Parquet bounds")

    order = np.argsort(requested)
    sorted_rows = requested[order]
    output: list[Optional[Dict[str, Any]]] = [None] * len(requested)

    for block_idx, block_path in enumerate(raw_ds.block_paths):
        block_start = raw_ds.block_offsets[block_idx]
        block_end = raw_ds.block_offsets[block_idx + 1]
        b_left = int(np.searchsorted(sorted_rows, block_start, side="left"))
        b_right = int(np.searchsorted(sorted_rows, block_end, side="left"))
        if b_right <= b_left:
            continue
        block_targets = sorted_rows[b_left:b_right] - block_start
        parquet = pq.ParquetFile(block_path)
        local_start = 0
        for batch in parquet.iter_batches(batch_size=batch_size, columns=["genes", "expressions"]):
            local_end = local_start + len(batch)
            l_idx = int(np.searchsorted(block_targets, local_start, side="left"))
            r_idx = int(np.searchsorted(block_targets, local_end, side="left"))
            if r_idx > l_idx:
                take_rows = block_targets[l_idx:r_idx] - local_start
                selected = batch.take(pa.array(take_rows))
                for offset, record in enumerate(selected.to_pylist()):
                    output[int(order[b_left + l_idx + offset])] = record
            local_start = local_end
            if r_idx == len(block_targets):
                break

    if any(record is None for record in output):
        raise RuntimeError("Failed to read every requested Parquet row")
    return [record for record in output if record is not None]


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


def dataset_fingerprint(path: Path) -> Dict[str, Any]:
    """Compute shard-aware row count and sampled SHA-256 fingerprint."""
    raw_ds = ParquetBlockRawDataset(path)
    digest = hashlib.sha256()
    total_bytes = 0
    for block_path in raw_ds.block_paths:
        total_bytes += block_path.stat().st_size
        digest.update(sampled_file_sha256(block_path).encode("ascii"))
    return {
        "rows": int(len(raw_ds)),
        "num_shards": int(len(raw_ds.block_paths)),
        "size_bytes": int(total_bytes),
        "sampled_sha256": digest.hexdigest(),
    }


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


def build_sentinel_manifest(
    *,
    train_path: Path,
    panel_path: Path,
    view_sampler: str = "weighted50",
    candidate_size: int = 50_000,
    gate_size: int = 2_048,
    audit_size: int = 2_048,
    panel_audit_size: int = 10_000,
    selection_seed: int = 20_260_714,
) -> Dict[str, Any]:
    """Build deterministic held-out gate, audit, and 10k panel-audit manifest.

    If ``panel_path`` stores ``panel_build_rows`` (written by ``scripts/build_partition.py``),
    those graph-construction rows are excluded from ``panel_audit_rows`` (and from candidate
    sampling when corpus size permits) and their SHA-256 is recorded so downstream audits
    can verify zero overlap between partition construction and held-out evaluation.
    """
    panel_data = np.load(panel_path, allow_pickle=False)
    panel = panel_data["panel"].astype(np.int8)
    degree = panel_data["degree"].astype(np.float64)
    panel_type = str(panel_data["panel_type"].item()) if "panel_type" in panel_data else "unknown"
    panel_build_rows = (
        np.asarray(panel_data["panel_build_rows"], dtype=np.int64)
        if "panel_build_rows" in panel_data
        else np.empty(0, dtype=np.int64)
    )
    panel_build_sha = (
        str(panel_data["panel_build_rows_sha256"].item())
        if "panel_build_rows_sha256" in panel_data
        else (hashlib.sha256(panel_build_rows.tobytes()).hexdigest() if panel_build_rows.size else "")
    )

    fingerprint = dataset_fingerprint(train_path)
    n_rows = int(fingerprint["rows"])
    available_after_build = n_rows - int(panel_build_rows.size)
    required_heldout = int(gate_size) + int(audit_size) + int(panel_audit_size)
    if panel_build_rows.size and available_after_build < required_heldout:
        raise ValueError(
            f"Not enough rows ({available_after_build}) disjoint from panel_build_rows ({panel_build_rows.size}) "
            f"to allocate gate={gate_size}, audit={audit_size}, panel_audit={panel_audit_size}"
        )

    cand_size = min(int(candidate_size), available_after_build)
    if cand_size < int(gate_size) + int(audit_size):
        cand_size = int(gate_size) + int(audit_size)
    candidates = candidate_indices(
        n_rows,
        cand_size,
        seed=selection_seed,
        excluded_rows=panel_build_rows,
    )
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

    # Sample panel_audit_rows strictly disjoint from gate, audit, and panel_build_rows
    excluded_all = np.unique(
        np.concatenate([panel_build_rows, split["gate_indices"], split["audit_indices"]])
    )
    pa_pool_mask = np.ones(n_rows, dtype=bool)
    pa_pool_mask[excluded_all] = False
    pa_pool = np.flatnonzero(pa_pool_mask).astype(np.int64)
    rng_pa = np.random.default_rng(int(selection_seed) + 99)
    n_pa = min(int(panel_audit_size), len(pa_pool))
    panel_audit_rows = (
        np.sort(rng_pa.choice(pa_pool, size=n_pa, replace=False))
        if n_pa > 0
        else np.empty(0, dtype=np.int64)
    )

    pos_by_row = {int(r): i for i, r in enumerate(candidates.tolist())}
    nonzero_bins = np.digitize(
        features["nonzero_count"], np.quantile(features["nonzero_count"], [0.25, 0.50, 0.75]), right=True
    )
    hub_bins = np.digitize(
        features["hub_fraction"], np.quantile(features["hub_fraction"], [0.25, 0.50, 0.75]), right=True
    )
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
        "schema_version": 2,
        "view_sampler": view_sampler,
        "selection_seed": int(selection_seed),
        "candidate_size": int(len(candidates)),
        "gate_size": int(gate_size),
        "audit_size": int(audit_size),
        "panel_audit_size": int(len(panel_audit_rows)),
        "dataset": fingerprint,
        "panel": {
            "sha256": file_sha256(panel_path),
            "panel_type": panel_type,
            "vocab_size": int(len(panel)),
            "cut_fraction": float(panel_data["cut_fraction"]),
        },
        "panel_build_rows_sha256": panel_build_sha,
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


def materialize_config_manifest(
    base_manifest: Mapping[str, Any],
    *,
    panel_path: Path,
    view_sampler: str,
) -> Dict[str, Any]:
    """Bind a new (panel, view_sampler) pair to the exact same held-out row splits as base_manifest.

    Enables matched-cohort ablation manifests across all four
    (MaxCut / balanced_random) x (weighted50 / uniform) combinations.
    """
    if base_manifest.get("manifest_sha256") != manifest_digest(base_manifest):
        raise ValueError("Base manifest digest mismatch")
    if view_sampler not in {"weighted50", "uniform"}:
        raise ValueError(f"Unsupported view_sampler: {view_sampler!r}")
    panel_data = np.load(panel_path, allow_pickle=False)
    panel = panel_data["panel"].astype(np.int8)
    panel_type = str(panel_data["panel_type"].item()) if "panel_type" in panel_data else "unknown"
    panel_build_rows = (
        np.asarray(panel_data["panel_build_rows"], dtype=np.int64)
        if "panel_build_rows" in panel_data
        else np.empty(0, dtype=np.int64)
    )
    panel_build_sha = (
        str(panel_data["panel_build_rows_sha256"].item())
        if "panel_build_rows_sha256" in panel_data
        else (hashlib.sha256(panel_build_rows.tobytes()).hexdigest() if panel_build_rows.size else "")
    )
    if panel_build_rows.size:
        heldout_rows = np.unique(
            np.concatenate(
                [
                    np.asarray([int(x["row_index"]) for x in base_manifest["gate"]], dtype=np.int64),
                    np.asarray([int(x["row_index"]) for x in base_manifest["audit"]], dtype=np.int64),
                    np.asarray(base_manifest.get("panel_audit_rows", []), dtype=np.int64),
                ]
            )
        )
        overlap = np.intersect1d(panel_build_rows, heldout_rows)
        if overlap.size > 0:
            raise ValueError(
                f"Cannot re-bind manifest: {overlap.size} rows overlap between panel_build_rows and held-out cohorts"
            )
    if base_manifest.get("panel_build_rows_sha256") and panel_build_sha:
        if panel_build_sha != base_manifest["panel_build_rows_sha256"]:
            raise ValueError("Cannot re-bind manifest to a panel built from a different panel_build_rows cohort")
    bound = dict(base_manifest)
    bound.pop("manifest_sha256", None)
    bound["base_manifest_sha256"] = base_manifest["manifest_sha256"]
    bound["view_sampler"] = view_sampler
    bound["panel"] = {
        "sha256": file_sha256(panel_path),
        "panel_type": panel_type,
        "vocab_size": int(len(panel)),
        "cut_fraction": float(panel_data["cut_fraction"]),
    }
    if panel_build_sha:
        bound["panel_build_rows_sha256"] = panel_build_sha
    bound["manifest_sha256"] = manifest_digest(bound)
    return bound


def write_sentinel_cache(
    train_path: Path,
    manifest: Mapping[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    """Materialize gate + audit sentinel rows into a compact Parquet cache with `row_index` column."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    gate_rows = [int(x["row_index"]) for x in manifest["gate"]]
    audit_rows = [int(x["row_index"]) for x in manifest["audit"]]
    all_rows = np.sort(np.unique(np.asarray(gate_rows + audit_rows, dtype=np.int64)))
    records = read_parquet_rows(train_path, all_rows)
    table = pa.table(
        {
            "row_index": pa.array(all_rows.tolist(), type=pa.int64()),
            "genes": pa.array([r["genes"] for r in records]),
            "expressions": pa.array([r["expressions"] for r in records]),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(output_path)
    return {
        "path": str(output_path),
        "num_rows": int(len(all_rows)),
        "gate_rows": len(gate_rows),
        "audit_rows": len(audit_rows),
        "sha256": file_sha256(output_path),
    }


def load_and_validate_manifest(
    path: Path,
    *,
    train_rows: int,
    panel_path: Path,
    view_sampler: str,
    dataset_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_sha256") != manifest_digest(manifest):
        raise ValueError(f"Manifest digest mismatch at {path}")
    if int(manifest["dataset"]["rows"]) != int(train_rows):
        raise ValueError("Manifest row count mismatch")
    if dataset_sha256 and manifest["dataset"].get("sampled_sha256"):
        if manifest["dataset"]["sampled_sha256"] != dataset_sha256:
            raise ValueError("Manifest dataset sampled_sha256 mismatch")
    if manifest["panel"]["sha256"] != file_sha256(panel_path):
        raise ValueError(f"Manifest panel sha256 mismatch: {panel_path}")
    if manifest.get("view_sampler", view_sampler) != view_sampler:
        raise ValueError("Manifest view_sampler mismatch")
    return manifest


def prepare_model_inputs(
    genes: torch.Tensor,
    values: torch.Tensor,
    masked_values: torch.Tensor,
    *,
    cls_token_id: int,
    pad_token_id: int,
    cls_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepend [CLS] token/value and build boolean padding mask."""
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
                inputs_1 = prepare_model_inputs(
                    batch["gene_1"], batch["expr_1"], batch["masked_1"],
                    cls_token_id=cls_token_id, pad_token_id=pad_token_id, cls_value=cls_value,
                )
                inputs_2 = prepare_model_inputs(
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
