"""Deterministic complementary-view collator, Sattolo value derangements, and InfoNCE loss."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, Iterator, Mapping, Sequence, TypeVar

import numpy as np
import torch
from torch.utils.data import BatchSampler, Dataset, Sampler


T = TypeVar("T")
U = TypeVar("U")


def stable_seed(*components: Any) -> int:
    """Deterministic 64-bit integer seed derived via BLAKE2b."""
    digest = hashlib.blake2b(digest_size=8)
    for component in components:
        if isinstance(component, (list, tuple, np.ndarray)):
            value = np.asarray(component).tobytes()
        else:
            value = str(component).encode("utf-8")
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)
    return int.from_bytes(digest.digest(), "little")


def sample_view(
    genes: np.ndarray,
    values: np.ndarray,
    max_length: int,
    sampler: str,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Select one positive view deterministically without replacement.

    Under ``weighted50``, a deterministic 50/50 Bernoulli draw selects between
    uniform sampling and shifted expression-weighted sampling
    ``value - min(value) + 1e-5`` without replacement.
    """
    genes = np.asarray(genes, dtype=np.int64)
    values = np.asarray(values, dtype=np.float32)
    if genes.shape != values.shape or genes.ndim != 1:
        raise ValueError("genes and values must be equal-length 1D vectors")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if sampler not in {"uniform", "weighted50"}:
        raise ValueError(f"Unsupported sampler: {sampler!r}")
    if len(genes) <= max_length:
        return genes.copy(), values.copy(), {
            "branch": "all",
            "source_size": int(len(genes)),
            "selected_size": int(len(genes)),
        }

    rng = np.random.default_rng(int(seed))
    branch = "uniform"
    probabilities = None
    if sampler == "weighted50" and float(rng.random()) < 0.5:
        branch = "weighted"
        finite_values = np.where(np.isfinite(values), values, 0.0).astype(np.float64)
        weights = finite_values - float(finite_values.min()) + 1e-5
        total = float(weights.sum())
        if np.isfinite(total) and total > 0.0:
            probabilities = weights / total
        else:
            branch = "uniform"
    selected = rng.choice(len(genes), size=int(max_length), replace=False, p=probabilities)
    return genes[selected].copy(), values[selected].copy(), {
        "branch": branch,
        "source_size": int(len(genes)),
        "selected_size": int(max_length),
    }


class DeterministicEpochSampler(Sampler[int]):
    """Epoch-addressable shuffle order that resumes without replaying old epochs."""

    def __init__(self, num_samples: int, *, seed: int) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(stable_seed(self.seed, "epoch", self.epoch))
        return iter(torch.randperm(self.num_samples, generator=generator).tolist())

    def __len__(self) -> int:
        return self.num_samples


class DeterministicBlockSampler(Sampler[int]):
    """Replayable shuffle keeping Parquet shard blocks contiguous for sequential I/O."""

    def __init__(
        self,
        raw_indices: Sequence[int] | np.ndarray,
        *,
        block_offsets: Sequence[int],
        seed: int,
    ) -> None:
        self.raw_indices = np.asarray(raw_indices, dtype=np.int64)
        offsets = np.asarray(block_offsets, dtype=np.int64)
        if self.raw_indices.ndim != 1 or not len(self.raw_indices):
            raise ValueError("raw_indices must be a non-empty vector")
        if offsets.ndim != 1 or len(offsets) < 2 or offsets[0] != 0:
            raise ValueError("block_offsets must start at zero")
        if np.any(np.diff(offsets) <= 0):
            raise ValueError("block_offsets must be strictly increasing")
        if self.raw_indices.min() < 0 or self.raw_indices.max() >= offsets[-1]:
            raise ValueError("raw index falls outside block offsets")
        if len(np.unique(self.raw_indices)) != len(self.raw_indices):
            raise ValueError("raw_indices must be unique")
        self.block_offsets = tuple(int(v) for v in offsets.tolist())
        self.seed = int(seed)
        self.epoch = 0
        block_ids = np.searchsorted(offsets[1:], self.raw_indices, side="right")
        self.positions_by_block = tuple(
            np.flatnonzero(block_ids == block).astype(np.int64)
            for block in range(len(offsets) - 1)
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        block_generator = torch.Generator()
        block_generator.manual_seed(stable_seed(self.seed, "block-order", self.epoch))
        block_order = torch.randperm(len(self.positions_by_block), generator=block_generator).tolist()
        for block in block_order:
            positions = self.positions_by_block[block]
            if not len(positions):
                continue
            row_generator = torch.Generator()
            row_generator.manual_seed(stable_seed(self.seed, "block-rows", self.epoch, block))
            permutation = torch.randperm(len(positions), generator=row_generator).tolist()
            for offset in permutation:
                yield int(positions[offset])

    def __len__(self) -> int:
        return int(len(self.raw_indices))


class CursorBatchSampler(Sampler[list[int]]):
    """Wraps a BatchSampler to support exact mid-epoch resume from a batch cursor."""

    def __init__(self, base_sampler: BatchSampler) -> None:
        self.base_sampler = base_sampler
        self.start_batch = 0

    @property
    def full_length(self) -> int:
        return len(self.base_sampler)

    def set_start_batch(self, start_batch: int) -> None:
        if start_batch < 0 or start_batch > self.full_length:
            raise ValueError(f"Invalid start_batch={start_batch} for length {self.full_length}")
        self.start_batch = int(start_batch)

    def __iter__(self) -> Iterator[list[int]]:
        for idx, batch in enumerate(self.base_sampler):
            if idx < self.start_batch:
                continue
            yield batch

    def __len__(self) -> int:
        return max(self.full_length - self.start_batch, 0)


class ParquetBlockRawDataset:
    """Stream one Parquet shard at a time (or a single Parquet file if unsharded).

    Picklable across multiprocessing ``spawn`` workers (no module references on self).
    """

    def __init__(self, data_path: str | Path) -> None:
        import pyarrow.parquet as pq

        self.data_path = Path(data_path)
        split_dir = Path(str(self.data_path).replace(".parquet", "_split"))
        pattern = re.compile(r"combined_data_(\d+)\.parquet$")
        numbered: list[tuple[int, Path]] = []
        if split_dir.is_dir():
            for path in split_dir.glob("combined_data_*.parquet"):
                match = pattern.search(path.name)
                if match:
                    numbered.append((int(match.group(1)), path))
        numbered.sort()

        if numbered:
            if [num for num, _ in numbered] != list(range(len(numbered))):
                raise ValueError("Parquet split numbering is not contiguous")
            self.block_paths = tuple(path for _, path in numbered)
        elif self.data_path.is_file():
            self.block_paths = (self.data_path,)
        else:
            raise FileNotFoundError(
                f"Neither Parquet file {self.data_path} nor split dir {split_dir} found"
            )

        self.block_rows = tuple(
            int(pq.ParquetFile(path).metadata.num_rows) for path in self.block_paths
        )
        offsets = np.concatenate([np.asarray([0], dtype=np.int64), np.cumsum(self.block_rows)])
        self.block_offsets = tuple(int(v) for v in offsets.tolist())
        if len(self.block_paths) > 1 and self.data_path.is_file():
            expected = int(pq.ParquetFile(self.data_path).metadata.num_rows)
            if expected != self.block_offsets[-1]:
                raise ValueError(f"Split rows {self.block_offsets[-1]} != source rows {expected}")

        self._loaded_block = -1
        self._table = None
        self._genes = None
        self._expressions = None

    def __getstate__(self) -> dict[str, Any]:
        return {
            "data_path": self.data_path,
            "block_paths": self.block_paths,
            "block_rows": self.block_rows,
            "block_offsets": self.block_offsets,
        }

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        self.data_path = state["data_path"]
        self.block_paths = state["block_paths"]
        self.block_rows = state["block_rows"]
        self.block_offsets = state["block_offsets"]
        self._loaded_block = -1
        self._table = None
        self._genes = None
        self._expressions = None

    def __len__(self) -> int:
        return self.block_offsets[-1]

    def _load_block(self, block: int) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        self._genes = None
        self._expressions = None
        self._table = None
        gc.collect()
        pa.default_memory_pool().release_unused()
        start = time.time()
        parquet = pq.ParquetFile(self.block_paths[block], memory_map=True)
        table = parquet.read(columns=["genes", "expressions"], use_threads=False)
        if table.num_rows != self.block_rows[block]:
            raise RuntimeError("Loaded Parquet block has unexpected row count")
        self._table = table
        self._genes = table["genes"]
        self._expressions = table["expressions"]
        self._loaded_block = int(block)
        print(
            f"[parquet-block] block={block} rows={table.num_rows} "
            f"nbytes={table.nbytes} elapsed={time.time() - start:.1f}s",
            flush=True,
        )

    def _get_cell(self, index: int) -> tuple[list[Any], list[Any]]:
        row_index = int(index)
        if row_index < 0 or row_index >= len(self):
            raise IndexError(row_index)
        block = int(np.searchsorted(self.block_offsets[1:], row_index, side="right"))
        if block != self._loaded_block:
            self._load_block(block)
        local = row_index - self.block_offsets[block]
        return self._genes[local].as_py(), self._expressions[local].as_py()


class SparseParquetRawDataset:
    """Expose materialized sentinel rows indexed by their original global row IDs."""

    def __init__(self, cache_path: str | Path, *, total_rows: int) -> None:
        import pyarrow.parquet as pq

        self.cache_path = Path(cache_path)
        table = pq.read_table(
            self.cache_path,
            columns=["row_index", "genes", "expressions"],
            memory_map=True,
            pre_buffer=False,
            use_threads=False,
        )
        row_indices = np.asarray(table["row_index"].to_numpy(), dtype=np.int64)
        if len(np.unique(row_indices)) != len(row_indices):
            raise ValueError("Sparse cache contains duplicate row IDs")
        if len(row_indices) and (row_indices.min() < 0 or row_indices.max() >= int(total_rows)):
            raise ValueError("Sparse cache row lies outside source dataset")
        self.total_rows = int(total_rows)
        self._position = {int(rid): pos for pos, rid in enumerate(row_indices.tolist())}
        self._table = table
        self._genes = table["genes"]
        self._expressions = table["expressions"]

    def __len__(self) -> int:
        return self.total_rows

    def _get_cell(self, index: int) -> tuple[list[Any], list[Any]]:
        row_index = int(index)
        if row_index not in self._position:
            raise KeyError(f"Row {row_index} was not materialized in sparse cache")
        pos = self._position[row_index]
        return self._genes[pos].as_py(), self._expressions[pos].as_py()


class IndexedRawDataset(Dataset):
    """Wrap raw cell storage with deterministic outer truncation and row-ID exposure."""

    def __init__(
        self,
        raw_dataset: Any,
        *,
        min_cell_size: int = 50,
        dataset_maxseq: int = 8192,
        seed: int = 42,
    ) -> None:
        self.raw_dataset = raw_dataset
        self.min_cell_size = int(min_cell_size)
        self.dataset_maxseq = int(dataset_maxseq)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.raw_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row_index = int(index)
        genes, expressions = self.raw_dataset._get_cell(row_index)
        genes_arr = np.asarray(genes, dtype=np.int64)
        expr_arr = np.asarray(expressions, dtype=np.float32)
        if genes_arr.shape != expr_arr.shape:
            raise ValueError("genes and expressions have unequal shape")
        if len(genes_arr) < self.min_cell_size:
            return {
                "row_index": row_index,
                "genes": np.empty(0, dtype=np.int64),
                "exprs": np.empty(0, dtype=np.float32),
                "valid": 0,
            }
        if len(genes_arr) > self.dataset_maxseq:
            genes_arr, expr_arr, _ = sample_view(
                genes_arr,
                expr_arr,
                self.dataset_maxseq,
                "uniform",
                seed=stable_seed(self.seed, "outer", row_index),
            )
        return {
            "row_index": row_index,
            "genes": genes_arr,
            "exprs": expr_arr,
            "valid": 1,
        }


class DeterministicPairCollator:
    """Stateless batch-shared panel flip, complementary-view sampling, and independent masking."""

    def __init__(
        self,
        *,
        vocab_size: int,
        max_seq_len: int,
        mask_ratio: float,
        mask_value: float,
        pad_token_id: int,
        pad_value: float,
        panel: np.ndarray,
        perturb_rate: float = 0.05,
        view_sampler: str = "weighted50",
        seed: int = 42,
    ) -> None:
        panel_arr = np.asarray(panel, dtype=np.int8)
        if panel_arr.shape != (int(vocab_size),):
            raise ValueError("panel shape does not match vocabulary size")
        if view_sampler not in {"uniform", "weighted50"}:
            raise ValueError(f"Invalid view_sampler: {view_sampler!r}")
        self.vocab_size = int(vocab_size)
        self.max_seq_len = int(max_seq_len)
        self.mask_ratio = float(mask_ratio)
        self.mask_value = float(mask_value)
        self.pad_token_id = int(pad_token_id)
        self.pad_value = float(pad_value)
        self.panel = panel_arr.copy()
        self.perturb_rate = float(perturb_rate)
        self.view_sampler = view_sampler
        self.seed = int(seed)

    def reset(self) -> None:
        """Compatibility hook; this collator has no mutable RNG state."""

    def _masked(self, values: np.ndarray, size: int, *, seed: int) -> np.ndarray:
        output = values.copy()
        if size and self.mask_ratio > 0.0:
            rng = np.random.default_rng(seed)
            output[:size][rng.random(size) < self.mask_ratio] = self.mask_value
        return output

    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
        if not batch:
            raise ValueError("Cannot collate an empty batch")
        row_ids = [int(item["row_index"]) for item in batch]
        panel_seed = stable_seed(self.seed, "panel", sorted(row_ids))
        panel_rng = np.random.default_rng(panel_seed)
        panel_mask = self.panel.astype(bool).copy()
        panel_mask[panel_rng.random(self.vocab_size) < self.perturb_rate] ^= True
        panel_digest = hashlib.blake2b(panel_mask.tobytes(), digest_size=8).hexdigest()

        batch_size = len(batch)
        gene_1 = np.full((batch_size, self.max_seq_len), self.pad_token_id, dtype=np.int64)
        gene_2 = gene_1.copy()
        expr_1 = np.full((batch_size, self.max_seq_len), self.pad_value, dtype=np.float32)
        expr_2 = expr_1.copy()
        valid = np.zeros(batch_size, dtype=np.int64)
        view1_sizes: list[int] = []
        view2_sizes: list[int] = []
        count_balances: list[float] = []
        mass_balances: list[float] = []
        branches = {"uniform": 0, "weighted": 0, "all": 0}

        for row, item in enumerate(batch):
            if int(item.get("valid", 1)) == 0:
                continue
            genes = np.asarray(item["genes"], dtype=np.int64)
            expressions = np.asarray(item["exprs"], dtype=np.float32)
            in_range = (genes >= 0) & (genes < self.vocab_size) & np.isfinite(expressions)
            genes = genes[in_range]
            expressions = expressions[in_range]
            side = panel_mask[genes]
            split = []
            for view, select in ((1, side), (2, ~side)):
                v_genes, v_vals, metadata = sample_view(
                    genes[select],
                    expressions[select],
                    self.max_seq_len,
                    self.view_sampler,
                    seed=stable_seed(self.seed, "sample", int(item["row_index"]), view, panel_digest),
                )
                branches[metadata["branch"]] += 1
                split.append((v_genes, v_vals))
            (v1_genes, v1_values), (v2_genes, v2_values) = split
            if not len(v1_genes) or not len(v2_genes):
                continue
            n1, n2 = len(v1_genes), len(v2_genes)
            gene_1[row, :n1] = v1_genes
            expr_1[row, :n1] = v1_values
            gene_2[row, :n2] = v2_genes
            expr_2[row, :n2] = v2_values
            valid[row] = 1
            view1_sizes.append(n1)
            view2_sizes.append(n2)
            count_balances.append(abs(n1 - n2) / max(n1 + n2, 1))
            mass1 = float(np.abs(v1_values).sum())
            mass2 = float(np.abs(v2_values).sum())
            mass_balances.append(abs(mass1 - mass2) / max(mass1 + mass2, 1e-12))

        masked_1 = expr_1.copy()
        masked_2 = expr_2.copy()
        for row, item in enumerate(batch):
            if not valid[row]:
                continue
            n1 = int(np.count_nonzero(gene_1[row] != self.pad_token_id))
            n2 = int(np.count_nonzero(gene_2[row] != self.pad_token_id))
            masked_1[row] = self._masked(
                masked_1[row], n1,
                seed=stable_seed(self.seed, "mask", int(item["row_index"]), 1, panel_digest),
            )
            masked_2[row] = self._masked(
                masked_2[row], n2,
                seed=stable_seed(self.seed, "mask", int(item["row_index"]), 2, panel_digest),
            )

        branch_total = max(sum(branches.values()), 1)
        return {
            "gene_1": torch.from_numpy(gene_1),
            "expr_1": torch.from_numpy(expr_1),
            "masked_1": torch.from_numpy(masked_1),
            "gene_2": torch.from_numpy(gene_2),
            "expr_2": torch.from_numpy(expr_2),
            "masked_2": torch.from_numpy(masked_2),
            "valid": torch.from_numpy(valid),
            "row_index": torch.tensor(row_ids, dtype=torch.int64),
            "_v1_avg": torch.tensor(float(np.mean(view1_sizes)) if view1_sizes else 0.0),
            "_v2_avg": torch.tensor(float(np.mean(view2_sizes)) if view2_sizes else 0.0),
            "_view_count_balance": torch.tensor(float(np.mean(count_balances)) if count_balances else 0.0),
            "_view_mass_balance": torch.tensor(float(np.mean(mass_balances)) if mass_balances else 0.0),
            "_weighted_branch_rate": torch.tensor(branches["weighted"] / branch_total),
            "_uniform_branch_rate": torch.tensor(branches["uniform"] / branch_total),
        }


@dataclass
class HardNegativeBatch:
    """K fixed-identity Sattolo value-derangement negatives per view."""

    genes: torch.Tensor
    values: torch.Tensor
    masked_values: torch.Tensor
    valid_rows: torch.Tensor
    diagnostics: dict[str, float | int]


def _sattolo_derangement(length: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random cyclic permutation (guaranteed zero fixed points for length >= 2)."""
    permutation = np.arange(length, dtype=np.int64)
    for index in range(length - 1, 0, -1):
        other = int(rng.integers(0, index))
        permutation[index], permutation[other] = permutation[other], permutation[index]
    return permutation


def build_value_derangements(
    genes: torch.Tensor,
    values: torch.Tensor,
    masked_values: torch.Tensor,
    *,
    pad_token_id: int,
    mask_value: float,
    k: int,
    seed: int,
    compute_diagnostics: bool = True,
) -> HardNegativeBatch:
    """Build K fixed-identity negatives by deranging visible (unmasked, non-pad) expression values."""
    if genes.shape != values.shape or genes.shape != masked_values.shape:
        raise ValueError("gene/value/masked tensors must have equal shape")
    if genes.ndim != 2 or k <= 0:
        raise ValueError("Expected [B, L] inputs and positive k")

    batch_size, length = genes.shape
    hard_genes = genes[:, None, :].expand(batch_size, k, length).clone()
    hard_values = values[:, None, :].expand(batch_size, k, length).clone()
    hard_masked = masked_values[:, None, :].expand(batch_size, k, length).clone()
    fixed_positions = 0
    permuted_positions = 0
    changed_values = 0
    duplicate_copies = 0
    valid_rows = torch.zeros(batch_size, dtype=torch.bool, device=genes.device)

    for row in range(batch_size):
        visible = genes[row].ne(int(pad_token_id)) & masked_values[row].ne(float(mask_value))
        positions = torch.nonzero(visible, as_tuple=False).flatten()
        count = int(positions.numel())
        signatures: set[tuple[int, ...]] = set()
        if count < 2:
            duplicate_copies += max(k - 1, 0)
            continue
        valid_rows[row] = True
        perms_row = []
        for copy in range(k):
            permutation = None
            for attempt in range(32):
                rng = np.random.default_rng(stable_seed(seed, "hard", row, copy, attempt))
                candidate = _sattolo_derangement(count, rng)
                signature = tuple(int(item) for item in candidate)
                if signature not in signatures or count <= 3:
                    permutation = candidate
                    signatures.add(signature)
                    break
            assert permutation is not None
            perms_row.append(permutation)
            if compute_diagnostics:
                fixed_positions += int(np.count_nonzero(permutation == np.arange(count)))
                permuted_positions += count
        perm_tensor = torch.as_tensor(np.stack(perms_row, axis=0), dtype=torch.long, device=positions.device)
        src_pos = positions[perm_tensor]  # [k, count]
        hard_values[row, :, positions] = values[row, src_pos]
        hard_masked[row, :, positions] = masked_values[row, src_pos]
        if compute_diagnostics:
            changed_values += int(
                hard_masked[row, :, positions].ne(masked_values[row, positions][None, :]).sum().item()
            )
            duplicate_copies += k - len(signatures)

    denominator = max(permuted_positions, 1)
    diagnostics: dict[str, float | int] = {"k": int(k)}
    if compute_diagnostics:
        diagnostics.update(
            {
                "actual_changed_fraction": changed_values / denominator,
                "position_fixed_fraction": fixed_positions / denominator,
                "duplicate_copy_fraction": duplicate_copies / max(batch_size * k, 1),
            }
        )
    return HardNegativeBatch(
        genes=hard_genes,
        values=hard_values,
        masked_values=hard_masked,
        valid_rows=valid_rows,
        diagnostics=diagnostics,
    )


def maybe_build_and_encode_hard_negatives(
    beta: float,
    build_fn: Callable[[], T],
    encode_fn: Callable[[T], U],
) -> U | None:
    """Skip hard-negative construction and encoding entirely when beta <= 0."""
    if float(beta) <= 0.0:
        return None
    return encode_fn(build_fn())


def maybe_reset_amp_scale(
    scaler: Any,
    *,
    beta: float,
    already_reset: bool,
    target_scale: float,
) -> bool:
    """Reset FP16 AMP scale once when delayed K-hard contrastive branch activates."""
    if already_reset or float(beta) <= 0.0:
        return bool(already_reset)
    if not np.isfinite(float(target_scale)) or float(target_scale) <= 0.0:
        raise ValueError("target_scale must be finite and positive")
    if hasattr(scaler, "is_enabled") and not scaler.is_enabled():
        return True
    if getattr(scaler, "_scale", None) is None and hasattr(scaler, "_init_scale"):
        scaler._init_scale = float(target_scale)
    else:
        scaler.update(new_scale=float(target_scale))
    return True


def infonce_with_hard_negatives(
    z1: torch.Tensor,
    z2: torch.Tensor,
    logit_scale: torch.Tensor,
    *,
    hard_z1: torch.Tensor | None = None,
    hard_z2: torch.Tensor | None = None,
    hard_valid1: torch.Tensor | None = None,
    hard_valid2: torch.Tensor | None = None,
    use_same_view_negatives: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Symmetric InfoNCE with optional same-view negatives and K fixed-identity negatives."""
    if z1.shape != z2.shape or z1.ndim != 2:
        raise ValueError("z1 and z2 must have equal [B, D] shape")
    batch_size = z1.size(0)
    scale = logit_scale.exp().clamp(max=100.0)
    sim_12 = (z1 @ z2.T) * scale
    sim_21 = sim_12.T
    diagonal = torch.arange(batch_size, device=z1.device)
    terms_12 = [sim_12]
    terms_21 = [sim_21]
    if use_same_view_negatives:
        eye = torch.eye(batch_size, dtype=torch.bool, device=z1.device)
        terms_12.append(((z1 @ z1.T) * scale).masked_fill(eye, -torch.inf))
        terms_21.append(((z2 @ z2.T) * scale).masked_fill(eye, -torch.inf))

    hard_12 = None
    hard_21 = None
    if hard_z2 is not None:
        if hard_z2.ndim != 3 or hard_z2.size(0) != batch_size or hard_z2.size(2) != z1.size(1):
            raise ValueError("hard_z2 must have [B, K, D] shape")
        hard_12 = torch.einsum("bd,bkd->bk", z1, hard_z2) * scale
        if hard_valid2 is not None:
            if hard_valid2.shape != (batch_size,):
                raise ValueError("hard_valid2 must have [B] shape")
            hard_12 = hard_12.masked_fill(
                ~hard_valid2.to(device=z1.device, dtype=torch.bool)[:, None], -torch.inf
            )
        terms_12.append(hard_12)
    if hard_z1 is not None:
        if hard_z1.ndim != 3 or hard_z1.size(0) != batch_size or hard_z1.size(2) != z2.size(1):
            raise ValueError("hard_z1 must have [B, K, D] shape")
        hard_21 = torch.einsum("bd,bkd->bk", z2, hard_z1) * scale
        if hard_valid1 is not None:
            if hard_valid1.shape != (batch_size,):
                raise ValueError("hard_valid1 must have [B] shape")
            hard_21 = hard_21.masked_fill(
                ~hard_valid1.to(device=z2.device, dtype=torch.bool)[:, None], -torch.inf
            )
        terms_21.append(hard_21)

    all_12 = torch.cat(terms_12, dim=-1)
    all_21 = torch.cat(terms_21, dim=-1)
    denom_12 = torch.logsumexp(all_12, dim=-1)
    denom_21 = torch.logsumexp(all_21, dim=-1)
    positive_12 = sim_12[diagonal, diagonal]
    positive_21 = sim_21[diagonal, diagonal]
    loss = 0.5 * (-(positive_12 - denom_12).mean() - (positive_21 - denom_21).mean())

    hard_scores = [
        score[torch.isfinite(score)]
        for score in (hard_12, hard_21)
        if score is not None and torch.isfinite(score).any()
    ]
    if hard_scores:
        sim_hard = torch.cat([score.reshape(-1) for score in hard_scores]).mean()
        masses = []
        if hard_12 is not None:
            masses.append(torch.exp(torch.logsumexp(hard_12, -1) - denom_12).mean())
        if hard_21 is not None:
            masses.append(torch.exp(torch.logsumexp(hard_21, -1) - denom_21).mean())
        hard_mass = torch.stack(masses).mean()
    else:
        sim_hard = torch.zeros((), device=z1.device)
        hard_mass = torch.zeros((), device=z1.device)
    sim_pos = 0.5 * (positive_12.mean() + positive_21.mean()) / scale
    sim_hard_unscaled = sim_hard / scale
    diagnostics = {
        "sim_pos": float(sim_pos.detach().float().item()),
        "sim_hard": float(sim_hard_unscaled.detach().float().item()),
        "sim_gap": float((sim_pos - sim_hard_unscaled).detach().float().item()),
        "hard_denominator_mass": float(hard_mass.detach().float().item()),
    }
    return loss, diagnostics
