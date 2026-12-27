"""Gene vocabulary, deterministic seeding, masked MSE loss, and file helpers."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
from typing import Any, Dict, Iterable, Mapping, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F


class GeneVocab:
    """Lightweight gene-token vocabulary compatible with SCBenchmark vocab JSONs."""

    def __init__(
        self,
        token_to_idx: Optional[Mapping[str, int]] = None,
        *,
        default_token: Optional[str] = "<pad>",
    ) -> None:
        self.vocab: OrderedDict[str, int] = OrderedDict()
        if token_to_idx is not None:
            for token, idx in sorted(token_to_idx.items(), key=lambda item: int(item[1])):
                self.vocab[str(token)] = int(idx)
        self._default_index: int = -1
        if default_token is not None and default_token in self.vocab:
            self._default_index = self.vocab[default_token]

    def __getitem__(self, token: str) -> int:
        return self.vocab.get(token, self._default_index)

    def __contains__(self, token: str) -> bool:
        return token in self.vocab

    def __len__(self) -> int:
        return len(self.vocab)

    def insert_token(self, token: str, index: int) -> None:
        self.vocab[str(token)] = int(index)

    def set_default_token(self, default_token: str) -> None:
        if default_token not in self.vocab:
            raise ValueError(f"{default_token!r} is not in the vocabulary")
        self._default_index = self.vocab[default_token]

    def get_stoi(self) -> Dict[str, int]:
        return dict(self.vocab)

    def get_itos(self) -> Dict[int, str]:
        return {idx: token for token, idx in self.vocab.items()}

    def items(self) -> Iterable[tuple[str, int]]:
        return self.vocab.items()

    @classmethod
    def from_dict(
        cls,
        token_to_idx: Mapping[str, int],
        *,
        default_token: Optional[str] = "<pad>",
    ) -> "GeneVocab":
        return cls(token_to_idx, default_token=default_token)

    def validate_special_tokens(
        self,
        required_tokens: Iterable[str] = ("<pad>", "<cls>"),
        *,
        require_contiguous: bool = True,
    ) -> None:
        """Verify required special tokens exist and vocabulary indices are unique/contiguous."""
        for token in required_tokens:
            if token not in self.vocab:
                raise ValueError(f"Required special token {token!r} missing from vocabulary")
        indices = list(self.vocab.values())
        if len(indices) != len(set(indices)):
            raise ValueError("Vocabulary contains duplicate token indices")
        if require_contiguous and indices and set(indices) != set(range(len(indices))):
            raise ValueError("Vocabulary indices must be contiguous 0..N-1")

    @classmethod
    def from_file(
        cls,
        file_path: Union[str, Path],
        *,
        default_token: Optional[str] = "<pad>",
        allow_unsafe_pickle: bool = False,
    ) -> "GeneVocab":
        path = Path(file_path)
        if path.suffix == ".json":
            token_to_idx = json.loads(path.read_text(encoding="utf-8"))
            return cls.from_dict(token_to_idx, default_token=default_token)
        if path.suffix == ".pkl":
            if not allow_unsafe_pickle:
                raise ValueError(
                    f"Refusing to unpickle {path} without allow_unsafe_pickle=True; prefer JSON vocab files."
                )
            with path.open("rb") as handle:
                loaded = pickle.load(handle)
            if isinstance(loaded, Mapping):
                return cls.from_dict(loaded, default_token=default_token)
            if hasattr(loaded, "get_stoi"):
                return cls.from_dict(loaded.get_stoi(), default_token=default_token)
            raise ValueError(f"Unsupported pickle vocabulary format at {path}")
        raise ValueError(f"Unsupported vocabulary file extension: {path.suffix}")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNG streams."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Mean squared error over masked token positions."""
    mask_f = mask.float()
    denom = mask_f.sum()
    if denom.item() <= 0:
        return torch.zeros((), dtype=prediction.dtype, device=prediction.device)
    loss = F.mse_loss(prediction * mask_f, target * mask_f, reduction="sum")
    return loss / denom


def step_masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    masked_input: torch.Tensor,
    mask_value: float,
) -> torch.Tensor:
    """Compute masked MSE where masked_input == mask_value."""
    mask = masked_input.eq(float(mask_value))
    if not bool(mask.any().item()):
        return torch.zeros((), dtype=prediction.dtype, device=prediction.device)
    return masked_mse_loss(prediction, target, mask)


def file_sha256(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json_write(path: Union[str, Path], payload: Mapping[str, Any]) -> None:
    """Atomically serialize JSON payload to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, target)


def append_jsonl(path: Union[str, Path], payload: Mapping[str, Any]) -> None:
    """Append one compact JSON record to a JSONL log."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str) + "\n")
