"""scConcord 6-layer Transformer backbone, MLM+MVC decoders, and strict frozen encoder.

Architecture matches the SCBenchmark single-cell Transformer specification:
- Gene embedding: nn.Embedding(vocab_size, 256, padding_idx=pad_id)
- Value encoder:  MLP(1 -> 256 -> 256) with input clamped at max_value=512
- Encoder:        6-layer TransformerEncoder (d_model=256, nhead=8, dim_feedforward=256, dropout=0.15)
- MLM decoder:    3-layer LeakyReLU(0.01) MLP predicting masked token values
- MVC decoder:    gene2query(gene_emb.detach()) dot cell_emb predicting masked values from [CLS]
- Contrastive:    learnable log-temperature logit_scale (init=3.0, exp clamped <= 100.0)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from scconcord.vocab import GeneVocab

POOLING_MODES = ("cls_last", "cls_penult", "mean_vis", "avg_cls_mean", "concat_cls_mean")


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for the scConcord Transformer backbone."""

    embsize: int = 256
    nlayers: int = 6
    nheads: int = 8
    dropout: float = 0.15
    cell_emb_style: str = "cls"
    pad_token: str = "<pad>"
    max_value: float = 512.0


class scModel(nn.Module):
    """Masked single-cell Transformer with MLM and MVC reconstruction heads."""

    def __init__(
        self,
        vocab: Union[GeneVocab, Mapping[str, int]],
        args: Any = None,
    ) -> None:
        super().__init__()
        cfg = args if args is not None else ModelConfig()
        d_model = int(getattr(cfg, "embsize", 256))
        nlayers = int(getattr(cfg, "nlayers", 6))
        nheads = int(getattr(cfg, "nheads", 8))
        dropout = float(getattr(cfg, "dropout", 0.15))
        pad_token = str(getattr(cfg, "pad_token", "<pad>"))

        self.cell_emb_style = str(getattr(cfg, "cell_emb_style", "cls"))
        if self.cell_emb_style not in {"cls", "avg-pool"}:
            raise ValueError(f"Unsupported cell_emb_style: {self.cell_emb_style!r}")
        self.model_type = "Transformer"
        self.max_value = float(getattr(cfg, "max_value", 512.0))
        self.embsize = d_model
        self.dict_size = 256
        ntoken = len(vocab)
        pad_id = int(vocab[pad_token])

        self.embedding = nn.Embedding(ntoken, self.dict_size, padding_idx=pad_id)
        # Retained on scModel for exact state_dict key compatibility with SCBenchmark
        # checkpoints (active Transformer dropout lives inside TransformerEncoderLayer).
        self.layer_norm = nn.LayerNorm(d_model)
        if self.dict_size != d_model:
            self.emb_trans = nn.Linear(self.dict_size, d_model)
        self.value_encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nheads,
            dim_feedforward=d_model,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=nlayers,
            enable_nested_tensor=False,
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(0.01),
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(0.01),
            nn.Linear(d_model, 1),
        )
        self.gene2query = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(0.01),
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(0.01),
            nn.Linear(d_model, d_model),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.embedding.weight)
        for module in (self.value_encoder, self.decoder, self.gene2query):
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0.0)
        nn.init.constant_(self.layer_norm.weight, 1.0)
        nn.init.constant_(self.layer_norm.bias, 0.0)

    def encode_tokens(
        self,
        src: Tensor,
        values: Tensor,
        src_key_padding_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        gene_emb = self.embedding(src)
        if self.dict_size != self.embsize:
            gene_emb = self.emb_trans(gene_emb)
        values_emb = self.value_encoder(torch.clamp(values.unsqueeze(-1), max=self.max_value))
        total_embs = gene_emb + values_emb
        encoding_output = self.encoder(total_embs, src_key_padding_mask=src_key_padding_mask)
        return gene_emb, encoding_output

    def encode_cell(
        self,
        src: Tensor,
        values: Tensor,
        src_key_padding_mask: Tensor,
    ) -> Tensor:
        _, encoding_output = self.encode_tokens(src, values, src_key_padding_mask)
        if self.cell_emb_style == "cls":
            return encoding_output[:, 0, :]
        return torch.mean(encoding_output, dim=1)

    def forward(
        self,
        src: Tensor,
        values: Tensor,
        src_key_padding_mask: Tensor,
    ) -> dict[str, Tensor]:
        gene_emb, encoding_output = self.encode_tokens(src, values, src_key_padding_mask)
        mlm_output = self.decoder(encoding_output).squeeze(2)
        if self.cell_emb_style == "cls":
            cell_emb = encoding_output[:, 0, :]
        else:
            cell_emb = torch.mean(encoding_output, dim=1)
        mvc_output = torch.bmm(
            self.gene2query(gene_emb.detach()),
            cell_emb.unsqueeze(2),
        ).squeeze(2)
        return {
            "mlm_output": mlm_output,
            "mvc_output": mvc_output,
            "cell_emb": cell_emb,
        }


class scModelCL(scModel):
    """scConcord training model adding learnable contrastive temperature."""

    def __init__(
        self,
        vocab: Union[GeneVocab, Mapping[str, int]],
        args: Any = None,
    ) -> None:
        super().__init__(vocab, args)
        # Learnable log-temperature: init=3.0 -> exp(3.0) ~= 20.1 (tau ~= 0.05),
        # clamped at exp <= 100.0 (tau >= 0.01) inside InfoNCE.
        self.logit_scale = nn.Parameter(torch.tensor(3.0))
        # Retained for checkpoint key compatibility with historical checkpoints.
        self.log_var_mlm = nn.Parameter(torch.zeros(1))
        self.log_var_cl = nn.Parameter(torch.zeros(1))


def build_hard_encoder(
    model: scModel,
    *,
    checkpoint_enabled: bool = True,
) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
    """Encode fixed-identity value-derangement negatives with optional gradient checkpointing."""

    def _forward_cell(genes: Tensor, values: Tensor, pad_mask: Tensor) -> Tensor:
        return model.encode_cell(genes, values, pad_mask)

    if not checkpoint_enabled:
        return _forward_cell

    def _checkpointed(genes: Tensor, values: Tensor, pad_mask: Tensor) -> Tensor:
        return torch_checkpoint(_forward_cell, genes, values, pad_mask, use_reentrant=False)

    return _checkpointed


class FrozenEncoder(nn.Module):
    """Strict encoder-only view of scModel for frozen downstream evaluation & GRN QK extraction."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        *,
        d_model: int = 256,
        nheads: int = 8,
        nlayers: int = 6,
        dropout: float = 0.15,
        max_value: float = 512.0,
    ) -> None:
        super().__init__()
        self.max_value = float(max_value)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.value_encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nheads,
            dim_feedforward=d_model,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=nlayers,
            enable_nested_tensor=False,
        )

    def forward(self, genes: Tensor, values: Tensor, mask: Tensor) -> Tensor:
        encoded = self.embedding(genes) + self.value_encoder(
            values.unsqueeze(-1).clamp(max=self.max_value)
        )
        return self.encoder(encoded, src_key_padding_mask=mask)[:, 0, :]

    def forward_pooling_bundle(
        self,
        genes: Tensor,
        values: Tensor,
        mask: Tensor,
    ) -> dict[str, Tensor]:
        """Single forward pass extracting all five L2-normalized pooling readouts in FP32."""
        captured: dict[str, Tensor] = {}
        n_layers = len(self.encoder.layers)

        def _hook_penult(_mod: nn.Module, _inp: Any, out: Tensor) -> None:
            captured["penult"] = out

        def _hook_last(_mod: nn.Module, _inp: Any, out: Tensor) -> None:
            captured["last"] = out

        h_penult = self.encoder.layers[max(n_layers - 2, 0)].register_forward_hook(_hook_penult)
        h_last = self.encoder.layers[n_layers - 1].register_forward_hook(_hook_last)
        try:
            encoded = self.embedding(genes) + self.value_encoder(
                values.unsqueeze(-1).clamp(max=self.max_value)
            )
            _ = self.encoder(encoded, src_key_padding_mask=mask)
        finally:
            h_penult.remove()
            h_last.remove()

        h_prev = captured["penult"].float()
        h_final = captured["last"].float()
        cls_last = F.normalize(h_final[:, 0, :], p=2, dim=-1, eps=1e-6)
        cls_penult = F.normalize(h_prev[:, 0, :], p=2, dim=-1, eps=1e-6)

        vis_mask = (~mask[:, 1:]).unsqueeze(-1).float()
        vis_count = vis_mask.sum(dim=1).clamp(min=1.0)
        mean_raw = (h_final[:, 1:, :] * vis_mask).sum(dim=1) / vis_count
        mean_vis = F.normalize(mean_raw, p=2, dim=-1, eps=1e-6)

        avg_cls_mean = F.normalize(0.5 * (cls_last + mean_vis), p=2, dim=-1, eps=1e-6)
        concat_cls_mean = F.normalize(
            torch.cat([cls_last, mean_vis], dim=-1), p=2, dim=-1, eps=1e-6
        )
        return {
            "cls_last": cls_last,
            "cls_penult": cls_penult,
            "mean_vis": mean_vis,
            "avg_cls_mean": avg_cls_mean,
            "concat_cls_mean": concat_cls_mean,
        }


def _extract_model_state_dict(
    path: Union[str, Path],
    *,
    allow_unsafe_pickle: bool = False,
) -> tuple[dict[str, Tensor], str]:
    """Load plain model state_dict safely (weights_only=True) or trainer-state with opt-in."""
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and raw and all(isinstance(v, Tensor) for v in raw.values()):
            return raw, "plain_state_dict"
    except Exception as safe_err:
        if not allow_unsafe_pickle:
            raise ValueError(
                f"Safe tensor-only load failed for {path}. If loading a trusted full trainer-state "
                f"checkpoint containing Python/NumPy RNG metadata, pass allow_unsafe_pickle=True."
            ) from safe_err
    if not allow_unsafe_pickle:
        raise ValueError(
            f"Unsupported safe checkpoint format at {path}; pass allow_unsafe_pickle=True for trusted trainer-state files."
        )
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and isinstance(raw.get("model"), dict):
        sd = raw["model"]
        if sd and all(isinstance(v, Tensor) for v in sd.values()):
            return sd, "trainer_state_model"
    if isinstance(raw, dict) and raw and all(isinstance(v, Tensor) for v in raw.values()):
        return raw, "plain_state_dict_fallback"
    raise ValueError(f"Unsupported checkpoint payload format at {path}")


def _is_allowed_unused_key(key: str) -> bool:
    static_allowed = {
        "layer_norm.weight",
        "layer_norm.bias",
        "logit_scale",
        "logit_bias",
        "log_var_mlm",
        "log_var_cl",
    }
    if key in static_allowed:
        return True
    for head in ("decoder", "gene2query"):
        for layer_idx in (0, 2, 4):
            for kind in ("weight", "bias"):
                if key == f"{head}.{layer_idx}.{kind}":
                    return True
    if key.startswith("proj.") or key.startswith("ema_"):
        return True
    return False


def load_encoder(
    checkpoint_path: Union[str, Path],
    vocab_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    *,
    strict_scbenchmark_vocab: bool = True,
    allow_unsafe_pickle: bool = False,
) -> tuple[FrozenEncoder, dict[str, int], dict[str, Any]]:
    """Strictly load backbone weights into FrozenEncoder, discarding decoders and auxiliary heads."""
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    if strict_scbenchmark_vocab and (
        len(vocab) != 60697
        or set(vocab.values()) != set(range(60697))
        or [vocab.get(k) for k in ("<pad>", "<cls>", "<eoc>")] != [60694, 60695, 60696]
    ):
        raise ValueError("Vocabulary does not match the 60,697-token SCBenchmark vocabulary")

    state, source_kind = _extract_model_state_dict(
        checkpoint_path, allow_unsafe_pickle=allow_unsafe_pickle
    )
    state = {k.removeprefix("module."): v for k, v in state.items()}

    model = FrozenEncoder(len(vocab), int(vocab["<pad>"]))
    missing, unexpected = model.load_state_dict(state, strict=False)
    disallowed = [k for k in unexpected if not _is_allowed_unused_key(k)]
    if missing or disallowed:
        raise ValueError(
            f"Backbone load failed strict check: missing={missing}, disallowed_unexpected={disallowed}"
        )

    model.requires_grad_(False).eval().to(device)
    audit = {
        "checkpoint_format": source_kind,
        "missing_encoder_keys": [],
        "ignored_unused_keys": sorted(unexpected),
        "architecture": "transformer_6L_256D_8H",
        "max_value_clamp": 512,
        "vocab_size": len(vocab),
    }
    return model, vocab, audit
