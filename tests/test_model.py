"""Unit tests for scModel, scModelCL, FrozenEncoder, and strict checkpoint loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scconcord.model.backbone import FrozenEncoder, ModelConfig, build_hard_encoder, load_encoder, scModel, scModelCL
from scconcord.vocab import GeneVocab


def _tiny_vocab(n_genes: int = 64) -> GeneVocab:
    mapping = {f"G{i}": i for i in range(n_genes)}
    mapping["<pad>"] = n_genes
    mapping["<cls>"] = n_genes + 1
    mapping["<eoc>"] = n_genes + 2
    return GeneVocab.from_dict(mapping)


def test_scmodel_cl_forward_and_frozen_encoder_parity(tmp_path: Path) -> None:
    vocab = _tiny_vocab(64)
    cfg = ModelConfig(embsize=256, nlayers=6, nheads=8, dropout=0.0)
    model = scModelCL(vocab, args=cfg).eval()

    genes = torch.tensor(
        [
            [vocab["<cls>"], 1, 2, 3, vocab["<pad>"]],
            [vocab["<cls>"], 4, 5, vocab["<pad>"], vocab["<pad>"]],
        ],
        dtype=torch.long,
    )
    vals = torch.tensor([[0.0, 2.0, 3.0, 4.0, 0.0], [0.0, 1.5, 2.5, 0.0, 0.0]], dtype=torch.float32)
    mask = genes.eq(vocab["<pad>"])

    with torch.inference_mode():
        out = model(genes, vals, src_key_padding_mask=mask)
    assert out["mlm_output"].shape == (2, 5)
    assert out["mvc_output"].shape == (2, 5)
    assert out["cell_emb"].shape == (2, 256)

    ckpt_path = tmp_path / "model.pt"
    vocab_path = tmp_path / "vocab.json"
    torch.save(model.state_dict(), ckpt_path)
    vocab_path.write_text(json.dumps(vocab.get_stoi()), encoding="utf-8")

    frozen, loaded_vocab, audit = load_encoder(
        ckpt_path, vocab_path, device="cpu", strict_scbenchmark_vocab=False
    )
    assert isinstance(frozen, FrozenEncoder)
    assert loaded_vocab["<pad>"] == vocab["<pad>"]
    assert audit["missing_encoder_keys"] == []

    with torch.inference_mode():
        frozen_emb = frozen(genes, vals, mask)
        bundle = frozen.forward_pooling_bundle(genes, vals, mask)
    assert torch.allclose(frozen_emb, out["cell_emb"], atol=1e-5)
    assert bundle["cls_last"].shape == (2, 256)
    assert bundle["concat_cls_mean"].shape == (2, 512)
    assert torch.allclose(bundle["cls_last"].norm(dim=-1), torch.ones(2), atol=1e-5)


def test_load_encoder_rejects_disallowed_keys(tmp_path: Path) -> None:
    vocab = _tiny_vocab(32)
    model = scModel(vocab, args=ModelConfig(embsize=256, nlayers=6, nheads=8, dropout=0.0))
    sd = model.state_dict()
    sd["unexpected_secret_head.weight"] = torch.zeros(1)
    ckpt_path = tmp_path / "bad.pt"
    vocab_path = tmp_path / "vocab.json"
    torch.save(sd, ckpt_path)
    vocab_path.write_text(json.dumps(vocab.get_stoi()), encoding="utf-8")

    with pytest.raises(ValueError, match="Backbone load failed strict check"):
        load_encoder(ckpt_path, vocab_path, device="cpu", strict_scbenchmark_vocab=False)


def test_load_encoder_requires_opt_in_for_trainer_state_pickle(tmp_path: Path) -> None:
    vocab = _tiny_vocab(32)
    model = scModelCL(vocab, args=ModelConfig(embsize=256, nlayers=6, nheads=8, dropout=0.0))
    trainer_state = {"model": model.state_dict(), "total_iter": 100}
    ckpt_path = tmp_path / "trainer_state.pt"
    vocab_path = tmp_path / "vocab.json"
    torch.save(trainer_state, ckpt_path)
    vocab_path.write_text(json.dumps(vocab.get_stoi()), encoding="utf-8")

    with pytest.raises(ValueError, match="allow_unsafe_pickle=True"):
        load_encoder(ckpt_path, vocab_path, device="cpu", strict_scbenchmark_vocab=False)

    enc, _, audit = load_encoder(
        ckpt_path, vocab_path, device="cpu", strict_scbenchmark_vocab=False, allow_unsafe_pickle=True
    )
    assert isinstance(enc, FrozenEncoder)
    assert audit["checkpoint_format"] == "trainer_state_model"


def test_hard_encoder_checkpoint_matches_direct() -> None:
    vocab = _tiny_vocab(32)
    model = scModelCL(vocab, args=ModelConfig(embsize=256, nlayers=6, nheads=8, dropout=0.0)).eval()
    genes = torch.tensor([[vocab["<cls>"], 1, 2, 3]], dtype=torch.long)
    vals = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=torch.float32)
    mask = genes.eq(vocab["<pad>"])
    enc_plain = build_hard_encoder(model, checkpoint_enabled=False)
    enc_ckpt = build_hard_encoder(model, checkpoint_enabled=True)
    assert torch.allclose(enc_plain(genes, vals, mask), enc_ckpt(genes, vals, mask), atol=1e-6)
