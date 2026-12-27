#!/usr/bin/env python3
"""Run unseen expression-value perturbation diagnostics (Table 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scconcord.eval.perturb import eval_unseen_perturbations
from scconcord.model.backbone import load_encoder


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--vocab-path", type=Path, required=True)
    p.add_argument("--sentinel-manifest", type=Path, required=True)
    p.add_argument("--sentinel-cache", type=Path, required=True)
    p.add_argument("--panel-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-cells", type=int, default=1024)
    p.add_argument("--k-pool", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    model, vocab, _ = load_encoder(args.checkpoint, args.vocab_path, device=device)
    res = eval_unseen_perturbations(
        model=model,
        vocab=vocab,
        manifest_path=args.sentinel_manifest,
        sentinel_cache_path=args.sentinel_cache,
        panel_path=args.panel_path,
        out_path=args.output,
        device=device,
        n_cells=args.n_cells,
        k_pool=args.k_pool,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
