#!/usr/bin/env python3
"""Run zero-leakage Han hESC QK-attention GRN evaluation (Table 4 & Supp. Table S5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scconcord.eval.grn_han import (
    PROTOCOL_ID,
    compute_coexpression_baselines,
    compute_head_features,
    extract_shared_qk,
    load_han_prepared,
    score_han_features,
)
from scconcord.model.backbone import load_encoder
from scconcord.vocab import atomic_json_write, file_sha256


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--vocab-path", type=Path, required=True)
    p.add_argument("--han-prepare-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--include-coexpr-baselines", action="store_true")
    p.add_argument("--require-bengrn", action="store_true",
                   help="Fail rather than falling back to sklearn if upstream bengrn==1.2.4 is unavailable")
    p.add_argument("--allow-unsafe-pickle", action="store_true")
    p.add_argument("--device", default="cpu",
                   help="Manuscript Table 4 protocol uses CPU FP32/FP64 by default; pass 'cuda' to run on GPU")
    args = p.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    han = load_han_prepared(args.han_prepare_dir)
    model, vocab, audit = load_encoder(
        args.checkpoint,
        args.vocab_path,
        device=device,
        allow_unsafe_pickle=args.allow_unsafe_pickle,
    )

    X = han["expression"]
    gene_ids = han["gene_ids"]
    source_rows = han["source_rows"]
    truth = han["truth"]

    # 4-cell pilot batch parity verification (batch_size=1 vs batch_size=4)
    m1, c1, cls1, _ = extract_shared_qk(model, vocab, X[:4], gene_ids, device=device, batch_size=1)
    m4, c4, cls4, _ = extract_shared_qk(model, vocab, X[:4], gene_ids, device=device, batch_size=4)
    np.testing.assert_array_equal(c1, c4)
    qk_diff = float(np.abs(m1 - m4).max())
    cls_diff = float(np.abs(cls1 - cls4).max())
    if qk_diff >= 1e-4 or cls_diff >= 1e-4:
        raise RuntimeError(f"Pilot batch parity failed: qk={qk_diff}, cls={cls_diff}")

    means, counts, _, extract_diag = extract_shared_qk(
        model, vocab, X, gene_ids, device=device, batch_size=args.batch_size
    )
    features = compute_head_features(means, counts, source_rows, device=device)
    scores = score_han_features(features, truth, require_bengrn=args.require_bengrn)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "head_features.npy", features)
    payload = {
        "complete": True,
        "protocol": PROTOCOL_ID,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "elapsed_seconds": round(time.time() - t0, 2),
        "pilot_parity": {"qk_max_abs_diff": qk_diff, "cls_max_abs_diff": cls_diff},
        "load_audit": audit,
        "extraction": extract_diag,
        **scores,
    }
    if args.include_coexpr_baselines:
        payload["coexpression_baselines"] = compute_coexpression_baselines(
            X, source_rows, truth, require_bengrn=args.require_bengrn
        )

    atomic_json_write(args.out_dir / "result.json", payload)
    print(
        json.dumps(
            {
                "zero_shot_full": payload["zero_shot_full"],
                "heldout_all_heads": payload["heldout"]["all_heads_mean"],
                "heldout_selected": payload["heldout"]["selected_mean"],
                "per_head_median": payload["heldout"]["per_head_distribution"]["median"],
                "selected_count": payload["head_selection"]["selected_count"],
                "positive_class_weight": payload["head_selection"]["positive_class_weight"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
