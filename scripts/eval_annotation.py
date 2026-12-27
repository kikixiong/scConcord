#!/usr/bin/env python3
"""Run matched-protocol 5-seed frozen cell-type annotation evaluation (Tables 1 & 2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scconcord.eval.annotation import DATASETS, evaluate_annotation_suite


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--vocab-path", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing <dataset>_data.pt files")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--protocols", default="weighted512,uniform512,weighted256")
    p.add_argument("--schemes", default="legacy_unstratified")
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--no-concat", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    summary = evaluate_annotation_suite(
        checkpoint_path=args.checkpoint,
        vocab_path=args.vocab_path,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        protocols=[x.strip() for x in args.protocols.split(",") if x.strip()],
        datasets=[x.strip() for x in args.datasets.split(",") if x.strip()],
        schemes=[x.strip() for x in args.schemes.split(",") if x.strip()],
        eval_concat=not args.no_concat,
        device=torch.device(args.device),
        batch_size=args.batch_size,
    )
    compact = {
        proto: {
            sc: {
                k: round(v["mean"], 2)
                for k, v in data["macro_10ds"].items()
                if k in {"knn_accuracy", "linear_accuracy_epoch_final", "linear_macro_f1_present", "linear_rare_recall"}
            }
            for sc, data in sc_map.items()
        }
        for proto, sc_map in summary["protocols"].items()
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
