#!/usr/bin/env python3
"""Run matched-protocol 5-seed frozen cell-type annotation or PCA-256 baseline (Tables 1 & 2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scconcord.eval.annotation import DATASETS, evaluate_annotation_suite, evaluate_pca_suite


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["encoder", "pca256"], default="encoder",
                   help="Evaluate a frozen encoder checkpoint or the split-fitted PCA-256 reference")
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Model checkpoint path (required when --mode encoder)")
    p.add_argument("--vocab-path", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing <dataset>_data.pt files")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--protocols", default="weighted512,uniform512,weighted256")
    p.add_argument("--schemes", default="legacy_unstratified")
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--no-concat", action="store_true")
    p.add_argument("--trust-scbenchmark-pt", action="store_true",
                   help="Explicitly consent to pickle-loading trusted SCBenchmark <dataset>_data.pt files")
    p.add_argument("--allow-unsafe-pickle", action="store_true",
                   help="Allow loading trusted full trainer-state checkpoints via pickle")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    protocols = [x.strip() for x in args.protocols.split(",") if x.strip()]
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    schemes = [x.strip() for x in args.schemes.split(",") if x.strip()]

    if args.mode == "pca256":
        summary = evaluate_pca_suite(
            vocab_path=args.vocab_path,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            protocols=protocols,
            datasets=datasets,
            schemes=schemes,
            device=torch.device(args.device),
            trust_benchmark_payloads=args.trust_scbenchmark_pt,
        )
    else:
        if args.checkpoint is None:
            p.error("--checkpoint is required when --mode encoder")
        summary = evaluate_annotation_suite(
            checkpoint_path=args.checkpoint,
            vocab_path=args.vocab_path,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            protocols=protocols,
            datasets=datasets,
            schemes=schemes,
            eval_concat=not args.no_concat,
            device=torch.device(args.device),
            batch_size=args.batch_size,
            allow_unsafe_pickle=args.allow_unsafe_pickle,
            trust_benchmark_payloads=args.trust_scbenchmark_pt,
        )

    compact = {
        proto: {
            sc: {
                k: {"mean": round(v["mean"], 2), "std": round(v["std"], 2)}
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
