#!/usr/bin/env python3
"""Build co-expression MaxCut and cardinality-matched balanced random gene partitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scconcord.data.partition import (
    build_balanced_random_partition,
    build_coexpression_graph,
    build_maxcut_partition,
)
from scconcord.data.views import IndexedRawDataset, ParquetBlockRawDataset
from scconcord.vocab import GeneVocab


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-path", type=Path, required=True, help="Pretraining Parquet dataset")
    p.add_argument("--vocab-path", type=Path, required=True, help="Gene vocabulary JSON")
    p.add_argument("--out-maxcut", type=Path, required=True, help="Output .npz for MaxCut panel")
    p.add_argument("--out-random", type=Path, default=None, help="Optional .npz for balanced random panel")
    p.add_argument("--n-cells", type=int, default=50_000, help="Cells sampled to build co-expression graph")
    p.add_argument("--top-genes", type=int, default=100, help="Top expressed genes per cell")
    p.add_argument("--topk-neighbors", type=int, default=64, help="Retained neighbors per gene")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    vocab = GeneVocab.from_file(args.vocab_path)
    vocab.validate_special_tokens(("<pad>", "<cls>"), require_contiguous=True)
    raw = ParquetBlockRawDataset(args.train_path)
    ds = IndexedRawDataset(raw, min_cell_size=50, dataset_maxseq=8192, seed=args.seed)

    rng = np.random.default_rng(args.seed)
    n_take = min(args.n_cells, len(ds))
    chosen = np.sort(rng.choice(len(ds), size=n_take, replace=False).astype(np.int64))
    cells = (ds[int(idx)] for idx in chosen.tolist())

    src, dst, weight, degree = build_coexpression_graph(
        cells,
        vocab_size=len(vocab),
        top_genes_per_cell=args.top_genes,
        topk_neighbors=args.topk_neighbors,
    )
    maxcut = build_maxcut_partition(
        len(vocab), src, dst, weight, degree=degree, seed=args.seed, panel_build_rows=chosen
    )
    maxcut.save_npz(args.out_maxcut)

    report = {
        "vocab_size": len(vocab),
        "n_build_cells": int(len(chosen)),
        "n_edges": int(len(src)),
        "panel0_count": int((maxcut.panel == 0).sum()),
        "panel1_count": int((maxcut.panel == 1).sum()),
        "panel_build_rows_sha256": maxcut.panel_build_rows_sha256,
        "maxcut_cut_fraction_weighted": round(maxcut.cut_fraction, 5),
        "maxcut_cut_fraction_unweighted": round(maxcut.cut_fraction_unweighted, 5),
    }

    if args.out_random is not None:
        rand_art = build_balanced_random_partition(
            len(vocab),
            reference_panel=maxcut.panel,
            src=src,
            dst=dst,
            weight=weight,
            degree=degree,
            seed=args.seed,
            panel_build_rows=chosen,
        )
        rand_art.save_npz(args.out_random)
        report["random_cut_fraction_weighted"] = round(rand_art.cut_fraction, 5)
        report["random_cut_fraction_unweighted"] = round(rand_art.cut_fraction_unweighted, 5)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
