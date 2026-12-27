#!/usr/bin/env python3
"""Prepare the Han hESC BenGRN benchmark inputs (`metadata.json`, `universe.npz`, `input_lognorm1e4.npz`).

Implements the zero-leakage preprocessing pipeline (Supplementary Section S3.2):
  1. Reconstruct approximate integer counts from square-root-normalized expression CSV.
  2. Retain cells with >= 200 expressed genes.
  3. Select top 5,000 Seurat v3 highly variable genes (no GT labels used), unioned with
     ground-truth source TF symbols present in the expression table.
  4. Map original gene symbols strictly (exact match, no alias merging) to SCBenchmark vocab IDs.
  5. Select top 1,024 cells by total count, normalize to 1e4 over full original totals, and apply log1p.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from scconcord.vocab import atomic_json_write, file_sha256


def reconstruct_counts(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("Expression matrix must be finite and non-negative")
    squared = arr ** 2
    minima = np.where(squared > 0, squared, np.inf).min(axis=1)
    if not np.isfinite(minima).all():
        raise ValueError("Expression matrix contains an all-zero cell")
    return np.round(squared / minima[:, None])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expression-csv", type=Path, required=True,
                   help="Han hESC expression matrix CSV (or .csv.gz) with 'Cell' index column (genes x cells)")
    p.add_argument("--gt-edges-tsv", type=Path, required=True,
                   help="Two-column tab-separated ground-truth TF->target edge file (no header)")
    p.add_argument("--vocab-path", type=Path, required=True, help="SCBenchmark 60,697-token vocab.json")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-hvg", type=int, default=5000)
    p.add_argument("--n-cells", type=int, default=1024)
    args = p.parse_args()

    try:
        from anndata import AnnData
        import pandas as pd
        import scanpy as sc
    except ImportError as err:
        raise ImportError(
            "prepare_han_hesc.py requires pandas, anndata, and scanpy (`pip install -e \".[grn]\"`)."
        ) from err

    vocab = json.loads(args.vocab_path.read_text(encoding="utf-8"))
    if len(vocab) != 60697 or vocab.get("<pad>") != 60694:
        raise ValueError("Expected the 60,697-token SCBenchmark vocabulary (<pad>=60694)")

    frame = pd.read_csv(args.expression_csv, compression="infer").set_index("Cell").T
    edge_frame = pd.read_csv(args.gt_edges_tsv, sep="\t", header=None, dtype=str)
    if edge_frame.shape[1] != 2:
        raise ValueError("Expected two-column TF -> target ground-truth TSV")

    symbols = frame.columns.astype(str).tolist()
    if len(set(symbols)) != len(symbols):
        raise ValueError("Duplicate gene symbols in Han expression matrix")
    counts = sparse.csr_matrix(reconstruct_counts(frame.to_numpy()), dtype=np.float64)
    cell_names = frame.index.astype(str).tolist()
    del frame

    rows = np.flatnonzero(np.diff(counts.indptr) >= 200)
    counts = counts[rows]
    adata = AnnData(counts)
    adata.var_names = symbols
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=args.n_hvg)
    hvg_mask = adata.var["highly_variable"].to_numpy(dtype=bool)
    del adata

    symbol_set = set(symbols)
    edges = [(s, t) for s, t in edge_frame.itertuples(index=False, name=None) if s in symbol_set and t in symbol_set]
    source_set = {s for s, _ in edges}

    genes = sorted([g for i, g in enumerate(symbols) if hvg_mask[i] or g in source_set])
    gene_ids = np.array([vocab.get(g, -1) for g in genes], dtype=np.int64)
    gene_ids[(gene_ids < 0) | (gene_ids >= 60694)] = -1

    totals = np.asarray(counts.sum(axis=1)).ravel()
    selected = np.argsort(-totals, kind="stable")[: args.n_cells]
    row_ids = rows[selected]
    sym_to_col = {g: i for i, g in enumerate(symbols)}
    cols = np.array([sym_to_col[g] for g in genes], dtype=np.int64)

    prepared = counts[selected][:, cols].astype(np.float64)
    prepared = prepared.multiply((1e4 / totals[selected])[:, None]).tocsr()
    prepared.data = np.log1p(prepared.data)
    prepared = prepared.astype(np.float32)

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    source_rows = sorted({gene_to_idx[s] for s, _ in edges if s in gene_to_idx})
    src_pos = {g_idx: i for i, g_idx in enumerate(source_rows)}
    truth = np.zeros((len(source_rows), len(genes)), dtype=bool)
    for s, t in edges:
        if s in gene_to_idx and t in gene_to_idx:
            truth[src_pos[gene_to_idx[s]], gene_to_idx[t]] = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(args.out_dir / "input_lognorm1e4.npz", prepared)
    np.savez(
        args.out_dir / "universe.npz",
        gene_ids=gene_ids,
        row_ids=row_ids,
        source_rows=np.asarray(source_rows, dtype=np.int64),
        truth=truth,
    )
    metadata = {
        "genes": genes,
        "original_cell_names": [cell_names[i] for i in row_ids],
        "original_row_indices": row_ids.tolist(),
        "source_symbols": [genes[i] for i in source_rows],
        "cells": int(len(selected)),
        "mapped_genes": int((gene_ids >= 0).sum()),
        "positive_edges": int(truth.sum()),
        "input_sha256": {
            "expression_csv": file_sha256(args.expression_csv),
            "gt_edges_tsv": file_sha256(args.gt_edges_tsv),
        },
    }
    atomic_json_write(args.out_dir / "metadata.json", metadata)
    print(json.dumps({k: v for k, v in metadata.items() if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    main()
