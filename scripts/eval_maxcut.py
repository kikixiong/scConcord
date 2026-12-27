#!/usr/bin/env python3
"""Audit sparse co-expression cut preservation on strictly held-out panel_audit_rows (Supp. Table S4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scconcord.data.partition import (
    audit_heldout_cut_preservation,
    build_balanced_random_partition,
)
from scconcord.data.views import IndexedRawDataset, ParquetBlockRawDataset
from scconcord.vocab import atomic_json_write


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-path", type=Path, required=True)
    p.add_argument("--sentinel-manifest", type=Path, required=True)
    p.add_argument("--maxcut-panel", type=Path, required=True)
    p.add_argument("--random-panel", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-cells", type=int, default=5_000)
    args = p.parse_args()

    manifest = json.loads(args.sentinel_manifest.read_text(encoding="utf-8"))
    audit_rows = np.sort(np.asarray(manifest["panel_audit_rows"], dtype=np.int64)[: args.max_cells])

    mc = np.load(args.maxcut_panel)
    maxcut_panel = mc["panel"].astype(np.int8)
    src = mc["src"].astype(np.int64)
    dst = mc["dst"].astype(np.int64)
    weight = mc["weight"].astype(np.float64)
    degree = mc["degree"].astype(np.float64)

    random_panels: dict[str, np.ndarray] = {}
    if args.random_panel is not None:
        random_panels["balanced_random_seed42"] = np.load(args.random_panel)["panel"].astype(np.int8)
    for sd in range(100, 105):
        random_panels[f"rand_{sd}"] = build_balanced_random_partition(
            len(maxcut_panel), reference_panel=maxcut_panel, seed=sd
        ).panel

    ds = IndexedRawDataset(ParquetBlockRawDataset(args.train_path), min_cell_size=50, dataset_maxseq=8192, seed=42)
    cells = (ds[int(rid)] for rid in audit_rows.tolist())
    out = audit_heldout_cut_preservation(
        cells,
        maxcut_panel=maxcut_panel,
        src_build=src,
        dst_build=dst,
        weight_build=weight,
        degree_build=degree,
        random_panels=random_panels,
    )
    atomic_json_write(args.output, out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
