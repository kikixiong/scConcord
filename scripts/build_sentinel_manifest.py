#!/usr/bin/env python3
"""Build or re-bind held-out sentinel gate/audit/10k panel-audit manifests and optional cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scconcord.training.sentinel import (
    build_sentinel_manifest,
    materialize_config_manifest,
    write_sentinel_cache,
)
from scconcord.vocab import atomic_json_write


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-path", type=Path, default=None,
                   help="Pretraining Parquet path (required unless --base-manifest is given without --write-sentinel-cache)")
    p.add_argument("--panel-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-manifest", type=Path, default=None,
                   help="Optional existing manifest to re-bind to a new (panel, view_sampler) while keeping identical held-out rows")
    p.add_argument("--view-sampler", choices=["weighted50", "uniform"], default="weighted50")
    p.add_argument("--candidate-size", type=int, default=50_000)
    p.add_argument("--gate-size", type=int, default=2_048)
    p.add_argument("--audit-size", type=int, default=2_048)
    p.add_argument("--panel-audit-size", type=int, default=10_000)
    p.add_argument("--selection-seed", type=int, default=20_260_714)
    p.add_argument("--write-sentinel-cache", type=Path, default=None,
                   help="Optional output path to materialize gate+audit rows as sentinel_rows.parquet")
    args = p.parse_args()

    if args.base_manifest is not None:
        base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
        manifest = materialize_config_manifest(
            base, panel_path=args.panel_path, view_sampler=args.view_sampler
        )
    else:
        if args.train_path is None:
            p.error("--train-path is required when building a new manifest without --base-manifest")
        manifest = build_sentinel_manifest(
            train_path=args.train_path,
            panel_path=args.panel_path,
            view_sampler=args.view_sampler,
            candidate_size=args.candidate_size,
            gate_size=args.gate_size,
            audit_size=args.audit_size,
            panel_audit_size=args.panel_audit_size,
            selection_seed=args.selection_seed,
        )

    atomic_json_write(args.output, manifest)
    report: dict[str, object] = {
        "output": str(args.output),
        "manifest_sha256": manifest["manifest_sha256"],
        "view_sampler": manifest["view_sampler"],
        "panel_type": manifest["panel"].get("panel_type"),
        "gate_size": len(manifest["gate"]),
        "audit_size": len(manifest["audit"]),
        "panel_audit_size": len(manifest["panel_audit_rows"]),
    }

    if args.write_sentinel_cache is not None:
        if args.train_path is None:
            p.error("--train-path is required when --write-sentinel-cache is specified")
        report["sentinel_cache"] = write_sentinel_cache(
            args.train_path, manifest, args.write_sentinel_cache
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
