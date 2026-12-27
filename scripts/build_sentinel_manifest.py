#!/usr/bin/env python3
"""Build a deterministic held-out sentinel gate/audit/panel-audit manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scconcord.training.sentinel import build_sentinel_manifest
from scconcord.vocab import atomic_json_write


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-path", type=Path, required=True)
    p.add_argument("--panel-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--view-sampler", choices=["weighted50", "uniform"], default="weighted50")
    p.add_argument("--candidate-size", type=int, default=50_000)
    p.add_argument("--gate-size", type=int, default=2_048)
    p.add_argument("--audit-size", type=int, default=2_048)
    p.add_argument("--panel-audit-size", type=int, default=5_000)
    p.add_argument("--selection-seed", type=int, default=20_260_714)
    args = p.parse_args()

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
    print(
        json.dumps(
            {
                "output": str(args.output),
                "manifest_sha256": manifest["manifest_sha256"],
                "gate_size": len(manifest["gate"]),
                "audit_size": len(manifest["audit"]),
                "panel_audit_size": len(manifest["panel_audit_rows"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
