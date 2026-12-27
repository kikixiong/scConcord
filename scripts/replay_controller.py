#!/usr/bin/env python3
"""Offline counterfactual replay of ReadinessGate over logged sentinel_online.jsonl traces (Supp. Table S4)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from scconcord.training.controller import ProbeMetrics, ReadinessConfig, ReadinessGate
from scconcord.vocab import atomic_json_write


def replay_trace(
    records: list[dict[str, Any]],
    config: ReadinessConfig,
    *,
    init_gate_state: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Replay ProbeMetrics records sequentially through ReadinessGate (fresh or restored state)."""
    if init_gate_state is not None:
        patched = dict(init_gate_state)
        patched["config"] = asdict(config)
        gate = ReadinessGate.from_state_dict(patched)
    else:
        gate = ReadinessGate(config)
    first_ready: dict[str, int | None] = {
        "reconstruction_ok": None,
        "significant": None,
        "plateau": None,
        "repertoire_ok": None,
    }
    for rec in records:
        pm = ProbeMetrics(
            step=int(rec["step"]),
            gpc=float(rec["gpc"]),
            reconstruction=float(rec["reconstruction"]),
            embedding_std=float(rec["embedding_std"]),
            embedding_spread=float(rec["embedding_spread"]),
            effective_rank=float(rec["effective_rank"]),
        )
        obs = gate.observe(pm)
        if obs["calibrated"]:
            for k in first_ready:
                if first_ready[k] is None and obs[k]:
                    first_ready[k] = int(pm.step)
    return {
        "triggered": bool(gate.triggered),
        "trigger_step": gate.trigger_step,
        "first_ready_steps": first_ready,
        "reconstruction_anchor": gate.reconstruction_anchor,
        "repertoire_anchor": gate.repertoire_anchor,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sentinel-jsonl", type=Path, required=True, help="Path to sentinel_online.jsonl")
    p.add_argument("--init-state", type=Path, default=None,
                   help="Optional trusted trainer-state.pt or readiness JSON to seed pre-calibrated anchors for continuation traces")
    p.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = p.parse_args()

    records = [
        json.loads(line)
        for line in args.sentinel_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    init_gate_state: Optional[Mapping[str, Any]] = None
    if args.init_state is not None:
        if args.init_state.suffix == ".json":
            raw = json.loads(args.init_state.read_text(encoding="utf-8"))
            init_gate_state = raw.get("readiness", raw)
        else:
            st = torch.load(args.init_state, map_location="cpu", weights_only=False)
            init_gate_state = st["controller"]["readiness"]

    base = ReadinessConfig()
    variants = {
        "full_rule_rho085": base,
        "recon_only_rho085": replace(base, absolute_gpc_floor=1e-9, plateau_slope_max=1e9, repertoire_min_ratio=0.0),
        "no_recon_gate": replace(base, reconstruction_max_ratio=1e9),
        "no_gpc_gate": replace(base, absolute_gpc_floor=1e-9),
        "no_plateau_guardrail": replace(base, plateau_slope_max=1e9),
        "no_repertoire_guardrail": replace(base, repertoire_min_ratio=0.0),
        "stricter_rho080": replace(base, reconstruction_max_ratio=0.80),
        "looser_rho090": replace(base, reconstruction_max_ratio=0.90),
    }
    summary = {
        name: replay_trace(records, cfg, init_gate_state=init_gate_state)
        for name, cfg in variants.items()
    }
    if args.output is not None:
        atomic_json_write(args.output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
