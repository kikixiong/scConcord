"""Versioned composite masked-reconstruction metric (MLM + MVC)."""

from __future__ import annotations

from typing import Dict, Mapping

RECONSTRUCTION_PROTOCOL = "masked_mlm_plus_mvc_v1"


def reconstruction_metrics(
    mlm: Mapping[str, float],
    mvc: Mapping[str, float],
) -> Dict[str, float]:
    """Compute per-view, hub/peripheral, and composite MLM+MVC masked MSE."""
    for key in ("view1_count", "view2_count", "hub_count", "peripheral_count"):
        if mlm[key] != mvc[key]:
            raise ValueError(f"MLM/MVC masks differ on {key}")
    result: Dict[str, float] = {}
    for name, accumulator in (("mlm", mlm), ("mvc", mvc)):
        count = accumulator["view1_count"] + accumulator["view2_count"]
        if count <= 0:
            raise ValueError("No masked reconstruction tokens")
        result[name] = float((accumulator["view1_sum"] + accumulator["view2_sum"]) / count)
        for suffix in ("view1", "view2", "hub", "peripheral"):
            sub_count = accumulator[f"{suffix}_count"]
            result[f"{name}_{suffix}"] = (
                float(accumulator[f"{suffix}_sum"] / sub_count) if sub_count else float("nan")
            )
    for suffix in ("", "_view1", "_view2", "_hub", "_peripheral"):
        result[f"reconstruction{suffix}"] = result[f"mlm{suffix}"] + result[f"mvc{suffix}"]
    return result
