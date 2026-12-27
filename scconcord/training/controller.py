"""Deterministic sentinel metrics and reconstruction-gated delayed contrastive controllers.

All controller state is pure NumPy/Python so readiness behavior is reproducible,
CPU-testable, and serializable inside training checkpoints.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Mapping, Optional

import numpy as np


EPS = 1e-12


def gpc_threshold(
    center: Optional[float],
    scale: Optional[float],
    multiplier: float,
    absolute_floor: Optional[float],
) -> Optional[float]:
    """Evaluate active cross-view discriminability (GPC) readiness threshold."""
    if absolute_floor is not None:
        if not math.isfinite(absolute_floor) or absolute_floor <= 0.0:
            raise ValueError("Absolute GPC floor must be finite and positive")
        return float(absolute_floor)
    if center is None or scale is None:
        return None
    return float(center + multiplier * scale)


@dataclass(frozen=True)
class ProbeMetrics:
    step: int
    gpc: float
    reconstruction: float
    embedding_std: float
    embedding_spread: float
    effective_rank: float


@dataclass(frozen=True)
class ReadinessConfig:
    warmup_steps: int = 10_000
    calibration_probes: int = 5
    fast_decay: float = 0.80
    slow_decay: float = 0.98
    significance_multiplier: float = 3.0
    min_scale: float = 0.0
    plateau_window: int = 4
    plateau_slope_max: float = 0.015
    patience: int = 3
    reconstruction_max_ratio: float = 0.85
    repertoire_min_ratio: float = 0.80
    absolute_gpc_floor: Optional[float] = 1.0

    def __post_init__(self) -> None:
        gpc_threshold(None, None, self.significance_multiplier, self.absolute_gpc_floor)
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if self.calibration_probes < 2:
            raise ValueError("calibration_probes must be at least 2")
        if self.plateau_window < 2:
            raise ValueError("plateau_window must be at least 2")
        if self.patience < 1:
            raise ValueError("patience must be at least 1")
        for name in ("fast_decay", "slow_decay"):
            value = getattr(self, name)
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Embeddings must be rank-2 arrays")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, EPS)


def _effective_rank(x: np.ndarray) -> float:
    if x.shape[0] < 2:
        return 0.0
    centered = x - x.mean(axis=0, keepdims=True)
    covariance = (
        np.einsum("ni,nj->ij", centered, centered, optimize=True) / max(x.shape[0] - 1, 1)
    )
    eigenvalues = np.clip(np.linalg.eigvalsh(covariance), 0.0, None)
    total = float(eigenvalues.sum())
    if total <= EPS:
        return 0.0
    probabilities = eigenvalues / total
    probabilities = probabilities[probabilities > EPS]
    return float(np.exp(-(probabilities * np.log(probabilities)).sum()))


def _uniformity(x: np.ndarray, max_pairs: int = 20_000) -> float:
    n = x.shape[0]
    if n < 2:
        return 0.0
    i, j = np.triu_indices(n, k=1)
    if i.size > max_pairs:
        positions = np.linspace(0, i.size - 1, max_pairs, dtype=np.int64)
        i, j = i[positions], j[positions]
    sq_dist = ((x[i] - x[j]) ** 2).sum(axis=1)
    return float(np.log(np.maximum(np.exp(-2.0 * sq_dist).mean(), EPS)))


def compute_embedding_metrics(
    z1: np.ndarray,
    z2: np.ndarray,
    *,
    max_uniformity_pairs: int = 20_000,
) -> Dict[str, float]:
    """Compute cross-view discriminability (GPC), effective rank, and repertoire score."""
    z1 = _normalize_rows(z1)
    z2 = _normalize_rows(z2)
    if z1.shape != z2.shape:
        raise ValueError(f"View shapes differ: {z1.shape} != {z2.shape}")
    if z1.shape[0] < 2:
        raise ValueError("At least two paired embeddings are required")

    similarity = np.einsum("ik,jk->ij", z1, z2, optimize=True)
    diagonal = np.diag(similarity)
    off_diagonal = similarity[~np.eye(similarity.shape[0], dtype=bool)]
    positive_mean = float(diagonal.mean())
    negative_mean = float(off_diagonal.mean())
    negative_std = float(off_diagonal.std())
    margin = positive_mean - negative_mean

    combined = np.concatenate([z1, z2], axis=0)
    per_dim_std = combined.std(axis=0)
    effective_rank = _effective_rank(combined)
    embedding_spread = float(np.linalg.norm(per_dim_std))
    return {
        "positive_similarity": positive_mean,
        "negative_similarity": negative_mean,
        "negative_std": negative_std,
        "margin": margin,
        "gpc": margin / max(negative_std, 1e-6),
        "alignment": float(((z1 - z2) ** 2).sum(axis=1).mean()),
        "uniformity_view1": _uniformity(z1, max_uniformity_pairs),
        "uniformity_view2": _uniformity(z2, max_uniformity_pairs),
        "effective_rank": effective_rank,
        "embedding_std": float(per_dim_std.mean()),
        "embedding_spread": embedding_spread,
        "repertoire_score": float(embedding_spread * np.sqrt(max(effective_rank, 0.0))),
    }


def _quartile_bins(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    edges = np.quantile(arr, [0.25, 0.50, 0.75])
    return np.digitize(arr, edges, right=True).astype(np.int8)


def _balanced_take(
    pools: Mapping[int, list[int]],
    size: int,
    rng: np.random.Generator,
) -> list[int]:
    mutable = {key: list(value) for key, value in pools.items() if value}
    for values in mutable.values():
        rng.shuffle(values)
    selected: list[int] = []
    keys = sorted(mutable)
    while len(selected) < size:
        progressed = False
        for key in keys:
            values = mutable[key]
            if values:
                selected.append(values.pop())
                progressed = True
                if len(selected) == size:
                    break
        if not progressed:
            raise ValueError("Not enough candidates to satisfy requested split")
    return selected


def stratified_sentinel_split(
    *,
    row_indices: np.ndarray,
    nonzero_count: np.ndarray,
    hub_fraction: np.ndarray,
    gate_size: int,
    audit_size: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Deterministic disjoint gate/audit split stratified by expression count and hub coverage."""
    row_indices = np.asarray(row_indices, dtype=np.int64)
    nonzero_count = np.asarray(nonzero_count)
    hub_fraction = np.asarray(hub_fraction)
    if not (
        row_indices.ndim == nonzero_count.ndim == hub_fraction.ndim == 1
        and len(row_indices) == len(nonzero_count) == len(hub_fraction)
    ):
        raise ValueError("Candidate arrays must be 1D and equal length")
    requested = int(gate_size) + int(audit_size)
    if requested <= 0:
        raise ValueError("Requested split must be positive")
    if len(np.unique(row_indices)) < requested:
        raise ValueError("Not enough unique candidates for requested gate/audit split")
    if len(np.unique(row_indices)) != len(row_indices):
        raise ValueError("row_indices must contain unique candidates")

    strata = 4 * _quartile_bins(nonzero_count) + _quartile_bins(hub_fraction)
    pools: Dict[int, list[int]] = {}
    for pos, stratum in enumerate(strata.tolist()):
        pools.setdefault(int(stratum), []).append(pos)

    rng = np.random.default_rng(seed)
    selected_positions = _balanced_take(pools, requested, rng)
    selected_by_stratum: Dict[int, list[int]] = {}
    for pos in selected_positions:
        selected_by_stratum.setdefault(int(strata[pos]), []).append(pos)

    gate_ratio = gate_size / requested
    gate_quota = {
        key: int(np.floor(len(positions) * gate_ratio))
        for key, positions in selected_by_stratum.items()
    }
    remaining_gate = int(gate_size) - sum(gate_quota.values())
    fractional_order = sorted(
        selected_by_stratum,
        key=lambda key: (-(len(selected_by_stratum[key]) * gate_ratio - gate_quota[key]), key),
    )
    for key in fractional_order:
        if remaining_gate == 0:
            break
        if gate_quota[key] < len(selected_by_stratum[key]):
            gate_quota[key] += 1
            remaining_gate -= 1
    if remaining_gate:
        raise RuntimeError("Failed to apportion gate cohort across strata")

    gate_positions: list[int] = []
    audit_positions: list[int] = []
    for key in sorted(selected_by_stratum):
        positions = selected_by_stratum[key]
        quota = gate_quota[key]
        gate_positions.extend(positions[:quota])
        audit_positions.extend(positions[quota:])
    rng.shuffle(gate_positions)
    rng.shuffle(audit_positions)

    return {
        "gate_indices": row_indices[np.asarray(gate_positions, dtype=np.int64)],
        "audit_indices": row_indices[np.asarray(audit_positions, dtype=np.int64)],
        "gate_strata": strata[np.asarray(gate_positions, dtype=np.int64)],
        "audit_strata": strata[np.asarray(audit_positions, dtype=np.int64)],
    }


class ReadinessGate:
    """Reconstruction-gated readiness detector with GPC, plateau, and repertoire guardrails."""

    def __init__(self, config: Optional[ReadinessConfig] = None) -> None:
        self.config = config or ReadinessConfig()
        self.fast_gpc: Optional[float] = None
        self.fast_reconstruction: Optional[float] = None
        self.slow_gpc: Optional[float] = None
        self.slow_reconstruction: Optional[float] = None
        self.slow_embedding_spread: Optional[float] = None
        self.slow_effective_rank: Optional[float] = None
        self.slow_repertoire_score: Optional[float] = None
        self.slow_gpc_history: list[float] = []
        self.calibration_gpc: list[float] = []
        self.calibration_reconstruction: list[float] = []
        self.calibration_embedding_spread: list[float] = []
        self.calibration_effective_rank: list[float] = []
        self.calibration_repertoire_score: list[float] = []
        self.gpc_center: Optional[float] = None
        self.gpc_scale: Optional[float] = None
        self.reconstruction_anchor: Optional[float] = None
        self.embedding_spread_anchor: Optional[float] = None
        self.effective_rank_anchor: Optional[float] = None
        self.repertoire_anchor: Optional[float] = None
        self.ready_streak = 0
        self.triggered = False
        self.trigger_step: Optional[int] = None

    @property
    def calibrated(self) -> bool:
        return self.gpc_center is not None

    @staticmethod
    def _ema(previous: Optional[float], value: float, decay: float) -> float:
        if previous is None:
            return float(value)
        return float(decay * previous + (1.0 - decay) * value)

    def _plateau_slope(self) -> Optional[float]:
        window = self.config.plateau_window
        if len(self.slow_gpc_history) < window:
            return None
        y = np.asarray(self.slow_gpc_history[-window:], dtype=np.float64)
        x = np.arange(window, dtype=np.float64)
        slope = float(np.polyfit(x, y, 1)[0])
        return slope / max(abs(float(y[-1])), 1.0)

    def _result(
        self,
        *,
        significant: bool = False,
        plateau: bool = False,
        reconstruction_ok: bool = False,
        repertoire_ok: bool = False,
        finite: bool = True,
        just_triggered: bool = False,
    ) -> Dict[str, Any]:
        return {
            "calibrated": self.calibrated,
            "significant": significant,
            "gpc_ready": significant,
            "gpc_criterion": (
                "absolute_slow_gpc_floor"
                if self.config.absolute_gpc_floor is not None
                else "calibrated_significant_improvement"
            ),
            "plateau": plateau,
            "reconstruction_ok": reconstruction_ok,
            "repertoire_ok": repertoire_ok,
            "finite": finite,
            "ready_streak": self.ready_streak,
            "triggered": self.triggered,
            "just_triggered": just_triggered,
            "trigger_step": self.trigger_step,
            "fast_gpc": self.fast_gpc,
            "fast_reconstruction": self.fast_reconstruction,
            "slow_gpc": self.slow_gpc,
            "slow_reconstruction": self.slow_reconstruction,
            "slow_embedding_spread": self.slow_embedding_spread,
            "slow_effective_rank": self.slow_effective_rank,
            "slow_repertoire_score": self.slow_repertoire_score,
            "gpc_threshold": gpc_threshold(
                self.gpc_center,
                self.gpc_scale,
                self.config.significance_multiplier,
                self.config.absolute_gpc_floor,
            ),
            "reconstruction_ratio": (
                self.slow_reconstruction / self.reconstruction_anchor
                if self.slow_reconstruction is not None and self.reconstruction_anchor
                else None
            ),
            "reconstruction_ratio_threshold": self.config.reconstruction_max_ratio,
            "embedding_spread_ratio": (
                self.slow_embedding_spread / self.embedding_spread_anchor
                if self.slow_embedding_spread is not None and self.embedding_spread_anchor
                else None
            ),
            "effective_rank_ratio": (
                self.slow_effective_rank / self.effective_rank_anchor
                if self.slow_effective_rank is not None and self.effective_rank_anchor
                else None
            ),
            "repertoire_ratio": (
                self.slow_repertoire_score / self.repertoire_anchor
                if self.slow_repertoire_score is not None and self.repertoire_anchor
                else None
            ),
            "plateau_slope": self._plateau_slope(),
        }

    def observe(self, metrics: ProbeMetrics) -> Dict[str, Any]:
        values = np.asarray(
            [
                metrics.gpc,
                metrics.reconstruction,
                metrics.embedding_std,
                metrics.embedding_spread,
                metrics.effective_rank,
            ],
            dtype=np.float64,
        )
        finite = bool(np.isfinite(values).all())
        if metrics.step < self.config.warmup_steps:
            return self._result(finite=finite)
        if not finite:
            self.ready_streak = 0
            return self._result(finite=False)

        self.fast_gpc = self._ema(self.fast_gpc, metrics.gpc, self.config.fast_decay)
        self.fast_reconstruction = self._ema(
            self.fast_reconstruction, metrics.reconstruction, self.config.fast_decay
        )
        self.slow_gpc = self._ema(self.slow_gpc, metrics.gpc, self.config.slow_decay)
        self.slow_reconstruction = self._ema(
            self.slow_reconstruction, metrics.reconstruction, self.config.slow_decay
        )
        self.slow_embedding_spread = self._ema(
            self.slow_embedding_spread, metrics.embedding_spread, self.config.slow_decay
        )
        self.slow_effective_rank = self._ema(
            self.slow_effective_rank, metrics.effective_rank, self.config.slow_decay
        )
        repertoire_score = metrics.embedding_spread * np.sqrt(max(metrics.effective_rank, 0.0))
        self.slow_repertoire_score = self._ema(
            self.slow_repertoire_score, repertoire_score, self.config.slow_decay
        )
        self.slow_gpc_history.append(float(self.slow_gpc))

        if not self.calibrated:
            self.calibration_gpc.append(float(self.slow_gpc))
            self.calibration_reconstruction.append(float(self.slow_reconstruction))
            self.calibration_embedding_spread.append(float(self.slow_embedding_spread))
            self.calibration_effective_rank.append(float(self.slow_effective_rank))
            self.calibration_repertoire_score.append(float(self.slow_repertoire_score))
            if len(self.calibration_gpc) == self.config.calibration_probes:
                self.gpc_center = float(np.median(self.calibration_gpc))
                mad = float(np.median(np.abs(np.asarray(self.calibration_gpc) - self.gpc_center)))
                self.gpc_scale = max(1.4826 * mad, self.config.min_scale)
                self.reconstruction_anchor = float(np.median(self.calibration_reconstruction))
                self.embedding_spread_anchor = float(np.median(self.calibration_embedding_spread))
                self.effective_rank_anchor = float(np.median(self.calibration_effective_rank))
                self.repertoire_anchor = float(np.median(self.calibration_repertoire_score))
            return self._result(finite=True)

        assert self.reconstruction_anchor is not None and self.repertoire_anchor is not None
        assert self.slow_gpc is not None and self.slow_reconstruction is not None
        assert self.slow_repertoire_score is not None

        thresh = gpc_threshold(
            self.gpc_center,
            self.gpc_scale,
            self.config.significance_multiplier,
            self.config.absolute_gpc_floor,
        )
        assert thresh is not None
        significant = self.slow_gpc >= thresh
        plateau_slope = self._plateau_slope()
        plateau = plateau_slope is not None and abs(plateau_slope) <= self.config.plateau_slope_max
        reconstruction_ok = (
            self.slow_reconstruction <= self.config.reconstruction_max_ratio * self.reconstruction_anchor
        )
        repertoire_ok = (
            self.slow_repertoire_score >= self.config.repertoire_min_ratio * self.repertoire_anchor
        )
        ready = significant and plateau and reconstruction_ok and repertoire_ok
        if not self.triggered:
            self.ready_streak = self.ready_streak + 1 if ready else 0
        just_triggered = False
        if not self.triggered and self.ready_streak >= self.config.patience:
            self.triggered = True
            self.trigger_step = int(metrics.step)
            just_triggered = True
        return self._result(
            significant=significant,
            plateau=plateau,
            reconstruction_ok=reconstruction_ok,
            repertoire_ok=repertoire_ok,
            finite=True,
            just_triggered=just_triggered,
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "config": asdict(self.config),
            "fast_gpc": self.fast_gpc,
            "fast_reconstruction": self.fast_reconstruction,
            "slow_gpc": self.slow_gpc,
            "slow_reconstruction": self.slow_reconstruction,
            "slow_embedding_spread": self.slow_embedding_spread,
            "slow_effective_rank": self.slow_effective_rank,
            "slow_repertoire_score": self.slow_repertoire_score,
            "slow_gpc_history": list(self.slow_gpc_history),
            "calibration_gpc": list(self.calibration_gpc),
            "calibration_reconstruction": list(self.calibration_reconstruction),
            "calibration_embedding_spread": list(self.calibration_embedding_spread),
            "calibration_effective_rank": list(self.calibration_effective_rank),
            "calibration_repertoire_score": list(self.calibration_repertoire_score),
            "gpc_center": self.gpc_center,
            "gpc_scale": self.gpc_scale,
            "reconstruction_anchor": self.reconstruction_anchor,
            "embedding_spread_anchor": self.embedding_spread_anchor,
            "effective_rank_anchor": self.effective_rank_anchor,
            "repertoire_anchor": self.repertoire_anchor,
            "ready_streak": self.ready_streak,
            "triggered": self.triggered,
            "trigger_step": self.trigger_step,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "ReadinessGate":
        gate = cls(ReadinessConfig(**dict(state["config"])))
        for name in (
            "fast_gpc",
            "fast_reconstruction",
            "slow_gpc",
            "slow_reconstruction",
            "slow_embedding_spread",
            "slow_effective_rank",
            "slow_repertoire_score",
            "gpc_center",
            "gpc_scale",
            "reconstruction_anchor",
            "embedding_spread_anchor",
            "effective_rank_anchor",
            "repertoire_anchor",
            "ready_streak",
            "triggered",
            "trigger_step",
        ):
            setattr(gate, name, state[name])
        for name in (
            "slow_gpc_history",
            "calibration_gpc",
            "calibration_reconstruction",
            "calibration_embedding_spread",
            "calibration_effective_rank",
            "calibration_repertoire_score",
        ):
            setattr(gate, name, list(state[name]))
        return gate


class GPCTagController:
    """Half-cosine beta ramp triggered by ReadinessGate."""

    schedule_name = "gpc_tag"

    def __init__(
        self,
        *,
        readiness: Optional[ReadinessGate] = None,
        total_steps: int,
        beta_max: float = 1.0,
        ramp_fraction: float = 0.30,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if not 0.0 < ramp_fraction <= 1.0:
            raise ValueError("ramp_fraction must be in (0, 1]")
        self.readiness = readiness or ReadinessGate()
        self.total_steps = int(total_steps)
        self.beta_max = float(beta_max)
        self.ramp_fraction = float(ramp_fraction)

    def observe(self, metrics: ProbeMetrics) -> Dict[str, Any]:
        return self.readiness.observe(metrics)

    def beta_at(self, step: int) -> float:
        trigger_step = self.readiness.trigger_step
        if trigger_step is None or step <= trigger_step:
            return 0.0
        ramp_steps = min(
            max(int(round(self.ramp_fraction * self.total_steps)), 1),
            max(self.total_steps - trigger_step, 1),
        )
        progress = np.clip((step - trigger_step) / ramp_steps, 0.0, 1.0)
        return float(self.beta_max * 0.5 * (1.0 - np.cos(np.pi * progress)))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "schedule_name": self.schedule_name,
            "readiness": self.readiness.state_dict(),
            "total_steps": self.total_steps,
            "beta_max": self.beta_max,
            "ramp_fraction": self.ramp_fraction,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "GPCTagController":
        return cls(
            readiness=ReadinessGate.from_state_dict(state["readiness"]),
            total_steps=int(state["total_steps"]),
            beta_max=float(state["beta_max"]),
            ramp_fraction=float(state["ramp_fraction"]),
        )


class CompetenceGPCController(GPCTagController):
    schedule_name = "competence_gpc"


class NeverController(GPCTagController):
    """Zero-beta controller for reconstruction-only MLM+MVC control (Table 2 Row C)."""

    schedule_name = "never"

    def observe(self, metrics: ProbeMetrics) -> Dict[str, Any]:
        obs = super().observe(metrics)
        self.readiness.triggered = False
        self.readiness.trigger_step = None
        obs["triggered"] = False
        obs["just_triggered"] = False
        obs["trigger_step"] = None
        return obs

    def beta_at(self, step: int) -> float:
        return 0.0


class FixedOnsetController(GPCTagController):
    """Fixed-step onset using the exact same half-cosine ramp as CompetenceGPCController."""

    def __init__(self, *, schedule_name: str, fixed_step: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.schedule_name = schedule_name
        self.readiness.triggered = True
        self.readiness.trigger_step = int(fixed_step)

    def observe(self, metrics: ProbeMetrics) -> Dict[str, Any]:
        saved_step = self.readiness.trigger_step
        obs = super().observe(metrics)
        self.readiness.triggered = True
        self.readiness.trigger_step = saved_step
        obs["triggered"] = True
        obs["trigger_step"] = saved_step
        return obs

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "FixedOnsetController":
        readiness = ReadinessGate.from_state_dict(state["readiness"])
        fixed_step = int(readiness.trigger_step) if readiness.trigger_step is not None else 0
        return cls(
            schedule_name=str(state.get("schedule_name", "fixed0k")),
            fixed_step=fixed_step,
            readiness=readiness,
            total_steps=int(state["total_steps"]),
            beta_max=float(state["beta_max"]),
            ramp_fraction=float(state["ramp_fraction"]),
        )


class HomeoGPCController:
    """Optional closed-loop homeostatic beta controller."""

    schedule_name = "homeo_gpc"

    def __init__(
        self,
        *,
        readiness: Optional[ReadinessGate] = None,
        probe_interval: int,
        beta_max: float = 1.0,
        stress_low: float = 0.05,
        stress_high: float = 0.15,
        slew_up: float = 0.05,
        slew_down: float = 0.10,
    ) -> None:
        if probe_interval <= 0:
            raise ValueError("probe_interval must be positive")
        if not 0.0 <= stress_low < stress_high:
            raise ValueError("stress bounds must satisfy 0 <= low < high")
        if slew_up <= 0.0 or slew_down <= 0.0:
            raise ValueError("slew limits must be positive")
        self.readiness = readiness or ReadinessGate()
        self.probe_interval = int(probe_interval)
        self.beta_max = float(beta_max)
        self.stress_low = float(stress_low)
        self.stress_high = float(stress_high)
        self.slew_up = float(slew_up)
        self.slew_down = float(slew_down)
        self.reconstruction_anchor: Optional[float] = None
        self.segment_start_step = 0
        self.segment_end_step = 0
        self.segment_start_beta = 0.0
        self.segment_target_beta = 0.0
        self.last_desired_beta = 0.0
        self.last_stress: Optional[float] = None

    def beta_at(self, step: int) -> float:
        if self.readiness.trigger_step is None:
            return 0.0
        if self.segment_end_step <= self.segment_start_step:
            return float(self.segment_target_beta)
        progress = np.clip(
            (step - self.segment_start_step) / (self.segment_end_step - self.segment_start_step),
            0.0,
            1.0,
        )
        return float(
            self.segment_start_beta + progress * (self.segment_target_beta - self.segment_start_beta)
        )

    def _desired_beta(self, stress: float) -> float:
        if stress <= self.stress_low:
            return self.beta_max
        if stress >= self.stress_high:
            return 0.0
        fraction = (self.stress_high - stress) / (self.stress_high - self.stress_low)
        return float(self.beta_max * fraction)

    def observe(self, metrics: ProbeMetrics) -> Dict[str, Any]:
        result = self.readiness.observe(metrics)
        if not self.readiness.triggered:
            result.update({"beta": 0.0, "desired_beta": 0.0, "stress": None})
            return result
        if self.reconstruction_anchor is None:
            assert self.readiness.slow_reconstruction is not None
            self.reconstruction_anchor = float(self.readiness.slow_reconstruction)
        assert self.readiness.slow_reconstruction is not None
        stress = self.readiness.slow_reconstruction / max(self.reconstruction_anchor, EPS) - 1.0
        desired = self._desired_beta(stress)
        if not (result["repertoire_ok"] and result["finite"]):
            desired = 0.0
        current = self.beta_at(metrics.step)
        limited = float(np.clip(max(current - self.slew_down, min(current + self.slew_up, desired)), 0.0, self.beta_max))
        self.segment_start_step = int(metrics.step)
        self.segment_end_step = int(metrics.step + self.probe_interval)
        self.segment_start_beta = float(current)
        self.segment_target_beta = limited
        self.last_desired_beta = float(desired)
        self.last_stress = float(stress)
        result.update({"beta": current, "target_beta": limited, "desired_beta": desired, "stress": stress})
        return result


def cosine_controller_class(schedule: str) -> type[GPCTagController]:
    controllers = {
        GPCTagController.schedule_name: GPCTagController,
        CompetenceGPCController.schedule_name: CompetenceGPCController,
    }
    try:
        return controllers[schedule]
    except KeyError as error:
        raise ValueError(f"Unknown cosine schedule: {schedule!r}") from error


def make_controller(
    schedule: str,
    *,
    readiness_config: ReadinessConfig,
    total_steps: int,
    beta_max: float = 1.0,
    ramp_fraction: float = 0.30,
    fixed_step: Optional[int] = None,
) -> GPCTagController:
    """Instantiate one of the four ablation schedules used in Table 2."""
    readiness = ReadinessGate(readiness_config)
    if schedule in ("competence_gpc", "gpc_tag"):
        cls = cosine_controller_class(schedule)
        return cls(
            readiness=readiness,
            total_steps=total_steps,
            beta_max=beta_max,
            ramp_fraction=ramp_fraction,
        )
    if schedule == "never":
        return NeverController(
            readiness=readiness,
            total_steps=total_steps,
            beta_max=0.0,
            ramp_fraction=ramp_fraction,
        )
    if schedule == "fixed0k":
        return FixedOnsetController(
            schedule_name="fixed0k",
            fixed_step=0 if fixed_step is None else int(fixed_step),
            readiness=readiness,
            total_steps=total_steps,
            beta_max=beta_max,
            ramp_fraction=ramp_fraction,
        )
    if schedule == "fixed2ep":
        return FixedOnsetController(
            schedule_name="fixed2ep",
            fixed_step=28_120 if fixed_step is None else int(fixed_step),
            readiness=readiness,
            total_steps=total_steps,
            beta_max=beta_max,
            ramp_fraction=ramp_fraction,
        )
    raise ValueError(f"Unknown schedule: {schedule!r}")
