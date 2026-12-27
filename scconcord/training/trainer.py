"""Unified scConcord trainer supporting scConcord (K=0), scConcord+FI (K=4), matched forks, and Table 2 ablations."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import BatchSampler, DataLoader, Subset

from scconcord.data.views import (
    CursorBatchSampler,
    DeterministicBlockSampler,
    DeterministicPairCollator,
    IndexedRawDataset,
    ParquetBlockRawDataset,
    SparseParquetRawDataset,
    build_value_derangements,
    infonce_with_hard_negatives,
    maybe_build_and_encode_hard_negatives,
    maybe_reset_amp_scale,
    stable_seed,
)
from scconcord.model.backbone import ModelConfig, build_hard_encoder, scModelCL
from scconcord.training.controller import (
    FixedOnsetController,
    GPCTagController,
    NeverController,
    ProbeMetrics,
    ReadinessConfig,
    cosine_controller_class,
    make_controller,
)
from scconcord.training.reconstruction import RECONSTRUCTION_PROTOCOL
from scconcord.training.sentinel import (
    complement_training_indices,
    dataset_fingerprint,
    load_and_validate_manifest,
    prepare_model_inputs,
    python_indices,
    run_sentinel_probe,
)
from scconcord.vocab import (
    GeneVocab,
    append_jsonl,
    atomic_json_write,
    file_sha256,
    set_seed,
    step_masked_mse,
)


def checkpoint_position(
    epoch: int,
    next_batch_index: int,
    steps_per_epoch: int,
    *,
    epoch_complete: bool,
) -> tuple[int, int, bool]:
    if epoch_complete or next_batch_index >= steps_per_epoch:
        return int(epoch + 1), 0, True
    return int(epoch), int(next_batch_index), False


def health_reason(
    *,
    scale: float,
    consecutive_skips: int,
    min_scale: float = 1.0,
    max_skips: int = 64,
) -> Optional[str]:
    if scale < min_scale:
        return f"AMP GradScaler collapsed below {min_scale} (scale={scale})"
    if consecutive_skips >= max_skips:
        return f"Exceeded {max_skips} consecutive skipped optimizer steps"
    return None


def _parse_step_set(raw: str) -> set[int]:
    if not raw.strip():
        return set()
    return {int(tok.strip()) for tok in raw.split(",") if tok.strip()}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train scConcord / scConcord+FI or Table 2 ablation arms.")
    p.add_argument("--config", type=Path, default=None, help="Optional JSON config (e.g. configs/A_scConcord_primary_K0.json)")
    p.add_argument("--arm", default=None, help="Run name / ablation identifier")
    p.add_argument("--panel-type", dest="panel_type", choices=["maxcut", "balanced_random"], default=None,
                   help="Expected partition type; validated against panel .npz metadata if present")
    p.add_argument("--save-dir", "--save_dir", dest="save_dir", type=Path, required=True)
    p.add_argument("--train-path", "--train_path", dest="train_path", type=Path, required=True)
    p.add_argument("--vocab-path", "--vocab_path", dest="vocab_path", type=Path, required=True)
    p.add_argument("--panel-path", "--grn_panel_path", dest="panel_path", type=Path, required=True)
    p.add_argument("--sentinel-manifest", "--sentinel_manifest", dest="sentinel_manifest", type=Path, required=True)
    p.add_argument("--sentinel-cache", "--sentinel_cache", dest="sentinel_cache", type=Path, default=None,
                   help="Optional sparse Parquet cache for sentinel rows; defaults to reading from train_path")
    p.add_argument("--view-sampler", "--view_sampler", dest="view_sampler", choices=["weighted50", "uniform"], default=None)
    p.add_argument("--bio-schedule", "--bio_schedule", dest="bio_schedule", choices=["competence_gpc", "never", "fixed0k", "fixed2ep"], default=None)
    p.add_argument("--hard-negative-k", "--hard_negative_k", dest="hard_negative_k", type=int, choices=[0, 4], default=None)
    p.add_argument("--resume-state", "--resume_state", dest="resume_state", default="",
                   help="Resume an interrupted run of the SAME arm/config (validates matching schedule/sampler/panel/manifest)")
    p.add_argument("--fork-from", dest="fork_from", default="",
                   help="Fork a matched continuation (e.g. Rows A or C from Row B's trainer-state-step94300.pt)")
    p.add_argument("--auto-resume", action="store_true",
                   help="If save_dir/latest-trainer-state.pt exists, automatically resume from it")
    p.add_argument("--save-at-steps", default="",
                   help="Comma-separated step numbers at which to write immutable trainer-state-step<N>.pt snapshots (e.g. 94300)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-iters", "--warmup_iters", dest="warmup_iters", type=int, default=10_000)
    p.add_argument("--cl-warmup-steps", "--cl_warmup_steps", dest="cl_warmup_steps", type=int, default=5_000)
    p.add_argument("--beta-max", "--beta_max", dest="beta_max", type=float, default=1.0)
    p.add_argument("--ramp-fraction", "--ramp_fraction", dest="ramp_fraction", type=float, default=0.30)
    p.add_argument("--perturb-rate", "--grn_perturb_rate", dest="perturb_rate", type=float, default=0.05)
    p.add_argument("--mask-ratio", "--mask_ratio", dest="mask_ratio", type=float, default=0.4)
    p.add_argument("--train-maxseq", "--train_maxseq", dest="train_maxseq", type=int, default=512)
    p.add_argument("--dataset-maxseq", "--dataset_maxseq", dest="dataset_maxseq", type=int, default=8192)
    p.add_argument("--min-cell-size", "--min_cell_size", dest="min_cell_size", type=int, default=50)
    p.add_argument("--probe-interval", "--probe_interval", dest="probe_interval", type=int, default=1_000)
    p.add_argument("--probe-batch-size", "--probe_batch_size", dest="probe_batch_size", type=int, default=128)
    p.add_argument("--readiness-warmup-steps", "--readiness_warmup_steps", dest="readiness_warmup_steps", type=int, default=10_000)
    p.add_argument("--calibration-probes", "--calibration_probes", dest="calibration_probes", type=int, default=5)
    p.add_argument("--fast-ema-decay", "--fast_ema_decay", dest="fast_ema_decay", type=float, default=0.80)
    p.add_argument("--slow-ema-decay", "--slow_ema_decay", dest="slow_ema_decay", type=float, default=0.98)
    p.add_argument("--gpc-significance", "--gpc_significance", dest="gpc_significance", type=float, default=3.0)
    p.add_argument("--gpc-absolute-floor", "--gpc_absolute_floor", dest="gpc_absolute_floor", type=float, default=1.0)
    p.add_argument("--gpc-min-scale", "--gpc_min_scale", dest="gpc_min_scale", type=float, default=0.0)
    p.add_argument("--plateau-window", "--plateau_window", dest="plateau_window", type=int, default=4)
    p.add_argument("--plateau-slope-max", "--plateau_slope_max", dest="plateau_slope_max", type=float, default=0.015)
    p.add_argument("--readiness-patience", "--readiness_patience", dest="readiness_patience", type=int, default=3)
    p.add_argument("--readiness-reconstruction-max-ratio", "--readiness_reconstruction_max_ratio",
                   dest="readiness_reconstruction_max_ratio", type=float, default=0.85)
    p.add_argument("--repertoire-min-ratio", "--repertoire_min_ratio", dest="repertoire_min_ratio", type=float, default=0.80)
    p.add_argument("--hard-negative-encode-chunk", "--hard_negative_encode_chunk", dest="hard_negative_encode_chunk", type=int, default=64)
    p.add_argument("--hard-negative-amp-scale", "--hard_negative_amp_scale", dest="hard_negative_amp_scale", type=float, default=1024.0)
    p.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=2)
    p.add_argument("--prefetch-factor", "--prefetch_factor", dest="prefetch_factor", type=int, default=2)
    p.add_argument("--log-interval", "--log_interval", dest="log_interval", type=int, default=100)
    p.add_argument("--save-state-interval", "--save_state_interval", dest="save_state_interval", type=int, default=5_000)
    p.add_argument("--stop-after-steps", "--stop_after_steps", dest="stop_after_steps", type=int, default=0)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    return p


def parse_args_with_config(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI args with JSON --config defaults (explicit CLI flags take precedence)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre.parse_known_args(argv)

    parser = build_arg_parser()
    if pre_args.config is not None:
        cfg = json.loads(Path(pre_args.config).read_text(encoding="utf-8"))
        valid_dests = {action.dest for action in parser._actions}
        defaults = {
            k.replace("-", "_"): v
            for k, v in cfg.items()
            if k.replace("-", "_") in valid_dests and k.replace("-", "_") != "config"
        }
        parser.set_defaults(**defaults)

    args = parser.parse_args(argv)
    if args.arm is None:
        args.arm = "scconcord_run"
    if args.view_sampler is None:
        args.view_sampler = "weighted50"
    if args.bio_schedule is None:
        args.bio_schedule = "competence_gpc"
    if args.hard_negative_k is None:
        args.hard_negative_k = 0
    return args


def _validate_state_compatibility(
    state: dict[str, Any],
    *,
    mode: str,
    args: argparse.Namespace,
    panel_sha: str,
    manifest_sha: str,
    dataset_rows: int,
    total_steps_planned: int,
) -> None:
    """Validate immutable data/panel/manifest/schedule compatibility before resuming or forking."""
    required_common = (
        ("panel_sha256", panel_sha),
        ("manifest_sha256", manifest_sha),
        ("dataset_rows", dataset_rows),
        ("batch_size", args.batch_size),
        ("view_sampler", args.view_sampler),
        ("seed", args.seed),
        ("total_steps_planned", total_steps_planned),
        ("ramp_fraction", args.ramp_fraction),
    )
    for field, expected in required_common:
        if field not in state:
            raise ValueError(f"Cannot {mode}: checkpoint is missing required compatibility field {field!r}")
        if state[field] != expected:
            raise ValueError(
                f"Cannot {mode}: checkpoint {field}={state[field]!r} disagrees with current {expected!r}"
            )
    if mode == "resume":
        for field, expected in (
            ("bio_schedule", args.bio_schedule),
            ("hard_negative_k", args.hard_negative_k),
        ):
            if field not in state:
                raise ValueError(f"Cannot resume: checkpoint missing field {field!r}")
            if state[field] != expected:
                raise ValueError(
                    f"Cannot resume same arm: checkpoint {field}={state[field]!r} != {expected!r}. "
                    f"Use --fork-from to branch into a different schedule or K."
                )


def train(args: argparse.Namespace) -> dict[str, Any]:
    if args.resume_state and args.fork_from:
        raise ValueError("Specify at most one of --resume-state and --fork-from")
    if args.auto_resume and (args.resume_state or args.fork_from):
        raise ValueError("--auto-resume cannot be combined with explicit --resume-state or --fork-from")
    use_cuda = args.device == "cuda"
    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda) but no GPU is visible")
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    fp16 = use_cuda
    set_seed(args.seed)

    vocab = GeneVocab.from_file(args.vocab_path)
    vocab.validate_special_tokens(("<pad>", "<cls>"), require_contiguous=True)

    panel_data = np.load(args.panel_path, allow_pickle=False)
    panel = panel_data["panel"].astype(np.int8)
    degree = panel_data["degree"].astype(np.float32)
    if len(panel) != len(vocab):
        raise ValueError(f"Panel length {len(panel)} does not match vocabulary size {len(vocab)}")
    if args.panel_type is not None:
        if "panel_type" not in panel_data:
            raise ValueError(
                f"Config requires panel_type={args.panel_type!r}, but {args.panel_path} lacks 'panel_type' metadata"
            )
        actual_panel_type = str(panel_data["panel_type"].item())
        if actual_panel_type != args.panel_type:
            raise ValueError(
                f"Config expects panel_type={args.panel_type!r}, but {args.panel_path} has panel_type={actual_panel_type!r}"
            )
    panel_sha = file_sha256(args.panel_path)

    raw_dataset = ParquetBlockRawDataset(args.train_path)
    ds_fp = dataset_fingerprint(args.train_path)
    full_dataset = IndexedRawDataset(
        raw_dataset,
        min_cell_size=args.min_cell_size,
        dataset_maxseq=args.dataset_maxseq,
        seed=args.seed,
    )
    manifest = load_and_validate_manifest(
        args.sentinel_manifest,
        train_rows=len(full_dataset),
        panel_path=args.panel_path,
        view_sampler=args.view_sampler,
        dataset_sha256=ds_fp["sampled_sha256"],
    )
    manifest_sha = str(manifest["manifest_sha256"])

    gate_indices = np.asarray([item["row_index"] for item in manifest["gate"]], dtype=np.int64)
    audit_indices = np.asarray([item["row_index"] for item in manifest["audit"]], dtype=np.int64)
    panel_audit_indices = np.asarray(manifest.get("panel_audit_rows", []), dtype=np.int64)
    training_indices = complement_training_indices(
        len(full_dataset),
        gate_indices=gate_indices,
        audit_indices=audit_indices,
        panel_audit_indices=panel_audit_indices,
    )
    train_dataset = Subset(full_dataset, python_indices(training_indices))

    if args.sentinel_cache is not None and args.sentinel_cache.is_file():
        sparse_raw = SparseParquetRawDataset(args.sentinel_cache, total_rows=len(full_dataset))
        sentinel_dataset = IndexedRawDataset(
            sparse_raw,
            min_cell_size=args.min_cell_size,
            dataset_maxseq=args.dataset_maxseq,
            seed=args.seed,
        )
    else:
        sentinel_dataset = full_dataset
    gate_dataset = Subset(sentinel_dataset, python_indices(gate_indices))
    audit_dataset = Subset(sentinel_dataset, python_indices(audit_indices)) if len(audit_indices) >= 2 else None

    train_sampler = DeterministicBlockSampler(
        training_indices,
        block_offsets=raw_dataset.block_offsets,
        seed=args.seed,
    )
    base_batch_sampler = BatchSampler(train_sampler, batch_size=args.batch_size, drop_last=True)
    batch_cursor = CursorBatchSampler(base_batch_sampler)
    loader_generator = torch.Generator().manual_seed(args.seed)

    pad_id = int(vocab["<pad>"])
    cls_id = int(vocab["<cls>"])
    pad_value = 0.0
    cls_value = 0.0
    mask_value = -1.0

    train_collator = DeterministicPairCollator(
        vocab_size=len(vocab),
        max_seq_len=args.train_maxseq,
        mask_ratio=args.mask_ratio,
        mask_value=mask_value,
        pad_token_id=pad_id,
        pad_value=pad_value,
        panel=panel,
        perturb_rate=args.perturb_rate,
        view_sampler=args.view_sampler,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=batch_cursor,
        collate_fn=train_collator,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
        generator=loader_generator,
    )
    seeds = manifest["probe_seeds"]
    gate_collator = DeterministicPairCollator(
        vocab_size=len(vocab),
        max_seq_len=args.train_maxseq,
        mask_ratio=args.mask_ratio,
        mask_value=mask_value,
        pad_token_id=pad_id,
        pad_value=pad_value,
        panel=panel,
        perturb_rate=args.perturb_rate,
        view_sampler=args.view_sampler,
        seed=stable_seed(seeds["primary_view"], seeds["primary_mask"], args.view_sampler),
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_write(
        save_dir / "args.json",
        {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "reconstruction_protocol": RECONSTRUCTION_PROTOCOL,
            "panel_sha256": panel_sha,
            "manifest_sha256": manifest_sha,
        },
    )

    model_cfg = ModelConfig(embsize=256, nlayers=6, nheads=8, dropout=0.15, cell_emb_style="cls")
    model = scModelCL(vocab, args=model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16) if use_cuda else None

    steps_per_epoch = batch_cursor.full_length
    total_steps_planned = steps_per_epoch * args.epochs
    readiness_cfg = ReadinessConfig(
        warmup_steps=args.readiness_warmup_steps,
        calibration_probes=args.calibration_probes,
        fast_decay=args.fast_ema_decay,
        slow_decay=args.slow_ema_decay,
        significance_multiplier=args.gpc_significance,
        min_scale=args.gpc_min_scale,
        plateau_window=args.plateau_window,
        plateau_slope_max=args.plateau_slope_max,
        patience=args.readiness_patience,
        reconstruction_max_ratio=args.readiness_reconstruction_max_ratio,
        absolute_gpc_floor=args.gpc_absolute_floor,
        repertoire_min_ratio=args.repertoire_min_ratio,
    )
    controller: GPCTagController = make_controller(
        args.bio_schedule,
        readiness_config=readiness_cfg,
        total_steps=total_steps_planned,
        beta_max=args.beta_max,
        ramp_fraction=args.ramp_fraction,
    )

    total_iter = 0
    optimizer_updates = 0
    skipped_invalid_batches = 0
    hard_negative_steps = 0
    hard_amp_scale_reset = False
    cumulative_beta = 0.0
    start_epoch = 1
    resume_batch_index = 0
    probe_history: list[dict[str, Any]] = []

    own_latest = save_dir / "latest-trainer-state.pt"
    if args.auto_resume and own_latest.is_file():
        state_path = str(own_latest)
        restore_mode = "resume"
    elif args.resume_state:
        state_path = str(args.resume_state)
        restore_mode = "resume"
    elif args.fork_from:
        state_path = str(args.fork_from)
        restore_mode = "fork"
    else:
        state_path = ""
        restore_mode = "fresh"

    if state_path:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        _validate_state_compatibility(
            st,
            mode=restore_mode,
            args=args,
            panel_sha=panel_sha,
            manifest_sha=manifest_sha,
            dataset_rows=len(full_dataset),
            total_steps_planned=total_steps_planned,
        )
        model.load_state_dict(st["model"], strict=True)
        optimizer.load_state_dict(st["optimizer"])
        if scaler is not None and "scaler" in st:
            scaler.load_state_dict(st["scaler"])
        loader_generator.set_state(st["loader_generator_rng"])
        total_iter = int(st["total_iter"])
        optimizer_updates = int(st["optimizer_updates"])
        skipped_invalid_batches = int(st.get("skipped_invalid_batches", 0))
        start_epoch = int(st["next_epoch"])
        resume_batch_index = int(st.get("mid_epoch_next_batch_index", 0))
        hard_negative_steps = int(st.get("hard_negative_steps", 0))
        hard_amp_scale_reset = bool(st.get("hard_amp_scale_reset", False))
        cumulative_beta = float(st.get("cumulative_beta", 0.0))
        probe_history = list(st.get("probe_history_tail", []))
        cstate = st["controller"]
        if restore_mode == "resume":
            sname = cstate.get("schedule_name", args.bio_schedule)
            if sname in ("competence_gpc", "gpc_tag"):
                controller = cosine_controller_class(sname).from_state_dict(cstate)
            elif sname == "never":
                controller = NeverController.from_state_dict(cstate)
            elif sname in ("fixed0k", "fixed2ep"):
                controller = FixedOnsetController.from_state_dict(cstate)
                controller.schedule_name = sname
        elif args.bio_schedule in ("competence_gpc", "gpc_tag"):
            # Matched pre-onset fork (e.g. Row B -> Row A): preserve readiness calibration & streak
            controller = cosine_controller_class(args.bio_schedule).from_state_dict(cstate)
        random.setstate(st["python_rng"])
        np.random.set_state(st["numpy_rng"])
        torch.random.set_rng_state(st["torch_rng"])
        if use_cuda and "cuda_rng" in st:
            torch.cuda.set_rng_state_all(st["cuda_rng"])

    hard_encoder = build_hard_encoder(model, checkpoint_enabled=use_cuda)
    start_step = total_iter
    stop_step = (start_step + args.stop_after_steps) if args.stop_after_steps > 0 else total_steps_planned
    save_at_steps = _parse_step_set(args.save_at_steps)
    online_path = save_dir / "sentinel_online.jsonl"
    metrics_path = save_dir / "metrics.jsonl"

    def save_trainer_state(
        ep_idx: int,
        b_idx: int,
        ep_done: bool,
        target_name: str = "latest-trainer-state.pt",
        *,
        immutable: bool = False,
    ) -> Path:
        dst = save_dir / target_name
        if immutable and dst.exists():
            raise FileExistsError(f"Refusing to overwrite immutable snapshot: {dst}")
        ep_done_eff = bool(ep_done or (b_idx + 1 == steps_per_epoch))
        nxt_ep, nxt_b, _ = checkpoint_position(ep_idx, b_idx + 1, steps_per_epoch, epoch_complete=ep_done_eff)
        payload: dict[str, Any] = {
            "total_iter": total_iter,
            "optimizer_updates": optimizer_updates,
            "skipped_invalid_batches": skipped_invalid_batches,
            "next_epoch": nxt_ep,
            "mid_epoch_next_batch_index": nxt_b,
            "hard_negative_steps": hard_negative_steps,
            "hard_amp_scale_reset": hard_amp_scale_reset,
            "cumulative_beta": cumulative_beta,
            "probe_history_tail": probe_history[-3:],
            "controller": controller.state_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "loader_generator_rng": loader_generator.get_state(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.random.get_rng_state(),
            "arm": args.arm,
            "bio_schedule": args.bio_schedule,
            "hard_negative_k": args.hard_negative_k,
            "view_sampler": args.view_sampler,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "total_steps_planned": total_steps_planned,
            "ramp_fraction": args.ramp_fraction,
            "dataset_rows": len(full_dataset),
            "panel_sha256": panel_sha,
            "manifest_sha256": manifest_sha,
        }
        if scaler is not None:
            payload["scaler"] = scaler.state_dict()
        if use_cuda:
            payload["cuda_rng"] = torch.cuda.get_rng_state_all()
        tmp = save_dir / f"{target_name}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, dst)
        return dst

    def encode_hard_batch(hard_batch: Any) -> torch.Tensor:
        bs, hk, seq_len = hard_batch.genes.shape
        fg = hard_batch.genes.reshape(bs * hk, seq_len)
        fv = hard_batch.values.reshape(bs * hk, seq_len)
        fm = hard_batch.masked_values.reshape(bs * hk, seq_len)
        embs = []
        chunk = args.hard_negative_encode_chunk
        for s in range(0, bs * hk, chunk):
            e = min(s + chunk, bs * hk)
            hi = prepare_model_inputs(
                fg[s:e], fv[s:e], fm[s:e],
                cls_token_id=cls_id, pad_token_id=pad_id, cls_value=cls_value,
            )
            embs.append(F.normalize(hard_encoder(hi[0], hi[1], hi[3]), dim=-1))
        return torch.cat(embs, dim=0).view(bs, hk, -1)

    def run_gate_probe(ep_idx: int) -> None:
        m = run_sentinel_probe(
            model=model,
            dataset=gate_dataset,
            collator=gate_collator,
            batch_size=args.probe_batch_size,
            device=device,
            cls_token_id=cls_id,
            pad_token_id=pad_id,
            cls_value=cls_value,
            mask_value=mask_value,
            degree=degree,
            fp16=fp16,
        )
        obs = controller.observe(
            ProbeMetrics(
                step=total_iter,
                gpc=m["gpc"],
                reconstruction=m["reconstruction"],
                embedding_std=m["embedding_std"],
                embedding_spread=m["embedding_spread"],
                effective_rank=m["effective_rank"],
            )
        )
        rec = {
            "step": total_iter,
            "epoch": ep_idx,
            "schedule": args.bio_schedule,
            **m,
            **{f"controller_{k}": v for k, v in obs.items()},
            "beta_after_probe": controller.beta_at(total_iter),
        }
        probe_history.append(dict(rec))
        probe_history[:] = probe_history[-3:]
        append_jsonl(online_path, rec)

    t0 = time.time()
    consecutive_skips = 0
    last_epoch = start_epoch
    last_batch_index = resume_batch_index
    saved_snapshots: list[str] = []

    for epoch in range(start_epoch, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        start_batch = resume_batch_index if epoch == start_epoch else 0
        batch_cursor.set_start_batch(start_batch)
        model.train()
        agg = {"mlm": 0.0, "mvc": 0.0, "cl": 0.0, "total": 0.0, "n": 0}
        for batch_index, batch in enumerate(train_loader, start=start_batch):
            if total_iter >= stop_step:
                break
            last_epoch = epoch
            last_batch_index = batch_index
            if total_iter <= args.warmup_iters:
                ratio = max(total_iter, 1) / max(args.warmup_iters, 1)
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * ratio

            batch = {
                k: v.to(device, non_blocking=use_cuda)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor) and not k.startswith("_")
            }
            valid_rows = batch["valid"].bool()
            if int(valid_rows.sum().item()) < 2:
                skipped_invalid_batches += 1
                continue
            batch = {
                k: (v[valid_rows] if v.ndim and v.size(0) == valid_rows.size(0) else v)
                for k, v in batch.items()
            }
            inputs_1 = prepare_model_inputs(
                batch["gene_1"], batch["expr_1"], batch["masked_1"],
                cls_token_id=cls_id, pad_token_id=pad_id, cls_value=cls_value,
            )
            inputs_2 = prepare_model_inputs(
                batch["gene_2"], batch["expr_2"], batch["masked_2"],
                cls_token_id=cls_id, pad_token_id=pad_id, cls_value=cls_value,
            )

            use_same_view_neg = total_iter >= args.cl_warmup_steps
            beta_now = float(controller.beta_at(total_iter))
            if scaler is not None and args.hard_negative_k > 0:
                hard_amp_scale_reset = maybe_reset_amp_scale(
                    scaler,
                    beta=beta_now,
                    already_reset=hard_amp_scale_reset,
                    target_scale=args.hard_negative_amp_scale,
                )

            amp_ctx = torch.amp.autocast("cuda", enabled=fp16) if use_cuda else nullcontext()
            with amp_ctx:
                out1 = model(inputs_1[0], inputs_1[1], src_key_padding_mask=inputs_1[3])
                out2 = model(inputs_2[0], inputs_2[1], src_key_padding_mask=inputs_2[3])
                mlm1 = step_masked_mse(out1["mlm_output"], inputs_1[2], inputs_1[1], mask_value)
                mlm2 = step_masked_mse(out2["mlm_output"], inputs_2[2], inputs_2[1], mask_value)
                mvc1 = step_masked_mse(out1["mvc_output"], inputs_1[2], inputs_1[1], mask_value)
                mvc2 = step_masked_mse(out2["mvc_output"], inputs_2[2], inputs_2[1], mask_value)
                reconstruction = mlm1 + mlm2 + mvc1 + mvc2

                if beta_now > 0.0:
                    z1 = F.normalize(out1["cell_emb"], dim=-1)
                    z2 = F.normalize(out2["cell_emb"], dim=-1)
                    built_hard: dict[str, Any] = {}
                    if args.hard_negative_k > 0:
                        def _bh(view: int) -> Any:
                            h = build_value_derangements(
                                batch[f"gene_{view}"],
                                batch[f"expr_{view}"],
                                batch[f"masked_{view}"],
                                pad_token_id=pad_id,
                                mask_value=mask_value,
                                k=args.hard_negative_k,
                                seed=stable_seed(args.seed, "hard", total_iter, view),
                                compute_diagnostics=False,
                            )
                            built_hard[str(view)] = h
                            return h
                        hard_z1 = maybe_build_and_encode_hard_negatives(beta_now, lambda: _bh(1), encode_hard_batch)
                        hard_z2 = maybe_build_and_encode_hard_negatives(beta_now, lambda: _bh(2), encode_hard_batch)
                    else:
                        hard_z1 = hard_z2 = None
                    contrastive, _ = infonce_with_hard_negatives(
                        z1,
                        z2,
                        model.logit_scale,
                        hard_z1=hard_z1,
                        hard_z2=hard_z2,
                        hard_valid1=(built_hard["1"].valid_rows if hard_z1 is not None else None),
                        hard_valid2=(built_hard["2"].valid_rows if hard_z2 is not None else None),
                        use_same_view_negatives=use_same_view_neg,
                    )
                    loss = reconstruction + beta_now * contrastive
                    if built_hard:
                        hard_negative_steps += 1
                else:
                    contrastive = torch.zeros((), device=device)
                    loss = reconstruction

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {total_iter} in {args.arm}")

            if scaler is not None:
                scale_before = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= scale_before
                current_scale = float(scaler.get_scale())
            else:
                loss.backward()
                optimizer.step()
                stepped = True
                current_scale = 1.0

            optimizer_updates += int(stepped)
            consecutive_skips = 0 if stepped else consecutive_skips + 1
            optimizer.zero_grad(set_to_none=True)

            total_iter += 1
            cumulative_beta += beta_now
            agg["mlm"] += float((mlm1 + mlm2).item())
            agg["mvc"] += float((mvc1 + mvc2).item())
            agg["cl"] += float(contrastive.item())
            agg["total"] += float(loss.item())
            agg["n"] += 1

            stop_reason = health_reason(scale=current_scale, consecutive_skips=consecutive_skips)
            if stop_reason:
                save_trainer_state(epoch, batch_index, False)
                raise FloatingPointError(f"Health stop at step {total_iter}: {stop_reason}")

            if total_iter % args.probe_interval == 0:
                run_gate_probe(epoch)
                model.train()

            if total_iter in save_at_steps:
                snap = save_trainer_state(
                    epoch, batch_index, False,
                    target_name=f"trainer-state-step{total_iter}.pt",
                    immutable=True,
                )
                saved_snapshots.append(str(snap))

            if total_iter % args.log_interval == 0 or total_iter == stop_step:
                n = max(agg["n"], 1)
                rec = {
                    "step": total_iter,
                    "epoch": epoch,
                    "mlm": agg["mlm"] / n,
                    "mvc": agg["mvc"] / n,
                    "cl": agg["cl"] / n,
                    "loss": agg["total"] / n,
                    "beta": beta_now,
                    "cumulative_beta": cumulative_beta,
                    "amp_scale": current_scale,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "triggered": bool(controller.readiness.triggered),
                    "trigger_step": controller.readiness.trigger_step,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                append_jsonl(metrics_path, rec)
                print(
                    f"[train] {args.arm} ep={epoch} st={total_iter}/{stop_step} "
                    f"mlm={rec['mlm']:.4f} mvc={rec['mvc']:.4f} cl={rec['cl']:.3f} "
                    f"beta={beta_now:.4f} t={rec['elapsed_s']:.0f}s",
                    flush=True,
                )
                agg = {"mlm": 0.0, "mvc": 0.0, "cl": 0.0, "total": 0.0, "n": 0}

            if total_iter % args.save_state_interval == 0:
                save_trainer_state(epoch, batch_index, False)

        if total_iter >= stop_step:
            break
        save_trainer_state(epoch, steps_per_epoch - 1, True)

    full_budget_reached = (
        args.stop_after_steps == 0
        and (total_iter + skipped_invalid_batches) >= total_steps_planned
    )
    if full_budget_reached:
        model_path = save_dir / f"model-ep{args.epochs}.pt"
        if own_latest.is_file():
            own_latest.unlink()
    else:
        model_path = save_dir / f"checkpoint-step{total_iter}.pt"
        save_trainer_state(last_epoch, last_batch_index, False)

    tmp_m = model_path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), tmp_m)
    os.replace(tmp_m, model_path)

    audit_final: Optional[dict[str, float]] = None
    if audit_dataset is not None:
        audit_final = run_sentinel_probe(
            model=model,
            dataset=audit_dataset,
            collator=gate_collator,
            batch_size=args.probe_batch_size,
            device=device,
            cls_token_id=cls_id,
            pad_token_id=pad_id,
            cls_value=cls_value,
            mask_value=mask_value,
            degree=degree,
            fp16=fp16,
        )
        atomic_json_write(save_dir / "sentinel_audit_final.json", {"step": total_iter, **audit_final})

    summary = {
        "complete": bool(full_budget_reached),
        "arm": args.arm,
        "bio_schedule": args.bio_schedule,
        "hard_negative_k": args.hard_negative_k,
        "view_sampler": args.view_sampler,
        "seed": args.seed,
        "start_step": start_step,
        "total_iter": total_iter,
        "total_steps_planned": total_steps_planned,
        "optimizer_updates": optimizer_updates,
        "skipped_invalid_batches": skipped_invalid_batches,
        "hard_negative_steps": hard_negative_steps,
        "triggered": bool(controller.readiness.triggered),
        "trigger_step": controller.readiness.trigger_step,
        "final_beta": float(controller.beta_at(total_iter)),
        "cumulative_beta": round(cumulative_beta, 3),
        "saved_snapshots": saved_snapshots,
        "elapsed_seconds": round(time.time() - t0, 2),
        "model_path": str(model_path),
        "model_sha256": file_sha256(model_path),
    }
    atomic_json_write(save_dir / "training_complete.json", summary)
    return summary


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args_with_config(argv)
    if args.device == "cuda" and torch.cuda.is_available():
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            summary = train(args)
    else:
        summary = train(args)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
