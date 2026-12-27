"""End-to-end CPU smoke test for build_partition -> build_sentinel_manifest -> trainer (K=0 and K=4)."""

from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scconcord.data.partition import (
    build_balanced_random_partition,
    build_coexpression_graph,
    build_maxcut_partition,
)
from scconcord.data.views import ParquetBlockRawDataset
from scconcord.training.sentinel import (
    build_sentinel_manifest,
    materialize_config_manifest,
    write_sentinel_cache,
)
from scconcord.training.trainer import parse_args_with_config, train
from scconcord.vocab import atomic_json_write


def test_all_eight_paper_configs_parse_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    configs_dir = repo_root / "configs"
    expected = {
        "A_scConcord_primary_K0.json": ("competence_gpc", 0, "weighted50", 1.0),
        "B_scConcord_FI_K4.json": ("competence_gpc", 4, "weighted50", 1.0),
        "C_wo_CL_beta0.json": ("never", 0, "weighted50", 0.0),
        "D_immediate_0k.json": ("fixed0k", 4, "weighted50", 1.0),
        "E_early_2ep.json": ("fixed2ep", 4, "weighted50", 1.0),
        "F_wo_weighted50.json": ("competence_gpc", 4, "uniform", 1.0),
        "G_wo_MaxCut.json": ("competence_gpc", 4, "weighted50", 1.0),
        "H_simple_joint.json": ("fixed2ep", 0, "uniform", 1.0),
    }
    for fname, (sched, hk, sampler, bmax) in expected.items():
        args = parse_args_with_config(
            [
                "--config", str(configs_dir / fname),
                "--save-dir", "runs/test",
                "--train-path", "data/train.parquet",
                "--vocab-path", "data/vocab.json",
                "--panel-path", "assets/panel.npz",
                "--sentinel-manifest", "assets/manifest.json",
            ]
        )
        assert args.bio_schedule == sched
        assert args.hard_negative_k == hk
        assert args.view_sampler == sampler
        assert args.beta_max == bmax


@pytest.mark.parametrize("hard_k,schedule", [(0, "competence_gpc"), (4, "fixed0k")])
def test_end_to_end_cpu_training_smoke_snapshot_and_fork(tmp_path: Path, hard_k: int, schedule: str) -> None:
    rng = np.random.default_rng(123)
    vocab_size = 80
    vocab = {f"G{i}": i for i in range(vocab_size - 3)}
    vocab["<pad>"] = vocab_size - 3
    vocab["<cls>"] = vocab_size - 2
    vocab["<eoc>"] = vocab_size - 1
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")

    n_cells = 60
    genes_col, expr_col = [], []
    cells_for_graph = []
    for _ in range(n_cells):
        g = np.sort(rng.choice(vocab_size - 3, size=60, replace=False)).astype(np.int64)
        e = rng.uniform(0.5, 5.0, size=60).astype(np.float32)
        genes_col.append(g.tolist())
        expr_col.append(e.tolist())
        cells_for_graph.append({"genes": g, "exprs": e, "valid": 1})

    train_path = tmp_path / "train_data.parquet"
    pq.write_table(pa.table({"genes": genes_col, "expressions": expr_col}), train_path)

    # Verify ParquetBlockRawDataset is picklable for multiprocessing 'spawn' workers
    raw_ds = ParquetBlockRawDataset(train_path)
    restored_ds = pickle.loads(pickle.dumps(raw_ds))
    assert len(restored_ds) == n_cells

    build_rows = np.arange(20, dtype=np.int64)
    src, dst, weight, degree = build_coexpression_graph(
        cells_for_graph[:20], vocab_size=vocab_size, top_genes_per_cell=20, topk_neighbors=8, min_cell_size=20
    )
    panel_art = build_maxcut_partition(
        vocab_size, src, dst, weight, degree=degree, seed=42, panel_build_rows=build_rows
    )
    panel_path = tmp_path / "maxcut.npz"
    panel_art.save_npz(panel_path)

    manifest = build_sentinel_manifest(
        train_path=train_path,
        panel_path=panel_path,
        view_sampler="weighted50",
        candidate_size=16,
        gate_size=4,
        audit_size=4,
        panel_audit_size=4,
        selection_seed=42,
    )
    # Strictly disjoint from panel_build_rows
    assert np.intersect1d(build_rows, np.asarray(manifest["panel_audit_rows"])).size == 0
    manifest_path = tmp_path / "manifest.json"
    atomic_json_write(manifest_path, manifest)

    # Test sentinel cache materialization + config manifest rebinding
    cache_path = tmp_path / "sentinel_rows.parquet"
    cache_meta = write_sentinel_cache(train_path, manifest, cache_path)
    assert cache_meta["num_rows"] == 8

    rand_panel = build_balanced_random_partition(
        vocab_size, reference_panel=panel_art.panel, src=src, dst=dst, weight=weight, degree=degree, seed=42
    )
    rand_path = tmp_path / "random.npz"
    rand_panel.save_npz(rand_path)
    rebound = materialize_config_manifest(manifest, panel_path=rand_path, view_sampler="uniform")
    assert rebound["panel_audit_rows"] == manifest["panel_audit_rows"]
    assert rebound["view_sampler"] == "uniform"

    # Reject panel_type mismatch
    bad_args = parse_args_with_config(
        [
            "--arm", "bad_panel_type",
            "--panel-type", "balanced_random",
            "--save-dir", str(tmp_path / "bad_run"),
            "--train-path", str(train_path),
            "--vocab-path", str(vocab_path),
            "--panel-path", str(panel_path),
            "--sentinel-manifest", str(manifest_path),
            "--view-sampler", "weighted50",
            "--bio-schedule", "never",
            "--hard-negative-k", "0",
            "--device", "cpu",
        ]
    )
    with pytest.raises(ValueError, match="panel_type"):
        train(bad_args)

    save_dir = tmp_path / f"run_k{hard_k}"
    args = parse_args_with_config(
        [
            "--arm", f"smoke_k{hard_k}",
            "--panel-type", "maxcut",
            "--save-dir", str(save_dir),
            "--train-path", str(train_path),
            "--vocab-path", str(vocab_path),
            "--panel-path", str(panel_path),
            "--sentinel-manifest", str(manifest_path),
            "--sentinel-cache", str(cache_path),
            "--view-sampler", "weighted50",
            "--bio-schedule", schedule,
            "--hard-negative-k", str(hard_k),
            "--epochs", "1",
            "--batch-size", "4",
            "--train-maxseq", "16",
            "--probe-interval", "2",
            "--probe-batch-size", "4",
            "--readiness-warmup-steps", "0",
            "--calibration-probes", "2",
            "--num-workers", "0",
            "--log-interval", "1",
            "--save-at-steps", "2",
            "--stop-after-steps", "2",
            "--device", "cpu",
        ]
    )
    summary = train(args)
    assert summary["total_iter"] == 2
    assert summary["complete"] is False
    assert (save_dir / "checkpoint-step2.pt").is_file()
    assert not (save_dir / "model-ep1.pt").is_file()
    assert (save_dir / "trainer-state-step2.pt").is_file()
    assert (save_dir / "sentinel_online.jsonl").is_file()
    assert (save_dir / "sentinel_audit_final.json").is_file()
    if hard_k == 4:
        assert summary["hard_negative_steps"] >= 1

    # Test matched fork from immutable step-2 snapshot into beta=0 schedule
    fork_dir = tmp_path / f"fork_k{hard_k}"
    fork_args = parse_args_with_config(
        [
            "--arm", f"fork_never_{hard_k}",
            "--panel-type", "maxcut",
            "--save-dir", str(fork_dir),
            "--train-path", str(train_path),
            "--vocab-path", str(vocab_path),
            "--panel-path", str(panel_path),
            "--sentinel-manifest", str(manifest_path),
            "--sentinel-cache", str(cache_path),
            "--fork-from", str(save_dir / "trainer-state-step2.pt"),
            "--view-sampler", "weighted50",
            "--bio-schedule", "never",
            "--hard-negative-k", "0",
            "--epochs", "1",
            "--batch-size", "4",
            "--train-maxseq", "16",
            "--probe-interval", "2",
            "--probe-batch-size", "4",
            "--num-workers", "0",
            "--stop-after-steps", "1",
            "--device", "cpu",
        ]
    )
    fork_summary = train(fork_args)
    assert fork_summary["start_step"] == 2
    assert fork_summary["total_iter"] == 3
    assert fork_summary["final_beta"] == 0.0

    # Verify immutable snapshot refuses overwrite when saving at step 2 again
    with pytest.raises(FileExistsError, match="immutable snapshot"):
        train(args)

    # Verify --auto-resume cannot combine with explicit --fork-from
    bad_combo = parse_args_with_config(
        [
            "--arm", "bad_combo",
            "--panel-type", "maxcut",
            "--save-dir", str(fork_dir),
            "--train-path", str(train_path),
            "--vocab-path", str(vocab_path),
            "--panel-path", str(panel_path),
            "--sentinel-manifest", str(manifest_path),
            "--fork-from", str(save_dir / "trainer-state-step2.pt"),
            "--auto-resume",
            "--view-sampler", "weighted50",
            "--bio-schedule", "never",
            "--hard-negative-k", "0",
            "--device", "cpu",
        ]
    )
    with pytest.raises(ValueError, match="--auto-resume"):
        train(bad_combo)
