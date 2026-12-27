# scConcord

**Beyond Gene Reconstruction: Learning Cell Representations through Complementary Transcriptomic Views**

[Jiaqi Xiong](https://github.com/kikixiong)<sup>1,&dagger;</sup>, Yuntao Hu<sup>2,&dagger;</sup>, Yu Zheng<sup>3</sup>, Yifei Shi<sup>4</sup>, Xinyue Guo<sup>1</sup>, Jiaxin Qi<sup>5,*</sup>

<sup>1</sup>University of Oxford &nbsp;&middot;&nbsp; <sup>2</sup>Tongji University &nbsp;&middot;&nbsp; <sup>3</sup>Hunan University &nbsp;&middot;&nbsp; <sup>4</sup>University of Cambridge &nbsp;&middot;&nbsp; <sup>5</sup>Computer Network Information Center, Chinese Academy of Sciences  
<sup>&dagger;</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>*</sup>Corresponding author: [jxqi@cnic.cn](mailto:jxqi@cnic.cn)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Release](https://img.shields.io/badge/Release-v1.0.0--ismb2027-green.svg)](https://github.com/kikixiong/scConcord/releases/tag/v1.0.0-ismb2027)

---

## Overview

Single-cell transcriptomic foundation models are typically pretrained via masked expression reconstruction, which captures gene&ndash;gene dependencies but does not directly optimize pairwise whole-cell embedding geometry for frozen downstream tasks. **scConcord** augments a 6-layer masked expression Transformer (MLM + MVC) with three transcriptome-aware contrastive components:

1. **Co-expression-guided complementary gene panels**: partitions the 60,697-token gene vocabulary into two nearly balanced disjoint panels using weighted-degree greedy MaxCut on a 50,000-cell co-occurrence graph, with batch-shared panel flips ($p=0.05$).
2. **Mixed expression-aware sampling (`weighted50`)**: pairs uniform and expression-weighted gene subsampling without replacement (capped at 512 genes per view), improving annotation under both weighted and uniform test protocols.
3. **Reconstruction-gated delayed contrastive onset**: monitors held-out composite reconstruction (MLM + MVC), cross-view discriminability (GPC), plateau slope, and representation repertoire on a disjoint sentinel cohort before smoothly ramping contrastive weight $\beta(t)$ via a half-cosine schedule over $R=\min(\operatorname{round}(0.30\,T),\,T-t^\star)$ steps.

- **Primary configuration &mdash; `scConcord` ($K=0$, 11.5 h on 1&times; RTX 3090)**: matches the wall-clock cost of continued reconstruction while improving ten-dataset macro frozen linear accuracy (9/10 datasets under both protocols), class-balanced macro-F1 (10/10), and $<1\%$ rare-class recall (10/10), and retaining stronger Han hESC regulatory attention ranking.
- **Optional anti-shortcut extension &mdash; `scConcord+FI` ($K=4$, $\approx 43$ h single-GPU equivalent)**: adds $K=4$ fixed-identity Sattolo value-derangement negatives per view, raising retrieval by $+7.8$ to $+10.9$ percentage points on unseen partial and within-cell quartile expression swaps while maintaining matched annotation and regulatory-ranking performance. *(In the historical manuscript run, Row B transitioned from a dual-GPU prefix at steps 0&ndash;47.2k to single-GPU efficient-attention continuation, and Rows A and C forked directly from its 94,300-step pre-onset trainer state; single-GPU end-to-end training and matched 94.3k branching are both supported below.)*

---

## Summary of Main Results

### Ten-Dataset Frozen Cell-Type Annotation (5 Shared Splits, Seeds 42&ndash;46)

| Variant (MLM+MVC, 140.6k steps) | Onset | GPU Hrs | w512 $k$-NN | w512 Lin | w512 F1 | w512 Rare | u512 $k$-NN | u512 Lin | u512 F1 | u512 Rare |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. `scConcord` (Primary, $K=0$)** | 95k (gate) | 11.5 | 79.32 | **82.20** | **71.43** | **53.97** | 75.26 | **78.64** | **65.57** | **46.56** |
| **B. `scConcord+FI` (Optional, $K=4$)** | 95k (gate) | ~43.0 | 79.24 | 82.00 | 71.40 | 53.47 | 75.07 | 78.41 | 65.44 | 45.82 |
| C. w/o CL ($\beta=0$, recon only) | Never | 11.5 | **79.80** | 81.00 | 67.79 | 45.32 | **75.39** | 77.38 | 61.65 | 37.62 |
| D. Immediate CL ($0$k, $K=4$) | 0k (fixed) | 107.5 | 78.58 | 80.93 | 68.82 | 49.85 | 74.22 | 77.53 | 63.01 | 42.53 |
| E. Early CL ($2$-ep, $K=4$) | 28.1k (fixed) | 89.0 | 78.74 | 81.60 | 70.42 | 51.43 | 74.41 | 78.19 | 64.81 | 44.76 |
| F. w/o `weighted50` (uniform, $K=4$) | 104k (gate) | 36.7 | 78.43 | 81.09 | 68.54 | 47.01 | 73.76 | 77.72 | 63.45 | 41.70 |
| G. w/o MaxCut (random, $K=4$) | 90k (gate) | 46.4 | 78.93 | 81.60 | 70.27 | 51.75 | 74.80 | 78.30 | 64.68 | 44.77 |
| H. Simple joint baseline ($K=0$) | 28.1k (fixed) | 11.4 | 77.70 | 80.18 | 66.92 | 44.32 | 73.40 | 76.92 | 62.05 | 39.89 |
| *SCBenchmark (reference)* | &mdash; | &mdash; | 79.83 | 81.07 | 69.55 | 49.94 | 75.07 | 77.31 | 62.97 | 41.62 |

### Unseen Expression-Swap Diagnostics & Han hESC GRN Attention Ranking

| Variant | Swap-50% R@1 ($m$) | Quartile-Swap R@1 ($m$) | Han GRN ZS-Full AUPRC | Han GRN ZS EPR | Han GRN HO-Sel AUPRC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **A. `scConcord` (Primary, $K=0$)** | 84.4% ($+0.047$) | 88.4% ($+0.052$) | **0.0656** | **3.03** | **0.0933** |
| **B. `scConcord+FI` (Optional, $K=4$)** | **95.3%** ($+0.082$) | **97.9%** ($+0.086$) | 0.0640 | 2.83 | 0.0928 |
| C. w/o CL ($\beta=0$, recon only) | 77.6% ($+0.003$) | 81.8% ($+0.003$) | 0.0524 | 1.56 | 0.0691 |
| D. Immediate CL ($0$k, $K=4$) | 96.0% ($+0.103$) | 97.6% ($+0.090$) | 0.0302 | 0.54 | 0.0503 |
| G. w/o MaxCut (random, $K=4$) | 95.3% ($+0.083$) | 96.8% ($+0.079$) | 0.0503 | 0.77 | 0.0660 |

---

## Repository Structure

```text
scConcord/
├── configs/                         # Exact JSON configs matching Table 2 Rows A-H
│   ├── A_scConcord_primary_K0.json
│   ├── B_scConcord_FI_K4.json
│   ├── C_wo_CL_beta0.json
│   ├── D_immediate_0k.json
│   ├── E_early_2ep.json
│   ├── F_wo_weighted50.json
│   ├── G_wo_MaxCut.json
│   └── H_simple_joint.json
├── scconcord/
│   ├── vocab.py                     # GeneVocab, masked MSE loss, deterministic seeding
│   ├── model/backbone.py            # 6L Transformer scModel, scModelCL, strict FrozenEncoder
│   ├── data/partition.py            # Co-expression graph, greedy MaxCut, held-out cut audit
│   ├── data/views.py                # Complementary pair collator, weighted50, Sattolo derangements, InfoNCE
│   ├── training/reconstruction.py   # Composite MLM+MVC masked reconstruction metric
│   ├── training/controller.py       # ReadinessGate, CompetenceGPC / Never / FixedOnset controllers
│   ├── training/sentinel.py         # Stratified sentinel manifests, cache builder, no-grad probe
│   ├── training/trainer.py          # Unified FP16/CPU trainer with exact step snapshots & fork/resume
│   ├── eval/annotation.py           # 5-seed k-NN & linear probes, Macro-F1, Rare Recall, PCA-256
│   ├── eval/perturb.py              # Unseen Swap-50/25/10%, Quartile-Swap, Order-Only diagnostics
│   └── eval/grn_han.py              # Zero-leakage Han hESC QK-attention & 50/50 Ridge head selection
├── scripts/                         # Executable CLI entrypoints
│   ├── build_partition.py
│   ├── build_sentinel_manifest.py
│   ├── prepare_han_hesc.py
│   ├── train.py
│   ├── eval_annotation.py
│   ├── eval_perturb.py
│   ├── eval_grn_han.py
│   ├── eval_maxcut.py
│   └── replay_controller.py
└── tests/                           # Self-contained CPU unit tests (no external data required)
```

---

## Installation

Python 3.10+ and **PyTorch 2.3+** are required (for `torch.nn.attention.sdpa_kernel` and `torch.amp.GradScaler`).

```bash
git clone https://github.com/kikixiong/scConcord.git
cd scConcord
pip install -e ".[dev]"
```

For authoritative Han hESC preprocessing and BenGRN 1.2.4 legacy zero-shot AUPRC/EPR scoring (optional; upstream `bengrn==1.2.4` is distributed separately under GPL-3.0 and requires **NumPy `<2.4`** because it calls `np.trapz`):

```bash
pip install -e ".[grn]"
```

Verify your installation immediately with the CPU unit-test suite (runs in seconds with no external data):

```bash
pytest -v
```

---

## Data Preparation

All datasets are publicly available:

- **Pretraining corpus & gene vocabulary**: Constructed from [CELLxGENE](https://cellxgene.cziscience.com/) using the 60,697-token vocabulary (`vocab.json`, `<pad>=60694`, `<cls>=60695`, `<eoc>=60696`) following [SCBenchmark](https://github.com/simpleshinobu/scbenchmark) (Qi *et al.*, 2025). Store training cells as Parquet (`genes` and `expressions` list columns) or contiguous sharded Parquet files (`<train_path_stem>_split/combined_data_0.parquet`, ...).
- **Downstream annotation benchmarks**: The ten cell-type annotation datasets (`Multiple_Sclerosis`, `Myeloid`, `pancread`, `lupus`, `dengue`, `ircolitis`, `leptomeningeal`, `myasthenia`, `scanorama`, `scfoundation`) prepared as `<dataset>_data.pt` files following [SCBenchmark](https://github.com/simpleshinobu/scbenchmark).
- **Han hESC GRN benchmark**: Download the Han hESC expression CSV and hESC intersection ground-truth edge TSV via [BenGRN](https://github.com/jkobject/bengrn) (`bengrn==1.2.4`; Kalfon *et al.*, 2025; McCalla *et al.*, 2023), then run:

```bash
python scripts/prepare_han_hesc.py \
  --expression-csv data/han_raw/ExpressionData.csv.gz \
  --gt-edges-tsv data/han_raw/hESC_GT_edges.tsv \
  --vocab-path data/vocab.json \
  --out-dir data/han_hesc_prepared
```

---

## Reproducing Experiments

### 1. Build Co-expression MaxCut & Balanced Random Partitions

Builds the 50,000-cell co-expression graph and persists `panel_build_rows` inside both `.npz` files so downstream held-out cohorts automatically exclude all construction cells:

```bash
python scripts/build_partition.py \
  --train-path data/train_data.parquet \
  --vocab-path data/vocab.json \
  --out-maxcut assets/maxcut_panel.npz \
  --out-random assets/balanced_random_seed42.npz \
  --n-cells 50000 --top-genes 100 --topk-neighbors 64 --seed 42
```

### 2. Build Stratified Held-Out Sentinel Manifests & Cache

Reserves **2,048** gate cells, **2,048** audit cells, and **10,000** partition-audit cells strictly disjoint from `panel_build_rows` (leaving `1,799,684` optimization rows = `140,600` steps across 10 epochs at batch size 128), and optionally materializes `assets/sentinel_rows.parquet`:

```bash
# Primary manifest: MaxCut + weighted50 (Rows A, B, C, D, E)
python scripts/build_sentinel_manifest.py \
  --train-path data/train_data.parquet \
  --panel-path assets/maxcut_panel.npz \
  --output assets/manifest_maxcut_weighted50.json \
  --view-sampler weighted50 \
  --gate-size 2048 --audit-size 2048 --panel-audit-size 10000 \
  --write-sentinel-cache assets/sentinel_rows.parquet

# Re-bind the exact same held-out rows to the other three (panel, sampler) pairs (Rows F, G, H)
python scripts/build_sentinel_manifest.py --base-manifest assets/manifest_maxcut_weighted50.json \
  --panel-path assets/maxcut_panel.npz --view-sampler uniform --output assets/manifest_maxcut_uniform.json
python scripts/build_sentinel_manifest.py --base-manifest assets/manifest_maxcut_weighted50.json \
  --panel-path assets/balanced_random_seed42.npz --view-sampler weighted50 --output assets/manifest_random_weighted50.json
python scripts/build_sentinel_manifest.py --base-manifest assets/manifest_maxcut_weighted50.json \
  --panel-path assets/balanced_random_seed42.npz --view-sampler uniform --output assets/manifest_random_uniform.json
```

### 3. Pretraining (`scConcord`, `scConcord+FI`, and Table 2 Ablations)

**Option 1 &mdash; Stand-alone primary `scConcord` ($K=0$, Table 2 Row A, ~11.5 h on 1&times; RTX 3090):**

```bash
python scripts/train.py \
  --config configs/A_scConcord_primary_K0.json \
  --train-path data/train_data.parquet \
  --vocab-path data/vocab.json \
  --panel-path assets/maxcut_panel.npz \
  --sentinel-manifest assets/manifest_maxcut_weighted50.json \
  --sentinel-cache assets/sentinel_rows.parquet \
  --save-dir runs/A_scConcord_primary_K0
```

**Option 2 &mdash; Exact 94,300-step matched pre-onset fork (Table 2 Rows B &rarr; A and C):**

```bash
# Step 1: Train Row B (scConcord+FI, K=4) while saving an immutable 94,300-step pre-onset snapshot
python scripts/train.py \
  --config configs/B_scConcord_FI_K4.json \
  --train-path data/train_data.parquet --vocab-path data/vocab.json \
  --panel-path assets/maxcut_panel.npz --sentinel-manifest assets/manifest_maxcut_weighted50.json \
  --sentinel-cache assets/sentinel_rows.parquet --save-at-steps 94300 \
  --save-dir runs/B_scConcord_FI_K4

# Step 2: Fork Row A (K=0) and Row C (beta=0) directly from the exact 94,300-step trainer state
python scripts/train.py --config configs/A_scConcord_primary_K0.json \
  --fork-from runs/B_scConcord_FI_K4/trainer-state-step94300.pt \
  --train-path data/train_data.parquet --vocab-path data/vocab.json \
  --panel-path assets/maxcut_panel.npz --sentinel-manifest assets/manifest_maxcut_weighted50.json \
  --sentinel-cache assets/sentinel_rows.parquet --save-dir runs/A_fork_from_94300

python scripts/train.py --config configs/C_wo_CL_beta0.json \
  --fork-from runs/B_scConcord_FI_K4/trainer-state-step94300.pt \
  --train-path data/train_data.parquet --vocab-path data/vocab.json \
  --panel-path assets/maxcut_panel.npz --sentinel-manifest assets/manifest_maxcut_weighted50.json \
  --sentinel-cache assets/sentinel_rows.parquet --save-dir runs/C_fork_from_94300
```

To reproduce Rows D&ndash;H end-to-end from step 0, pair each config in [`configs/`](configs/) with its matching panel and bound manifest (Row D/E: `manifest_maxcut_weighted50.json`; Row F: `manifest_maxcut_uniform.json`; Row G: `balanced_random_seed42.npz` + `manifest_random_weighted50.json`; Row H: `balanced_random_seed42.npz` + `manifest_random_uniform.json`). Note that `cl_warmup_steps=5000` activates same-view negatives from step 5,000 onward (affecting only steps 0&ndash;4,999 of Row D).

### 4. Evaluation

**Ten-dataset frozen cell-type annotation & split-fitted PCA-256 baseline (Tables 1 & 2, Supp. Tables S6&ndash;S10):**

```bash
# On CUDA, set CUBLAS_WORKSPACE_CONFIG=:4096:8 before process startup for deterministic linear probes
CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/eval_annotation.py \
  --mode encoder \
  --checkpoint runs/A_scConcord_primary_K0/model-ep10.pt \
  --vocab-path data/vocab.json \
  --data-dir data/annotation_benchmarks \
  --protocols weighted512,uniform512,weighted256 \
  --trust-scbenchmark-pt \
  --out-dir runs/eval/A_scConcord_primary_K0

# Split-fitted PCA-256 reference baseline (no checkpoint required)
python scripts/eval_annotation.py \
  --mode pca256 \
  --vocab-path data/vocab.json \
  --data-dir data/annotation_benchmarks \
  --protocols weighted512,uniform512 \
  --trust-scbenchmark-pt \
  --out-dir runs/eval/pca256
```

**Unseen expression-value perturbation diagnostics (Table 3):**

```bash
python scripts/eval_perturb.py \
  --checkpoint runs/B_scConcord_FI_K4/model-ep10.pt \
  --vocab-path data/vocab.json \
  --sentinel-manifest assets/manifest_maxcut_weighted50.json \
  --sentinel-cache assets/sentinel_rows.parquet \
  --panel-path assets/maxcut_panel.npz \
  --output runs/eval/B_scConcord_FI_K4/shortcut_diagnostics.json
```
*(You may also pass `--train-path data/train_data.parquet` directly instead of `--sentinel-cache`.)*

**Zero-leakage Han hESC GRN QK-attention ranking (Table 4 & Supp. Table S5):**

```bash
python scripts/eval_grn_han.py \
  --checkpoint runs/A_scConcord_primary_K0/model-ep10.pt \
  --vocab-path data/vocab.json \
  --han-prepare-dir data/han_hesc_prepared \
  --include-coexpr-baselines \
  --require-bengrn \
  --device cpu \
  --out-dir runs/eval/grn_han/A_scConcord_primary_K0
```

**Held-out sparse co-expression cut preservation audit (Supp. Section S4.5):**

```bash
python scripts/eval_maxcut.py \
  --train-path data/train_data.parquet \
  --sentinel-manifest assets/manifest_maxcut_weighted50.json \
  --maxcut-panel assets/maxcut_panel.npz \
  --random-panel assets/balanced_random_seed42.npz \
  --max-cells 5000 \
  --output runs/eval/maxcut_heldout_cut_preservation.json
```

**Offline counterfactual controller replay (Supp. Table S4):**

```bash
python scripts/replay_controller.py \
  --sentinel-jsonl runs/B_scConcord_FI_K4/sentinel_online.jsonl \
  --output runs/eval/controller_counterfactual_replay.json
```

---

## Release Scope

This release (`v1.0.0-ismb2027`) provides the complete training, partitioning, sentinel gating + independent audit evaluation, matched-fork, counterfactual controller replay, and downstream evaluation codebase for all same-family `scConcord` / `scConcord+FI` variants (Rows A&ndash;H), the split-fitted `PCA-256` baseline, unseen expression-swap diagnostics, Han hESC QK-attention + co-expression GRN evaluation, and held-out MaxCut cut-preservation audits. External foundation-model baselines (`scGPT`, `Geneformer V2-104M`) use their respective upstream repositories and checkpoints on the identical `uniform512` candidate samples.

---

## Acknowledgements

The Transformer backbone specification, gene vocabulary, and downstream cell-type annotation benchmarks build on **SCBenchmark** ([simpleshinobu/scbenchmark](https://github.com/simpleshinobu/scbenchmark); Qi *et al.*, 2025). The Han hESC regulatory network benchmark uses **BenGRN** ([jkobject/bengrn](https://github.com/jkobject/bengrn); Kalfon *et al.*, 2025; McCalla *et al.*, 2023). This work was supported by the Strategic Priority Research Program of the Chinese Academy of Sciences under Grant No. XDA0460205.

---

## License

This repository is released under the [MIT License](LICENSE). Optional upstream evaluation dependencies such as `bengrn==1.2.4` are installed separately and remain governed by their own licenses.

---

## Citation

If you find **scConcord** useful in your research, please cite:

```bibtex
@article{xiong2027scconcord,
  title   = {Beyond Gene Reconstruction: Learning Cell Representations through Complementary Transcriptomic Views},
  author  = {Xiong, Jiaqi and Hu, Yuntao and Zheng, Yu and Shi, Yifei and Guo, Xinyue and Qi, Jiaxin},
  journal = {Bioinformatics},
  year    = {2027},
  note    = {ISMB/ECCB 2027 Proceedings (submitted)}
}
```
