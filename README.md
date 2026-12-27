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

1. **Co-expression-guided complementary gene panels**: partitions the gene vocabulary into two nearly balanced disjoint panels using weighted-degree greedy MaxCut on a cell co-occurrence graph, with batch-shared panel flips ($p=0.05$).
2. **Mixed expression-aware sampling (`weighted50`)**: pairs uniform and expression-weighted gene subsampling without replacement (capped at 512 genes per view), improving performance under both weighted and uniform test protocols.
3. **Reconstruction-gated delayed contrastive onset**: monitors held-out composite reconstruction (MLM + MVC), cross-view discriminability (GPC), plateau slope, and representation repertoire on a disjoint sentinel cohort before smoothly ramping contrastive weight $\beta(t)$ via a half-cosine schedule.

- **Primary configuration &mdash; `scConcord` ($K=0$, 11.5 h on 1&times; RTX 3090)**: matches the wall-clock cost of continued reconstruction while improving frozen linear accuracy, class-balanced macro-F1, and $<1\%$ rare-class recall across all 10 annotation benchmarks and retaining stronger Han hESC regulatory attention ranking.
- **Optional anti-shortcut extension &mdash; `scConcord+FI` ($K=4$, $\approx 43$ h)**: adds $K=4$ fixed-identity Sattolo value-derangement negatives per view, raising retrieval by $+7.8$ to $+10.9$ percentage points on unseen partial and within-cell quartile expression swaps while maintaining matched annotation and regulatory-ranking performance.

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
│   ├── training/sentinel.py         # Stratified sentinel manifest & no-grad sentinel probe
│   ├── training/trainer.py          # Unified FP16/CPU trainer with rolling state resume
│   ├── eval/annotation.py           # 5-seed k-NN & linear probes, Macro-F1, Rare Recall, PCA-256
│   ├── eval/perturb.py              # Unseen Swap-50/25/10%, Quartile-Swap, Order-Only diagnostics
│   └── eval/grn_han.py              # Zero-leakage Han hESC QK-attention & 50/50 Ridge head selection
├── scripts/                         # Executable CLI wrappers
│   ├── build_partition.py
│   ├── build_sentinel_manifest.py
│   ├── train.py
│   ├── eval_annotation.py
│   ├── eval_perturb.py
│   ├── eval_grn_han.py
│   └── eval_maxcut.py
└── tests/                           # Self-contained CPU unit tests (no external data required)
```

---

## Installation

Python 3.10+ and PyTorch 2.1+ are required.

```bash
git clone https://github.com/kikixiong/scConcord.git
cd scConcord
pip install -e ".[dev]"
```

For exact BenGRN 1.2.4 legacy zero-shot AUPRC and EPR scoring on Han hESC (optional; upstream `bengrn==1.2.4` is distributed separately under GPL-3.0):

```bash
pip install -e ".[grn]"
```

Verify your installation immediately with the CPU unit test suite (runs in a few seconds with no external datasets):

```bash
pytest -v
```

---

## Data Preparation

All datasets are publicly available:

- **Pretraining corpus & gene vocabulary**: Constructed from [CELLxGENE](https://cellxgene.cziscience.com/) using the 60,697-token vocabulary (`vocab.json`, `<pad>=60694`, `<cls>=60695`, `<eoc>=60696`) following [SCBenchmark](https://github.com/SCBenchmark/SCBenchmark) (Qi *et al.*, 2025). Store training cells as Parquet (`genes` and `expressions` list columns) or contiguous sharded Parquet files (`<train_path_stem>_split/combined_data_0.parquet`, ...).
- **Downstream annotation benchmarks**: The ten cell-type annotation datasets (`Multiple_Sclerosis`, `Myeloid`, `pancread`, `lupus`, `dengue`, `ircolitis`, `leptomeningeal`, `myasthenia`, `scanorama`, `scfoundation`) prepared as `<dataset>_data.pt` dictionaries (`genes`, `expressions`, `cls_name`) following SCBenchmark.
- **Han hESC GRN benchmark**: Obtained via [BenGRN](https://github.com/jkobject/bengrn) (`bengrn==1.2.4`; Kalfon *et al.*, 2025; McCalla *et al.*, 2023) and stored as `metadata.json`, `universe.npz`, and `input_lognorm1e4.npz`.

---

## Reproducing Experiments

### 1. Build Co-expression MaxCut & Balanced Random Partitions

```bash
python scripts/build_partition.py \
  --train-path data/train_data.parquet \
  --vocab-path data/vocab.json \
  --out-maxcut assets/maxcut_panel.npz \
  --out-random assets/balanced_random_seed42.npz \
  --n-cells 50000 --top-genes 100 --topk-neighbors 64 --seed 42
```

### 2. Build Stratified Held-Out Sentinel Manifest

```bash
python scripts/build_sentinel_manifest.py \
  --train-path data/train_data.parquet \
  --panel-path assets/maxcut_panel.npz \
  --output assets/sentinel_manifest_weighted50.json \
  --view-sampler weighted50 \
  --gate-size 2048 --audit-size 2048 --panel-audit-size 5000
```

### 3. Pretraining (`scConcord`, `scConcord+FI`, and Table 2 Ablations)

**Primary efficient configuration &mdash; `scConcord` ($K=0$, Table 2 Row A):**

```bash
python scripts/train.py \
  --config configs/A_scConcord_primary_K0.json \
  --train-path data/train_data.parquet \
  --vocab-path data/vocab.json \
  --panel-path assets/maxcut_panel.npz \
  --sentinel-manifest assets/sentinel_manifest_weighted50.json \
  --save-dir runs/A_scConcord_primary_K0
```

**Optional anti-shortcut extension &mdash; `scConcord+FI` ($K=4$, Table 2 Row B):**

```bash
python scripts/train.py \
  --config configs/B_scConcord_FI_K4.json \
  --train-path data/train_data.parquet \
  --vocab-path data/vocab.json \
  --panel-path assets/maxcut_panel.npz \
  --sentinel-manifest assets/sentinel_manifest_weighted50.json \
  --save-dir runs/B_scConcord_FI_K4
```

To reproduce any other Table 2 ablation (Rows C&ndash;H), swap `--config` with the matching file in [`configs/`](configs/) (using `assets/balanced_random_seed42.npz` for Rows G and H).

### 4. Evaluation

**Ten-dataset frozen cell-type annotation (Tables 1 & 2, Supp. Tables S6&ndash;S10):**

```bash
python scripts/eval_annotation.py \
  --checkpoint runs/A_scConcord_primary_K0/model-ep10.pt \
  --vocab-path data/vocab.json \
  --data-dir data/annotation_benchmarks \
  --protocols weighted512,uniform512,weighted256 \
  --out-dir runs/eval/A_scConcord_primary_K0
```

**Unseen expression-value perturbation diagnostics (Table 3):**

```bash
python scripts/eval_perturb.py \
  --checkpoint runs/B_scConcord_FI_K4/model-ep10.pt \
  --vocab-path data/vocab.json \
  --sentinel-manifest assets/sentinel_manifest_weighted50.json \
  --sentinel-cache assets/sentinel_rows.parquet \
  --panel-path assets/maxcut_panel.npz \
  --output runs/eval/B_scConcord_FI_K4/shortcut_diagnostics.json
```

**Zero-leakage Han hESC GRN QK-attention ranking (Table 4 & Supp. Table S5):**

```bash
python scripts/eval_grn_han.py \
  --checkpoint runs/A_scConcord_primary_K0/model-ep10.pt \
  --vocab-path data/vocab.json \
  --han-prepare-dir data/han_hesc_prepared \
  --include-coexpr-baselines \
  --out-dir runs/eval/grn_han/A_scConcord_primary_K0
```

**Held-out sparse co-expression cut preservation audit (Supp. Table S4):**

```bash
python scripts/eval_maxcut.py \
  --train-path data/train_data.parquet \
  --sentinel-manifest assets/sentinel_manifest_weighted50.json \
  --maxcut-panel assets/maxcut_panel.npz \
  --random-panel assets/balanced_random_seed42.npz \
  --output runs/eval/maxcut_heldout_cut_preservation.json
```

---

## Acknowledgements

The Transformer backbone specification, gene vocabulary, and downstream cell-type annotation benchmarks build on **SCBenchmark** (Qi *et al.*, 2025). The Han hESC regulatory network benchmark uses **BenGRN** (Kalfon *et al.*, 2025; McCalla *et al.*, 2023). This work was supported by the Strategic Priority Research Program of the Chinese Academy of Sciences under Grant No. XDA0460205.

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
