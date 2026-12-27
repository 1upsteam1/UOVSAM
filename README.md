<div align="center">

# 🪸 UOVSAM

### Unifying Training-Free Underwater Open-Vocabulary Segmentation with SAM3

**Heyu Sun · Hao Zhu · Xinyuan Liu · Wei Zhang · Wenbin Liao · Feng Dai**

[![arXiv](https://img.shields.io/badge/arXiv-2612.34499-B31B1B.svg?logo=arxiv)](https://arxiv.org/abs/2612.34499)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-087F8C.svg)](https://arxiv.org/pdf/2612.34499)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](requirements.txt)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-EE4C2C.svg?logo=pytorch&logoColor=white)](requirements.txt)

[Overview](#-overview) · [Results](#-results) · [Quick Start](#-quick-start) · [Data Preparation](#-data-preparation) · [Evaluation](#-evaluation) · [Citation](#-citation)

</div>

**UOVSAM** performs open-vocabulary instance segmentation (OVIS) and semantic segmentation (OVSS) in underwater images using frozen SAM3 and SigLIP2. It requires no additional training.

## 📣 Latest News

- **2026-12-27** · Released the inference code, category prompts and evaluation scripts for the UOVSAM rows in Tables 1 and 2.
- **2026-12-21** · Our [preprint](https://arxiv.org/abs/2612.34499) is available on arXiv.

## 🌊 Overview

SAM3 can trace a fish accurately even when the text prompt names the wrong species. UOVSAM keeps the proposed mask and lets SigLIP2 compare its crop with **every category in the vocabulary**.

<p align="center">
  <a href="assets/overview.svg">
    <img src="assets/overview.svg" width="100%" alt="UOVSAM schematic. SAM3 proposes masks and SigLIP2 scores the categories. Instance segmentation distinguishes two clownfish, while semantic segmentation assigns both fish the same class and labels the reef and seafloor.">
  </a>
</p>

- **Vocabulary-Wide Regional Calibration** combines each proposal’s SAM3 confidence with its SigLIP2 class distribution.
- **Collaborative Instance Arbitration** ranks masks by their joint scores and lowers the priority of overlapping duplicates within each predicted class.
- **Collaborative Semantic Aggregation** lets regions vote on each pixel, fills uncovered areas using local crops and optionally fuses SAM3 pixel evidence.

[Full architecture in the paper](https://arxiv.org/pdf/2612.34499#page=4) · [Inference settings](uovsam/settings.json) · [Category prompts](uovsam/prompts)

## 📊 Results

Selected comparisons from the [paper](https://arxiv.org/pdf/2612.34499), in percent. The commands below evaluate **UOVSAM**. The other rows give context from the paper.

### Table 1 · Instance segmentation on MARIS

Mask AP on 10,439 validation images. The Intersection and Open-Vocabulary splits contain 41 and 74 categories, respectively.

| Method | MARIS training | Intersection mAP ↑ | Open-Vocabulary mAP ↑ | Overall mAP ↑ |
|:---|:---:|---:|---:|---:|
| SAM3 | No | 32.23 | 22.90 | 26.23 |
| MARIS (ConvNeXt-L) | Yes | 61.55 | 54.02 | 56.71 |
| **UOVSAM** | **No** | **71.06** | **69.48** | **70.04** |

<details>
<summary><strong>UOVSAM mask AP at different IoU thresholds</strong></summary>

| Split | Classes | mAP | AP50 | AP75 |
|:---|---:|---:|---:|---:|
| Intersection | 41 | 71.06 | 79.35 | 77.43 |
| Open-Vocabulary | 74 | 69.48 | 77.46 | 74.80 |
| Overall | 115 | 70.04 | 78.13 | 75.74 |

</details>

### Table 2 · Semantic segmentation on UOVSBench

Each dataset contributes equally to mean mIoU. UOVSAM uses the fixed per-dataset settings listed under [Evaluation](#-evaluation).

| Dataset | SAM3 | Earth2Ocean (ViT-H/14) | UOVSAM |
|:---|---:|---:|---:|
| DUT-USEG | 20.55 | 55.24 | **64.68** |
| MAS3K | 19.14 | 47.15 | **56.64** |
| SUIM | 33.77 | 61.04 | **67.89** |
| USIS10K | 28.23 | 49.12 | **50.48** |
| USIS16K | 16.56 | 45.68 | **77.01** |
| AquaOV255 | 7.99 | 39.76 | **73.80** |
| **Mean mIoU ↑** | 21.04 | 49.67 | **65.08** |

## 🚀 Quick Start

### 1. Install the environment

We tested the code on Linux with Python 3.12, PyTorch 2.10, CUDA 12.8 and an NVIDIA A800 80 GB. Inference uses one BF16-capable GPU per process. Git is required to install the pinned [SAM3 revision](https://github.com/facebookresearch/sam3/tree/8f0b7f4d4e7eda2ed606ebde6702c93359ad01da).

```bash
git clone https://github.com/1upsteam1/UOVSAM.git
cd UOVSAM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### 2. Prepare the frozen models

| Model | Download | Local path |
|:---|:---|:---|
| SAM3 | [Request access and download `sam3.pt`](https://huggingface.co/facebook/sam3) | `models/sam3/sam3.pt` |
| SigLIP2 SO400M/14 | [Download the 384 px snapshot](https://huggingface.co/google/siglip2-so400m-patch14-384/tree/e8e487298228002f3d8a82e0cd5c8ea9c567f57f) | `models/siglip2-so400m-patch14-384/` |

Keep the SigLIP2 tokenizer, processor and configuration files alongside `model.safetensors`. The SAM3 package includes its BPE vocabulary. Use `--bpe` to override its location. Inference loads both models locally.

### 3. Check the installation

The CPU tests use synthetic inputs and run without model weights or benchmark data.

```bash
python -m unittest discover -s tests -v
python -m uovsam --help
```

## 🗂️ Data Preparation

The repository includes empty directories under [datasets/](datasets) and [models/](models). Download only the datasets you plan to evaluate. For external storage, pass `--data-root` and `--models` with the paths to the corresponding parent directories.

<details open>
<summary><strong>MARIS · OVIS</strong></summary>

Follow the [MARIS dataset instructions](https://github.com/LiBingyu01/MARIS). The evaluation uses the training JSON only to determine which category names belong to the Intersection split. Training images are unnecessary.

```text
datasets/MARIS/
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
└── val/
    └── *.png
```

</details>

<details open>
<summary><strong>UOVSBench · OVSS</strong></summary>

Follow the [UOVSBench instructions](https://github.com/LiBingyu01/Earth2Ocean#datasets). Keep the original class IDs and single-channel PNG masks. Each mask must share the corresponding image’s filename stem.

| Dataset | Images | Classes | Image directory under `datasets/UOVSBench/data/` | Mask directory |
|:---|---:|---:|:---|:---|
| DUT-USEG | 1,487 | 4 | `DUT-USEG/img/*.jpg` | `DUT-USEG/mask/` |
| MAS3K | 2,910 | 37 | `MAS3K/img/*.jpg` | `MAS3K/mask/` |
| SUIM | 1,488 | 7 | `SUIM_train_val/img/*.png` | `SUIM_train_val/mask/` |
| USIS10K | 3,190 | 7 | `USIS10K_val_test/img/*.jpg` | `USIS10K_val_test/mask/` |
| USIS16K | 16,151 | 158 | `USIS16K/WaterOVS_TF/images/*.jpg` | `USIS16K/WaterOVS_TF/masks/` |
| AquaOV255 | 20,722 | 254 | `AquaOV255/images/*.jpg` | `AquaOV255/masks/` |

The evaluator ignores labels 255 and 65535. It applies the AquaOV255 corrections in memory by skipping `Catfish_112` and remapping 254 to 206 in `Lanternfish_001` through `Lanternfish_003`. Source masks stay unchanged.

</details>

## 🧪 Evaluation

### Try a small subset

These commands test the full pipeline on the first few images in evaluation order. Use a separate output folder for full benchmark runs.

```bash
python -m uovsam ovis --limit 3 --output outputs/smoke
python -m uovsam ovss --dataset SUIM --limit 2 --output outputs/smoke
```

### Run the main experiments

```bash
# Table 1 · MARIS validation split
CUDA_VISIBLE_DEVICES=0 python -m uovsam ovis --output outputs/table1

# Table 2 · All six UOVSBench datasets, in sequence
CUDA_VISIBLE_DEVICES=0 python -m uovsam ovss --output outputs/table2

# Optional · Evaluate one OVSS dataset
CUDA_VISIBLE_DEVICES=0 python -m uovsam ovss --dataset USIS10K --output outputs/single
```

Each dataset produces `run.json`, `predictions/` and `metrics.json` under its output directory. OVIS saves COCO records with RLE masks in compressed JSON files. OVSS saves class-ID PNGs and produces `ovss.json` when all six datasets are evaluated together.

<details>
<summary><strong>Settings used for Tables 1 and 2</strong></summary>

**OVIS.** SAM3 processes 115 class descriptions per image. UOVSAM keeps the top 300 proposals by native confidence and relabels the top 100 using RGB crops. Each selected mask halves the remaining scores of same-class masks with IoU at least 0.85.

**OVSS.** The threshold filters native proposal confidence. Ranking uses SAM3 confidence or the highest SigLIP2 class probability. T controls the classification temperature. The pixel weight controls how much SAM3 pixel evidence contributes in log space.

| Dataset | Queries | Threshold | Rank | T | Pixel weight |
|:---|---:|---:|:---|---:|---:|
| DUT-USEG | 12 | 0.3 | SigLIP2 | 1.0 | 0.50 |
| MAS3K | 91 | 0.3 | SAM3 | 1.0 | 0 |
| SUIM | 57 | 0.0 | SAM3 | 1.4 | 0.65 |
| USIS10K | 24 | 0.1 | SAM3 | 1.0 | 0.50 |
| USIS16K | 447 | 0.3 | SAM3 | 1.0 | 0 |
| AquaOV255 | 720 | 0.3 | SAM3 | 1.0 | 0 |

Up to 100 nonempty masks survive class-agnostic suppression at IoU 0.90. Each retained mask votes with the average of its RGB and gray-masked class distributions at pixels where its mask probability exceeds 0.5. Overlapping crops on 3 × 3 and 6 × 6 grids supply predictions for uncovered pixels.

</details>

<details>
<summary><strong>Resuming, memory use and numerical reproducibility</strong></summary>

- Use `--predict-only` to defer scoring. Add `--evaluate-only` to the original command in place of `--predict-only` to score saved predictions without loading models.
- Use `--resume` after an interruption. The runner checks the settings, sample keys and vocabulary. Choose a fresh output root if the images, weights or code change.
- For lower GPU memory use, reduce `--query-chunk` or `--crop-batch` from 32. The reference uses BF16 and allows TF32. GPU kernels and batch shape can affect numerical results.
- The original sweeps shared crop batches across configurations. This release evaluates the selected configuration directly, so individual pixels can differ from the archived sweep outputs.

</details>

<details>
<summary><strong>Code guide</strong></summary>

| File | Role |
|:---|:---|
| [`__main__.py`](uovsam/__main__.py) | CLI, model loading, inference and resuming |
| [settings.json](uovsam/settings.json) | Inference settings, MARIS category IDs and six OVSS profiles |
| [prompts/](uovsam/prompts/) | Ordered category names, grouped SAM3 queries and three SigLIP2 texts per class |
| [proposals.py](uovsam/proposals.py) | Image features, query batches, proposal pool and dense SAM3 responses |
| [regions.py](uovsam/regions.py) | Mask-derived crops, category anchors and visual features |
| [ovis.py](uovsam/ovis.py) | Instance relabeling, joint scoring and priority decay |
| [ovss.py](uovsam/ovss.py) | Region selection, pixel voting, crop completion and contextual fusion |
| [benchmarks.py](uovsam/benchmarks.py) | Dataset order, prediction storage and benchmark protocols |
| [evaluation.py](uovsam/evaluation.py) | Mask AP, semantic IoU, class accuracy and pixel accuracy |
| [test_pipeline.py](tests/test_pipeline.py) | CPU tests for vocabulary mapping, scoring, fusion and evaluation |

</details>

## 📝 Citation

If you use UOVSAM in your research, please cite our [paper](https://arxiv.org/abs/2612.34499).

```bibtex
@misc{sun2026uovsam,
  title         = {Unifying Training-Free Underwater Open-Vocabulary Segmentation with {SAM3}},
  author        = {Sun, Heyu and Zhu, Hao and Liu, Xinyuan and Zhang, Wei and Liao, Wenbin and Dai, Feng},
  year          = {2026},
  eprint        = {2612.34499},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.34499}
}
```

## 🙏 Acknowledgments

We thank the authors of [SAM3](https://github.com/facebookresearch/sam3), [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch14-384), [MARIS](https://github.com/LiBingyu01/MARIS), [Earth2Ocean](https://github.com/LiBingyu01/Earth2Ocean) and the [COCO API](https://github.com/cocodataset/cocoapi). The dense response calculation follows the SegEarth-OV3 dual-head construction. Please refer to the original projects for their licenses and dataset terms.
