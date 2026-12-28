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

- **2026-12-21** · Our [preprint](https://arxiv.org/abs/2612.34499) is available on arXiv.

## 🌊 Overview

**UOVSAM** bridges the gap between spatial localization and semantic recognition by recalibrating SAM3 proposals across the full vocabulary with SigLIP2, enabling unified training-free underwater instance and semantic segmentation.

<p align="center">
  <a href="assets/intro_2.jpg">
    <img src="assets/intro_2.jpg" width="100%" alt="Figure 2. SAM3, SigLIP2 and UOVSAM compared on underwater clownfish segmentation.">
  </a>
</p>

In the example above, SAM3 captures the fish’s outline but ranks *cinnamon clownfish* third. SigLIP2 ranks it first. UOVSAM keeps SAM3’s mask and uses SigLIP2’s class scores to guide instance ranking in **OVIS** and pixel voting in **OVSS**.

<p align="center">
  <a href="assets/method.jpg">
    <img src="assets/method.jpg" width="100%" alt="UOVSAM architecture showing vocabulary-wide regional calibration, instance arbitration and semantic aggregation.">
  </a>
</p>

[Full architecture in the paper](https://arxiv.org/pdf/2612.34499#page=4) · [Inference settings](uovsam/settings.json) · [Category prompts](uovsam/prompts)

## 📊 Results

### MARIS · OVIS (mask AP, %)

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

### UOVSBench · OVSS (mIoU, %)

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

### 1. Installation

Linux · Python 3.12 · PyTorch 2.10 · CUDA 12.8

```bash
git clone https://github.com/1upsteam1/UOVSAM.git
cd UOVSAM
conda create -n uovsam python=3.12 -y
conda activate uovsam
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### 2. Prepare the frozen models

| Model | Download | Local path |
|:---|:---|:---|
| SAM3 | [Request access and download `sam3.pt`](https://huggingface.co/facebook/sam3) | `models/sam3/sam3.pt` |
| SigLIP2 SO400M/14 | [Download the 384 px snapshot](https://huggingface.co/google/siglip2-so400m-patch14-384/tree/e8e487298228002f3d8a82e0cd5c8ea9c567f57f) | `models/siglip2-so400m-patch14-384/` |

## 📂 Data Preparation

The repository includes empty directories under [datasets/](datasets) and [models/](models).

<details open>
<summary><strong>MARIS · OVIS</strong></summary>

Follow the [MARIS dataset instructions](https://github.com/LiBingyu01/MARIS).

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

Follow the [UOVSBench instructions](https://github.com/LiBingyu01/Earth2Ocean#datasets).

| Dataset | Images | Classes | Image directory under `datasets/UOVSBench/data/` | Mask directory |
|:---|---:|---:|:---|:---|
| DUT-USEG | 1,487 | 4 | `DUT-USEG/img/*.jpg` | `DUT-USEG/mask/` |
| MAS3K | 2,910 | 37 | `MAS3K/img/*.jpg` | `MAS3K/mask/` |
| SUIM | 1,488 | 7 | `SUIM_train_val/img/*.png` | `SUIM_train_val/mask/` |
| USIS10K | 3,190 | 7 | `USIS10K_val_test/img/*.jpg` | `USIS10K_val_test/mask/` |
| USIS16K | 16,151 | 158 | `USIS16K/WaterOVS_TF/images/*.jpg` | `USIS16K/WaterOVS_TF/masks/` |
| AquaOV255 | 20,722 | 254 | `AquaOV255/images/*.jpg` | `AquaOV255/masks/` |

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

We thank the authors of [SAM3](https://github.com/facebookresearch/sam3), [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch14-384), [MARIS](https://github.com/LiBingyu01/MARIS), and [Earth2Ocean](https://github.com/LiBingyu01/Earth2Ocean).

[License](LICENSE)
