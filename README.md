# RAOC-Det

**Range-Aware Offset Compensation for Misaligned RGB-Infrared UAV Detection**

## Overview

Official implementation of **RAOC-Det** for misaligned RGB-infrared UAV detection. RAOC-Det combines bounded feature-level offset compensation with localization-quality reranking and residual box refinement to improve cross-modal fusion and bounding-box localization.

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="RAOC-Det architecture: RGB-infrared features, hierarchical offset compensation, detection, and prediction calibration.">
</p>

## Main Results

Results reported in Table 1 of the paper. All scores are percentages; mAP averages AP over IoU thresholds from 0.50 to 0.95.

| Dataset | Backbone | AP50 | AP75 | mAP | Configuration |
| :--- | :---: | ---: | ---: | ---: | :---: |
| MBU | PResNet-50 | 90.3 | 46.0 | **48.6** | [config](configs/raoc_det/mbu.yml) |
| MMUAV-SU | PResNet-50 | 80.9 | 52.1 | **48.1** | [config](configs/raoc_det/mmuav.yml) |
| MMFW-UAV (Wide-IR) | PResNet-50 | 98.0 | 86.8 | **78.1** | [config](configs/raoc_det/mmfw.yml) |

**41.8M parameters · 208.6G FLOPs · 640 × 640 per modality.** Results include quality calibration and box refinement; see [Usage](docs/USAGE.md#stage-2-quality-calibration-and-box-refinement).

## Qualitative Results

<p align="center">
  <img src="assets/qualitative.png" width="100%" alt="Qualitative comparison of RAOC-Det and other detectors on three MMUAV-SU image pairs.">
</p>

Detection examples from the MMUAV-SU test set (Figure 5 in the paper). Ground-truth boxes and annotated IoU values are shown for localization comparison.

## Getting Started

### Installation

The reference environment uses **Python 3.9**, **PyTorch 2.0.1**, and **torchvision 0.15.2**.

```bash
python -m pip install -r requirements.txt
```

### Datasets

Download **Dataset.zip** from [Baidu Netdisk](https://pan.baidu.com/s/1eHUGudaV9HTrfPafc3liqA?pwd=qusd) (extraction code: **qusd**).
Extract the data and arrange the images and annotations following [Data layout](docs/USAGE.md#data-layout).
The original dataset sources are listed below.

| Dataset | Source | Configuration |
| :--- | :--- | :--- |
| MBU | [MBUDet](https://github.com/Yipzcc/MBUDet) | `configs/raoc_det/mbu.yml` |
| MMUAV-SU | [MM-UAV](https://xuefeng-zhu5.github.io/MM-UAV/) | `configs/raoc_det/mmuav.yml` |
| MMFW-UAV (Wide-IR) | [MMFW-UAV](https://github.com/AIUS-LAB/MMFW-UAV) | `configs/raoc_det/mmfw.yml` |

Each dataset uses one YAML for detector training, evaluation, and quality calibration.

### Training

Run from the repository root after preparing the data:

```bash
python tools/train_X.py \
  -c configs/raoc_det/mmuav.yml \
  --amp --seed 0 --reproducible
```

Use `mbu.yml` or `mmfw.yml` for the other datasets. Add `--stage quality` to train the quality head from a detector checkpoint; see [Usage](docs/USAGE.md).

### Evaluation

Evaluate a trained Stage-1 checkpoint:

```bash
python tools/train_X.py \
  -c configs/raoc_det/mmuav.yml \
  -r outputs/mmuav/stage1_razb_oc/checkpoint_best_map.pth \
  --test-only
```

For the full model, train the quality head and run `tools/calibrate.py` following
[Stage-2 quality calibration and box refinement](docs/USAGE.md#stage-2-quality-calibration-and-box-refinement).
Dataset files are distributed through the download link above. Trained weights are not bundled.

---

[Detailed usage](docs/USAGE.md) · [Code sources](docs/SOURCES.md)
