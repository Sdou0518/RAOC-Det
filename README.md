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

**41.8M parameters · 208.6G FLOPs · 640 × 640 per modality.** Results include quality calibration and box refinement.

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
Place the paired images and train/validation/test JSON annotations under the directories below. Annotation paths are specified in each YAML; keep the supplied splits.

| Dataset | Source | Data directory | Configuration |
| :--- | :--- | :--- | :--- |
| MBU | [MBUDet](https://github.com/Yipzcc/MBUDet) | `data/AUBD/` | `configs/raoc_det/mbu.yml` |
| MMUAV-SU | [MM-UAV](https://xuefeng-zhu5.github.io/MM-UAV/) | `data/MMUAV-SF/` | `configs/raoc_det/mmuav.yml` |
| MMFW-UAV (Wide-IR) | [MMFW-UAV](https://github.com/AIUS-LAB/MMFW-UAV) | `data/MMFW-UAV/` | `configs/raoc_det/mmfw.yml` |

For MMUAV, `train70_single_frame.json` and `val30_single_frame.json` are the training and validation splits; `official_val_single_frame.json` is the held-out test split. Check the downloaded files with:

```bash
python tools/prepare_data.py --dataset mmuav
```

Use `mbu` or `mmfw` for the other datasets. This command only checks the annotations and image paths.

### Training and Evaluation

Run from the repository root on one GPU. The first run downloads the ResNet-50 initialization automatically.

```bash
# Train the detector.
python tools/train_X.py -c configs/raoc_det/mmuav.yml --amp --seed 0 --reproducible

# Train the quality head from the validation-selected detector.
python tools/train_X.py -c configs/raoc_det/mmuav.yml --stage quality \
  -t outputs/mmuav/stage1_razb_oc/checkpoint_best_map.pth --amp --seed 0 --reproducible

# Select quality weights, train the box refiner, and evaluate the full model.
python tools/calibrate.py -c configs/raoc_det/mmuav.yml \
  --quality-dir outputs/mmuav/stage2_quality --out-dir outputs/mmuav/full_model
```

Final metrics are saved to `outputs/mmuav/full_model/test/final/summary.csv`. Use a new output directory for each calibration run. Checkpoints are selected on validation data; final calibration settings are recorded in the dataset YAML.

For MBU or MMFW, use `mbu.yml` or `mmfw.yml` and replace `outputs/mmuav/` with `outputs/aubd/` or `outputs/mmfw/`. Trained weights are not bundled.

## Acknowledgements

This implementation uses code from [GM-DETR](https://github.com/yiming-shaw/GM-DETR) and [RT-DETR](https://github.com/lyuwenyu/RT-DETR).
