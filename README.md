# MV-ContraVTE: Multi-View Contrastive Learning for VTE Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the implementation for **"Multi-View Contrastive Learning for Venous Thromboembolism Detection in Cardiac MRI"**.

## 📋 Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Model Zoo](#model-zoo)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

## 🔍 Overview

MV-ContraVTE is a multi-view contrastive learning framework for detecting Venous Thromboembolism (VTE) from cardiac MRI. Key features include:

- **CNN-ViT Hybrid Encoder**: Combines CNN inductive biases with transformer global modeling
- **Masked Autoencoder Pretraining**: Self-supervised pretraining for data-efficient learning
- **Dual-Branch Contrastive Learning**:
  - Disease branch: Supervised contrastive for VTE discrimination
  - View branch: View-specific contrastive for anatomical features
- **Multiple Fusion Strategies**: Mean, confidence-weighted, attention-gated, cross-view attention
- **Class Imbalance Handling**: Weighted sampling, class-balanced loss, focal loss

### Architecture

```
Input Views (2ch, 3ch, 4ch)
         │
         ▼
┌─────────────────────────┐
│   Shared CNN-ViT        │
│   Encoder (MAE pretrained)│
└───────────┬─────────────┘
            │
    ┌───────┴───────┐
    ▼               ▼
┌─────────┐   ┌─────────┐
│ Disease │   │  View   │
│ Branch  │   │ Branch  │
└────┬────┘   └────┬────┘
     │              │
     ▼              ▼
  SupCon         ViewCon
  Loss           Loss
     │
     ▼
┌─────────────────────────┐
│   Multi-View Fusion     │
│ (Confidence-Weighted)   │
└───────────┬─────────────┘
            │
            ▼
      VTE Prediction
```

## 🛠️ Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.7+ (for GPU training)

### Setup

```bash
# Clone repository
git clone https://github.com/[username]/mv-contravte.git
cd mv-contravte

# Create conda environment
conda create -n vte python=3.10
conda activate vte

# Install PyTorch (adjust CUDA version as needed)
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117

# Install other dependencies
pip install -r requirements.txt
```

### requirements.txt

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
scipy>=1.7.0
opencv-python>=4.5.0
pydicom>=2.3.0
nibabel>=4.0.0
SimpleITK>=2.2.0
omegaconf>=2.3.0
wandb>=0.15.0
tqdm>=4.64.0
matplotlib>=3.5.0
seaborn>=0.12.0
einops>=0.6.0
timm>=0.9.0
```

## 📁 Dataset Preparation

### Directory Structure

```
data/
├── raw/
│   └── [patient_id]/
│       ├── 2ch/
│       │   └── *.dcm
│       ├── 3ch/
│       │   └── *.dcm
│       └── 4ch/
│           └── *.dcm
├── processed/
│   └── [patient_id]/
│       ├── 2ch.npy
│       ├── 3ch.npy
│       └── 4ch.npy
├── splits/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
└── labels.csv
```

### Data Preprocessing

```bash
# Convert DICOM to numpy arrays
python scripts/preprocess_dicom.py \
    --input_dir data/raw \
    --output_dir data/processed \
    --image_size 224 224 \
    --n_frames 20

# Create train/val/test splits (patient-level stratified)
python scripts/create_splits.py \
    --data_dir data/processed \
    --labels_csv data/labels.csv \
    --output_dir data/splits \
    --val_ratio 0.15 \
    --test_ratio 0.15 \
    --seed 42
```

### CSV Format

**labels.csv**:
```csv
patient_id,vte_label
P001,0
P002,1
...
```

**train.csv / val.csv / test.csv**:
```csv
patient_id,vte_label,has_2ch,has_3ch,has_4ch
P001,0,1,1,1
P002,1,0,1,1
...
```

## 🚀 Training

### Stage 1: MAE Pretraining

```bash
python src/pretrain_mae.py \
    --config configs/pretrain_mae_config.yaml \
    --data_root data \
    --output_dir outputs/pretrain
```

### Stage 2: Contrastive Finetuning

```bash
python src/finetune_contrastive.py \
    --config configs/finetune_contras_config.yaml \
    --data_root data \
    --output_dir outputs/finetune \
    --wandb  # Optional: enable W&B logging
```

### Key Configuration Options

Edit `configs/finetune_contras_config.yaml`:

```yaml
# Model
model:
  size: base                    # tiny, small, base
  fusion_type: late             # late, mean
  fusion_method: confidence     # mean, confidence, attention_gate, cross_view

# Loss weights
loss:
  lambda_cls: 1.0
  lambda_disease: 0.5
  lambda_view: 0.5
  temperature_disease: 0.1
  temperature_view: 0.5

# Training
train:
  n_epochs: 100
  batch_size: 16
  lr: 1.0e-4
  encoder_lr_scale: 0.1
```

### Multi-GPU Training

```bash
# DataParallel (single node)
CUDA_VISIBLE_DEVICES=0,1,2,3 python src/finetune_contrastive.py ...

# DistributedDataParallel (recommended)
torchrun --nproc_per_node=4 src/finetune_contrastive.py \
    --config configs/finetune_contras_config.yaml \
    --distributed
```

## 📊 Evaluation

### Run Evaluation

```bash
python src/evaluate.py \
    --config configs/finetune_contras_config.yaml \
    --checkpoint outputs/finetune/best_model.pt \
    --data_root data \
    --split test \
    --output_dir outputs/eval
```

### Outputs

- `test_predictions.csv`: Per-patient predictions
- `test_metrics.json`: Evaluation metrics (AUC, F1, Sensitivity, Specificity)
- `confusion_matrix.png`: Confusion matrix visualization
- `roc_curve.png`: ROC curve
- `pr_curve.png`: Precision-Recall curve

### Expected Results

| Method | AUC-ROC | AUC-PR | F1 | Sensitivity | Specificity |
|--------|---------|--------|-----|-------------|-------------|
| Single-View (4ch) | 0.61 | 0.42 | 0.52 | 0.68 | 0.58 |
| Mean Fusion | 0.60 | 0.40 | 0.50 | 0.70 | 0.55 |
| + Contrastive | 0.64 | 0.44 | 0.54 | 0.72 | 0.60 |
| + Conf. Fusion | **0.66** | **0.46** | **0.58** | **0.75** | **0.62** |

## 🏛️ Model Zoo

| Model | Config | Checkpoint | AUC |
|-------|--------|------------|-----|
| MAE Pretrained | `pretrain_mae_config.yaml` | [Download](link) | - |
| Baseline (Mean) | `finetune_baseline.yaml` | [Download](link) | 0.60 |
| Contrastive | `finetune_contras_config.yaml` | [Download](link) | 0.64 |
| Conf. Fusion | `finetune_confidence.yaml` | [Download](link) | 0.66 |

## 📂 Project Structure

```
mv-contravte/
├── configs/
│   ├── pretrain_mae_config.yaml
│   ├── finetune_contras_config.yaml
│   └── finetune_adversarial_config.yaml
├── src/
│   ├── model_mae.py              # MAE architecture
│   ├── model_contrastive.py      # Contrastive classifier
│   ├── contrastive_losses.py     # SupCon, ViewCon losses
│   ├── view_adversarial.py       # Adversarial components
│   ├── dataset_multiview.py      # Dataset and transforms
│   ├── pretrain_mae.py           # Pretraining script
│   ├── finetune_contrastive.py   # Finetuning script
│   ├── evaluate.py               # Evaluation script
│   └── utils.py                  # Utilities
├── scripts/
│   ├── preprocess_dicom.py
│   └── create_splits.py
├── notebooks/
│   ├── data_exploration.ipynb
│   ├── results_analysis.ipynb
│   └── visualization.ipynb
├── tests/
│   └── test_models.py
├── requirements.txt
├── setup.py
└── README.md
```

## 🔧 Troubleshooting

### Common Issues

**CUDA Out of Memory**
```bash
# Reduce batch size
train.batch_size: 8
train.accumulate_grad: 4  # Keep effective batch size = 32
```

**Training Instability**
```bash
# Use gradient clipping
train.clip_grad: 1.0

# Reduce learning rate
train.lr: 5.0e-5
```

**Poor Minority Class Performance**
```yaml
# Enable class-balanced loss
loss:
  type: weighted_ce
  class_weights: [1.0, 2.5]  # Adjust based on imbalance ratio
```

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{author2024mvcontravte,
  title={Multi-View Contrastive Learning for Venous Thromboembolism Detection in Cardiac MRI},
  author={Author, A. and Author, B.},
  journal={arXiv preprint arXiv:2024.xxxxx},
  year={2024}
}
```

## 🙏 Acknowledgments

This project builds upon several excellent open-source projects:

- [MAE](https://github.com/facebookresearch/mae) - Masked Autoencoders
- [VideoMAE](https://github.com/MCG-NJU/VideoMAE) - Video Masked Autoencoders
- [SupCon](https://github.com/HobbitLong/SupContrast) - Supervised Contrastive Learning
- [timm](https://github.com/huggingface/pytorch-image-models) - PyTorch Image Models
- [MONAI](https://github.com/Project-MONAI/MONAI) - Medical Open Network for AI

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions or issues, please open a GitHub issue or contact: [email@institution.edu]
