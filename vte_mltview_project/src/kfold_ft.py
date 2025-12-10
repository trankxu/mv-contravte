#!/usr/bin/env python3
"""
K-Fold Cross-Validation Training for Multi-View VTE Classification.

Uses your existing modules:
- dataset_multiview.py (MultiViewVTEDataset, multiview_collate_fn, MultiViewTemporalTransform)
- contrastive_loss.py (MultiViewContrastiveLoss)
- model.py (model architecture - you need to add contrastive classifier)
- utils.py (utilities)

Usage:
    python finetune_kfold.py --config configs/finetune_contrastive_config.yaml --n_folds 5
"""

import argparse
import copy
import json
import os
from pathlib import Path
from collections import defaultdict
from typing import Dict, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from omegaconf import OmegaConf, DictConfig
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc
from scipy import stats

# Wandb for logging
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not installed. Logging disabled.")

# =============================================================================
# IMPORT YOUR EXISTING MODULES
# =============================================================================
from src.dataset_multiview import (
    MultiViewVTEDataset,
    multiview_collate_fn,
    MultiViewTemporalTransform,
    VIEWS,
)
from src.contrastive_losses import MultiViewContrastiveLoss
from src.utils import (
    set_seed,
    get_device,
    create_scheduler,
    save_checkpoint,
    compute_metrics,
    EarlyStopping,
    count_parameters,
    Logger,
)

# Import your model builder - adjust this import based on your actual model file
# from model_contrastive import build_contrastive_classifier
# OR if you have it in model.py:
from model import build_classifier_model, get_model_config


# =============================================================================
# CUSTOM OPTIMIZER CREATION (handles nested encoder structure)
# =============================================================================

def get_layer_id_for_vte(name: str, n_layers: int) -> int:
    """
    Get layer ID for layer-wise learning rate decay.
    
    Handles both:
    - VTE_Classifier: encoder.blocks
    - MultiViewContrastiveClassifier: encoder.encoder.blocks
    """
    # CNN encoder components (lowest LR)
    if 'encoder_down' in name or 'encoder_fusion' in name:
        return 0
    
    # Embeddings
    if 'cls_token' in name or 'pos_embed' in name:
        return 0
    
    # Transformer blocks - handle nested structure
    # Pattern: encoder.encoder.blocks.X or encoder.blocks.X
    if '.blocks.' in name:
        # Find the block number
        parts = name.split('.blocks.')
        if len(parts) > 1:
            block_part = parts[1].split('.')[0]
            try:
                layer_id = int(block_part)
                return layer_id + 1
            except ValueError:
                pass
    
    # Projection heads and classifier (highest LR)
    if 'disease_proj' in name or 'view_proj' in name or 'classifier' in name or 'head' in name:
        return n_layers + 1
    
    return n_layers


def create_optimizer_for_contrastive(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple = (0.9, 0.999),
    layer_decay: float = 1.0,
    encoder_lr_scale: float = 0.1,
) -> torch.optim.AdamW:
    """
    Create AdamW optimizer with layer-wise LR decay for contrastive model.
    
    Handles nested encoder structure in MultiViewContrastiveClassifier.
    """
    # Determine number of transformer layers
    n_layers = 1
    
    # Try different paths to find blocks
    if hasattr(model, 'encoder'):
        if hasattr(model.encoder, 'encoder') and hasattr(model.encoder.encoder, 'blocks'):
            # MultiViewContrastiveClassifier: model.encoder (VTE_Classifier) -> encoder (ViTEncoder) -> blocks
            n_layers = len(model.encoder.encoder.blocks)
        elif hasattr(model.encoder, 'blocks'):
            # Direct: model.encoder -> blocks
            n_layers = len(model.encoder.blocks)
    
    print(f"Optimizer: Found {n_layers} transformer layers")
    
    if layer_decay == 1.0:
        # No layer decay - simple parameter groups
        # Separate encoder and head parameters
        encoder_params = []
        head_params = []
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            
            if 'disease_proj' in name or 'view_proj' in name or 'classifier' in name or 'head' in name:
                head_params.append(param)
            else:
                encoder_params.append(param)
        
        param_groups = [
            {'params': encoder_params, 'lr': lr * encoder_lr_scale},
            {'params': head_params, 'lr': lr},
        ]
    else:
        # Layer-wise LR decay
        param_groups = {}
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            
            layer_id = get_layer_id_for_vte(name, n_layers)
            scale = layer_decay ** (n_layers - layer_id)
            
            # Apply encoder_lr_scale for encoder layers
            if layer_id <= n_layers:
                scale *= encoder_lr_scale
            
            # No weight decay for bias and norm
            if param.ndim == 1 or 'bias' in name or 'norm' in name:
                wd = 0.0
            else:
                wd = weight_decay
            
            group_name = f"layer_{layer_id}_wd_{wd}"
            if group_name not in param_groups:
                param_groups[group_name] = {
                    'params': [],
                    'lr': lr * scale,
                    'weight_decay': wd,
                }
            param_groups[group_name]['params'].append(param)
        
        param_groups = list(param_groups.values())
    
    # Print parameter group info
    total_params = sum(sum(p.numel() for p in g['params']) for g in param_groups)
    print(f"Optimizer: {len(param_groups)} param groups, {total_params:,} total parameters")
    
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, betas=betas)
    return optimizer


# =============================================================================
# WANDB K-FOLD LOGGER
# =============================================================================

class WandbKFoldLogger:
    """
    Wandb logger for K-fold cross-validation.
    
    Features:
    - Creates a group for all folds
    - Logs per-fold metrics with fold prefix
    - Logs aggregated summary at the end
    - Supports learning curves, confusion matrices, ROC/PR curves
    """
    
    def __init__(
        self,
        project: str = "vte_kfold",
        entity: Optional[str] = None,
        config: Optional[dict] = None,
        n_folds: int = 5,
        output_dir: str = "./outputs",
        enabled: bool = True,
    ):
        self.enabled = enabled and WANDB_AVAILABLE
        self.n_folds = n_folds
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.project = project
        self.entity = entity
        self.config = config
        
        # Generate unique group name for this K-fold run
        self.group_name = f"kfold_{n_folds}fold_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.current_fold = None
        self.fold_runs = []
        
        if self.enabled:
            print(f"Wandb K-Fold Logger initialized")
            print(f"  Project: {project}")
            print(f"  Group: {self.group_name}")
    
    def start_fold(self, fold_idx: int):
        """Initialize wandb run for a new fold."""
        if not self.enabled:
            return
        
        self.current_fold = fold_idx
        
        # Finish previous run if exists
        if wandb.run is not None:
            wandb.finish()
        
        # Start new run for this fold
        run = wandb.init(
            project=self.project,
            entity=self.entity,
            group=self.group_name,
            name=f"fold_{fold_idx + 1}",
            config=self.config,
            reinit=True,
            tags=[f"fold_{fold_idx + 1}", f"{self.n_folds}fold"],
        )
        
        # Define metrics
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
        
        self.fold_runs.append(run)
        print(f"\nWandb: Started logging for Fold {fold_idx + 1}")
    
    def log_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr: float,
    ):
        """Log metrics for an epoch."""
        if not self.enabled:
            return
        
        log_dict = {"epoch": epoch, "lr": lr}
        
        # Training metrics
        for k, v in train_metrics.items():
            if isinstance(v, (int, float)):
                log_dict[f"train/{k}"] = v
        
        # Validation metrics
        for k, v in val_metrics.items():
            if isinstance(v, (int, float)):
                log_dict[f"val/{k}"] = v
        
        wandb.log(log_dict)
    
    def log_fold_summary(
        self,
        fold_idx: int,
        best_metrics: Dict[str, float],
        y_true: np.ndarray,
        y_prob: np.ndarray,
        y_pred: np.ndarray,
    ):
        """Log summary for completed fold including plots."""
        if not self.enabled:
            return
        
        # Log best metrics
        summary_dict = {f"best/{k}": v for k, v in best_metrics.items() 
                       if isinstance(v, (int, float))}
        wandb.log(summary_dict)
        
        # Confusion Matrix
        self._log_confusion_matrix(y_true, y_pred, fold_idx)
        
        # ROC Curve
        self._log_roc_curve(y_true, y_prob, fold_idx)
        
        # PR Curve
        self._log_pr_curve(y_true, y_prob, fold_idx)
        
        # Log predictions as table
        self._log_predictions_table(y_true, y_prob, y_pred, fold_idx)
    
    def _log_confusion_matrix(self, y_true, y_pred, fold_idx):
        """Log confusion matrix as image."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            cm = confusion_matrix(y_true, y_pred)
            
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['VTE-', 'VTE+'],
                       yticklabels=['VTE-', 'VTE+'], ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title(f'Fold {fold_idx + 1} Confusion Matrix')
            plt.tight_layout()
            
            # Save and log
            cm_path = self.output_dir / f'fold_{fold_idx + 1}_confusion_matrix.png'
            fig.savefig(cm_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            
            wandb.log({f"confusion_matrix": wandb.Image(str(cm_path))})
            
            # Also log raw values
            tn, fp, fn, tp = cm.ravel()
            wandb.log({
                "cm/TN": tn, "cm/FP": fp,
                "cm/FN": fn, "cm/TP": tp,
            })
            
        except Exception as e:
            print(f"Warning: Could not log confusion matrix: {e}")
    
    def _log_roc_curve(self, y_true, y_prob, fold_idx):
        """Log ROC curve."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            if len(np.unique(y_true)) < 2:
                return
            
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {roc_auc:.3f}')
            ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'Fold {fold_idx + 1} ROC Curve')
            ax.legend(loc='lower right')
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.05])
            plt.tight_layout()
            
            roc_path = self.output_dir / f'fold_{fold_idx + 1}_roc_curve.png'
            fig.savefig(roc_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            
            wandb.log({"roc_curve": wandb.Image(str(roc_path))})
            
        except Exception as e:
            print(f"Warning: Could not log ROC curve: {e}")
    
    def _log_pr_curve(self, y_true, y_prob, fold_idx):
        """Log Precision-Recall curve."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            if len(np.unique(y_true)) < 2:
                return
            
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = auc(recall, precision)
            
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(recall, precision, 'b-', linewidth=2, label=f'AP = {pr_auc:.3f}')
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_title(f'Fold {fold_idx + 1} PR Curve')
            ax.legend(loc='lower left')
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.05])
            plt.tight_layout()
            
            pr_path = self.output_dir / f'fold_{fold_idx + 1}_pr_curve.png'
            fig.savefig(pr_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            
            wandb.log({"pr_curve": wandb.Image(str(pr_path))})
            
        except Exception as e:
            print(f"Warning: Could not log PR curve: {e}")
    
    def _log_predictions_table(self, y_true, y_prob, y_pred, fold_idx):
        """Log predictions as wandb table."""
        try:
            table = wandb.Table(columns=["sample_idx", "y_true", "y_prob", "y_pred", "correct"])
            
            for i in range(len(y_true)):
                table.add_data(
                    i,
                    int(y_true[i]),
                    float(y_prob[i]),
                    int(y_pred[i]),
                    int(y_true[i] == y_pred[i])
                )
            
            wandb.log({"predictions": table})
            
        except Exception as e:
            print(f"Warning: Could not log predictions table: {e}")
    
    def end_fold(self):
        """End current fold run."""
        if not self.enabled:
            return
        
        if wandb.run is not None:
            wandb.finish()
        
        self.current_fold = None
    
    def log_kfold_summary(
        self,
        fold_results: list,
        aggregated: dict,
        pooled_metrics: Optional[dict] = None,
    ):
        """Log final K-fold summary as a separate run."""
        if not self.enabled:
            return
        
        # Create summary run
        wandb.init(
            project=self.project,
            entity=self.entity,
            group=self.group_name,
            name="kfold_summary",
            config=self.config,
            reinit=True,
            tags=["summary", f"{self.n_folds}fold"],
        )
        
        # Log aggregated metrics
        summary_dict = {}
        for metric_name, values in aggregated.items():
            summary_dict[f"mean/{metric_name}"] = values['mean']
            summary_dict[f"std/{metric_name}"] = values['std']
        
        wandb.log(summary_dict)
        
        # Log per-fold comparison as bar chart
        self._log_fold_comparison(fold_results)
        
        # Log pooled metrics if available
        if pooled_metrics:
            pooled_dict = {f"pooled/{k}": v for k, v in pooled_metrics.items()
                         if isinstance(v, (int, float))}
            wandb.log(pooled_dict)
        
        # Create summary table
        self._log_summary_table(fold_results, aggregated)
        
        wandb.finish()
        print(f"\nWandb: K-fold summary logged to group '{self.group_name}'")
    
    def _log_fold_comparison(self, fold_results: list):
        """Log bar chart comparing folds."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            metrics = ['auc_roc', 'f1', 'sensitivity', 'specificity']
            n_folds = len(fold_results)
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            axes = axes.flatten()
            
            for idx, metric in enumerate(metrics):
                values = [r.get(metric, 0) for r in fold_results]
                folds = [f"Fold {i+1}" for i in range(n_folds)]
                
                ax = axes[idx]
                bars = ax.bar(folds, values, color='steelblue', edgecolor='black')
                ax.axhline(y=np.mean(values), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(values):.3f}')
                ax.set_ylabel(metric)
                ax.set_title(f'{metric} by Fold')
                ax.legend()
                ax.set_ylim([0, 1])
                
                # Add value labels on bars
                for bar, val in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                           f'{val:.3f}', ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            
            comparison_path = self.output_dir / 'kfold_comparison.png'
            fig.savefig(comparison_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            
            wandb.log({"fold_comparison": wandb.Image(str(comparison_path))})
            
        except Exception as e:
            print(f"Warning: Could not log fold comparison: {e}")
    
    def _log_summary_table(self, fold_results: list, aggregated: dict):
        """Log summary table."""
        try:
            # Per-fold results
            columns = ["Fold"] + list(aggregated.keys())
            table = wandb.Table(columns=columns)
            
            for result in fold_results:
                row = [result.get('fold', 'N/A')]
                for metric in aggregated.keys():
                    row.append(round(result.get(metric, 0), 4))
                table.add_data(*row)
            
            # Add mean row
            mean_row = ["Mean"]
            for metric in aggregated.keys():
                mean_row.append(round(aggregated[metric]['mean'], 4))
            table.add_data(*mean_row)
            
            # Add std row
            std_row = ["Std"]
            for metric in aggregated.keys():
                std_row.append(round(aggregated[metric]['std'], 4))
            table.add_data(*std_row)
            
            wandb.log({"kfold_results": table})
            
        except Exception as e:
            print(f"Warning: Could not log summary table: {e}")


# =============================================================================
# K-FOLD UTILITIES (can also add these to utils.py)
# =============================================================================

def get_patient_view_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Create patient-level profile with label and view availability."""
    patients = []
    
    for pid in df['patient_id'].unique():
        patient_df = df[df['patient_id'] == pid]
        label = patient_df['label'].iloc[0]
        views = set(patient_df['view'].unique())
        
        patients.append({
            'patient_id': pid,
            'label': label,
            'has_2ch': '2ch' in views,
            'has_3ch': '3ch' in views,
            'has_4ch': '4ch' in views,
            'n_views': len(views),
        })
    
    return pd.DataFrame(patients)


def create_kfold_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> list:
    """
    Create VIEW-BALANCED patient-level stratified K-fold splits.
    
    Ensures:
    1. Label balance (VTE+/VTE-) across folds
    2. Rare view (2ch) distribution across folds
    3. Each fold has at least some samples of each view
    """
    np.random.seed(seed)
    
    # Get patient profiles
    patient_profiles = get_patient_view_profile(df)
    patients = patient_profiles['patient_id'].values
    labels = patient_profiles['label'].values
    
    print(f"\n{'='*60}")
    print(f"VIEW-BALANCED {n_splits}-Fold Patient-Level Splits")
    print(f"{'='*60}")
    print(f"Total: {len(patients)} patients ({(labels==1).sum()} VTE+, {(labels==0).sum()} VTE-)")
    
    # Print view availability
    print(f"\nPatient view availability:")
    print(f"  Has 2ch: {patient_profiles['has_2ch'].sum()} patients")
    print(f"  Has 3ch: {patient_profiles['has_3ch'].sum()} patients")
    print(f"  Has 4ch: {patient_profiles['has_4ch'].sum()} patients")
    
    # Create stratification key: label + has_2ch
    # This ensures 2ch patients are distributed evenly across folds
    patient_profiles['strat_key'] = (
        patient_profiles['label'].astype(str) + '_' +
        patient_profiles['has_2ch'].astype(str)
    )
    
    print(f"\nStratification groups (label_has2ch):")
    for key, count in patient_profiles['strat_key'].value_counts().items():
        print(f"  {key}: {count} patients")
    
    # Check minimum group size
    strat_counts = patient_profiles['strat_key'].value_counts()
    min_count = strat_counts.min()
    
    if min_count >= n_splits:
        # Use stratified K-fold with combined key
        strat_labels = patient_profiles['strat_key'].values
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iterator = skf.split(patients, strat_labels)
    else:
        # Fallback: prioritize 2ch distribution manually
        print(f"\n⚠️  Smallest group has {min_count} < {n_splits}, using fallback strategy")
        split_iterator = _manual_view_balanced_split(patient_profiles, n_splits, seed)
    
    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(split_iterator):
        if isinstance(train_idx, np.ndarray) and train_idx.dtype == np.int64:
            train_patients = patients[train_idx]
            val_patients = patients[val_idx]
        else:
            train_patients = train_idx
            val_patients = val_idx
        
        train_df = df[df['patient_id'].isin(train_patients)].copy()
        val_df = df[df['patient_id'].isin(val_patients)].copy()
        
        # Get label counts
        train_profile = patient_profiles[patient_profiles['patient_id'].isin(train_patients)]
        val_profile = patient_profiles[patient_profiles['patient_id'].isin(val_patients)]
        
        train_views = train_df['view'].value_counts().to_dict()
        val_views = val_df['view'].value_counts().to_dict()
        
        print(f"\nFold {fold_idx + 1}/{n_splits}:")
        print(f"  Train: {len(train_patients)} patients ({(train_profile['label']==1).sum()} VTE+)")
        print(f"  Val:   {len(val_patients)} patients ({(val_profile['label']==1).sum()} VTE+)")
        print(f"  Train views: 2ch={train_views.get('2ch', 0)}, 3ch={train_views.get('3ch', 0)}, 4ch={train_views.get('4ch', 0)}")
        print(f"  Val views:   2ch={val_views.get('2ch', 0)}, 3ch={val_views.get('3ch', 0)}, 4ch={val_views.get('4ch', 0)}")
        
        # Warning for low view counts
        for view in ['2ch', '3ch', '4ch']:
            if val_views.get(view, 0) < 2:
                print(f"  ⚠️  Warning: Val has only {val_views.get(view, 0)} {view} samples!")
        
        folds.append((train_df, val_df))
    
    return folds


def _manual_view_balanced_split(
    patient_profiles: pd.DataFrame,
    n_splits: int,
    seed: int,
) -> list:
    """
    Manual splitting that prioritizes 2ch distribution.
    
    Strategy:
    1. Split patients WITH 2ch evenly across folds
    2. Split patients WITHOUT 2ch evenly across folds
    3. Maintain approximate label balance
    """
    np.random.seed(seed)
    
    # Separate by 2ch availability AND label for better balance
    groups = {
        '1_True': patient_profiles[(patient_profiles['label']==1) & (patient_profiles['has_2ch'])]['patient_id'].values,
        '1_False': patient_profiles[(patient_profiles['label']==1) & (~patient_profiles['has_2ch'])]['patient_id'].values,
        '0_True': patient_profiles[(patient_profiles['label']==0) & (patient_profiles['has_2ch'])]['patient_id'].values,
        '0_False': patient_profiles[(patient_profiles['label']==0) & (~patient_profiles['has_2ch'])]['patient_id'].values,
    }
    
    # Shuffle each group
    for key in groups:
        np.random.shuffle(groups[key])
    
    # Distribute each group across folds
    fold_val_patients = [[] for _ in range(n_splits)]
    
    for group_name, group_patients in groups.items():
        n_per_fold = len(group_patients) // n_splits
        remainder = len(group_patients) % n_splits
        
        idx = 0
        for fold_idx in range(n_splits):
            n_this_fold = n_per_fold + (1 if fold_idx < remainder else 0)
            fold_val_patients[fold_idx].extend(group_patients[idx:idx + n_this_fold])
            idx += n_this_fold
    
    # Create train/val splits
    all_patients = patient_profiles['patient_id'].values
    splits = []
    
    for fold_idx in range(n_splits):
        val_patients = np.array(fold_val_patients[fold_idx])
        train_patients = np.array([p for p in all_patients if p not in val_patients])
        splits.append((train_patients, val_patients))
    
    return splits


def find_optimal_threshold(y_true, y_prob, metric='f1'):
    """Find optimal classification threshold."""
    from sklearn.metrics import f1_score, confusion_matrix
    
    best_thresh, best_score = 0.5, 0.0
    
    for thresh in np.linspace(0.01, 0.99, 100):
        y_pred = (y_prob >= thresh).astype(int)
        if len(np.unique(y_pred)) < 2:
            continue
        
        if metric == 'f1':
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == 'youden':
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
            sens = tp/(tp+fn) if (tp+fn) > 0 else 0
            spec = tn/(tn+fp) if (tn+fp) > 0 else 0
            score = sens + spec - 1
        else:
            score = f1_score(y_true, y_pred, zero_division=0)
        
        if score > best_score:
            best_score = score
            best_thresh = thresh
    
    return best_thresh, best_score


# =============================================================================
# MULTI-VIEW CONTRASTIVE CLASSIFIER
# If you don't have this in a separate file, add it here
# =============================================================================

class MultiViewContrastiveClassifier(nn.Module):
    """
    Multi-view classifier with contrastive learning branches.
    
    Architecture:
    - Shared CNN-ViT encoder (from pretrained MAE)
    - Disease branch: Supervised contrastive for VTE+/VTE-
    - View branch: View-specific contrastive learning
    - Classification head
    """
    
    def __init__(
        self,
        base_encoder,  # Your VTE_Classifier or encoder
        embed_dim: int = 768,
        proj_dim: int = 128,
        num_classes: int = 2,
        views: list = ['2ch', '3ch', '4ch'],
    ):
        super().__init__()
        
        self.encoder = base_encoder
        self.views = views
        self.embed_dim = embed_dim
        
        # Disease projection head (for supervised contrastive)
        self.disease_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, proj_dim),
        )
        
        # View projection head (for view contrastive)
        self.view_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, proj_dim),
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, num_classes),
        )
    
    def encode_view(self, x):
        """Encode a single view. x: (B, 1, H, W, T)"""
        # Reshape for encoder: (B, 1, H, W, T) -> (B, C, H, W, T)
        if hasattr(self.encoder, 'encoder_down'):
            skips, tokens = self.encoder.encoder_down(x)
            tokens_enc = self.encoder.encoder(tokens)
            # Use CLS token
            features = tokens_enc[:, 0, :]
        else:
            # Fallback: use encoder directly
            features = self.encoder(x)
        
        return features
    
    def forward(self, views_data: dict, view_mask: torch.Tensor):
        """
        Args:
            views_data: Dict[view_name -> (B, 1, H, W, T)]
            view_mask: (B, n_views) boolean mask
            
        Returns:
            Dict with logits, disease_embeddings, view_embeddings
        """
        batch_size = view_mask.shape[0]
        device = view_mask.device
        
        all_features = []
        disease_embeddings = {}
        view_embeddings = {}
        
        for v_idx, view in enumerate(self.views):
            if view not in views_data:
                continue
            
            x = views_data[view]  # (B, 1, H, W, T)
            
            # Get features for this view
            features = self.encode_view(x)  # (B, embed_dim)
            
            # Store for fusion (only valid samples)
            valid_mask = view_mask[:, v_idx]
            
            # Disease projection
            disease_emb = self.disease_proj(features)
            disease_embeddings[view] = disease_emb
            
            # View projection
            view_emb = self.view_proj(features)
            view_embeddings[view] = view_emb
            
            # Collect for classification
            all_features.append((features, valid_mask))
        
        # Fuse features from all views (mean pooling over available views)
        fused = torch.zeros(batch_size, self.embed_dim, device=device)
        counts = torch.zeros(batch_size, 1, device=device)
        
        for features, valid_mask in all_features:
            fused += features * valid_mask.unsqueeze(1).float()
            counts += valid_mask.unsqueeze(1).float()
        
        fused = fused / (counts + 1e-8)
        
        # Classification
        logits = self.classifier(fused)
        
        return {
            'logits': logits,
            'features': fused,
            'disease_embeddings': disease_embeddings,
            'view_embeddings': view_embeddings,
        }
    
    def load_pretrained(self, ckpt_path: str):
        """Load pretrained encoder weights."""
        if not os.path.exists(ckpt_path):
            print(f"Warning: Checkpoint not found: {ckpt_path}")
            return self
        
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if 'model' in state_dict:
            state_dict = state_dict['model']
        
        # Load encoder weights
        encoder_dict = {}
        for k, v in state_dict.items():
            if k.startswith('encoder'):
                encoder_dict[k] = v
        
        missing, unexpected = self.encoder.load_state_dict(encoder_dict, strict=False)
        print(f"Loaded pretrained: {len(encoder_dict)} keys, {len(missing)} missing")
        
        return self


def build_contrastive_model(config: DictConfig) -> MultiViewContrastiveClassifier:
    """Build multi-view contrastive classifier from config."""
    
    # Build base encoder
    base_encoder = build_classifier_model(config)
    
    # Get embed dim from config
    model_cfg = get_model_config(config.model.size)
    embed_dim = model_cfg['enc_embed_dim']
    
    model = MultiViewContrastiveClassifier(
        base_encoder=base_encoder,
        embed_dim=embed_dim,
        proj_dim=config.model.get('proj_dim', 128),
        num_classes=config.model.get('num_classes', 2),
        views=list(config.data.get('views', VIEWS)),
    )
    
    return model


# =============================================================================
# DATALOADER CREATION
# =============================================================================

def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: DictConfig,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and val dataloaders."""
    
    views = list(config.data.get('views', VIEWS))
    data_root = config.data.get('root_dir', '')
    
    # Normalization
    normalize_mode = config.data.get('normalize_mode', 'percentile')
    norm_mean = 0.5
    norm_std = 0.5
    
    if hasattr(config.data, 'mean') and config.data.mean is not None:
        normalize_mode = 'standard'
        norm_mean = float(config.data.mean[0]) if hasattr(config.data.mean, '__iter__') else float(config.data.mean)
        norm_std = float(config.data.std[0]) if hasattr(config.data.std, '__iter__') else float(config.data.std)
    
    # Training transform
    train_transform = MultiViewTemporalTransform(
        random_horizontal_flip=config.transform.train.get('random_horizontal_flip', 0.5),
        random_rotation=config.transform.train.get('random_rotation', 10),
        random_scale=tuple(config.transform.train.get('random_scale', [0.95, 1.05])),
        random_translate=tuple(config.transform.train.get('random_translate', [0.05, 0.05])),
        random_gamma=tuple(config.transform.train.get('random_gamma', [0.9, 1.1])),
        random_brightness=config.transform.train.get('random_brightness', 0.1),
        random_contrast=config.transform.train.get('random_contrast', 0.1),
    )
    
    # Datasets
    train_dataset = MultiViewVTEDataset(
        data_root=data_root,
        labels_df=train_df,
        n_frames=config.data.n_frames,
        image_size=tuple(config.data.image_size),
        transform=train_transform,
        views=views,
        is_train=True,
        include_uncertain=False,
        normalize_mode=normalize_mode,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    
    val_dataset = MultiViewVTEDataset(
        data_root=data_root,
        labels_df=val_df,
        n_frames=config.data.n_frames,
        image_size=tuple(config.data.image_size),
        transform=None,
        views=views,
        is_train=False,
        include_uncertain=False,
        normalize_mode=normalize_mode,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    
    # Weighted sampler for class balance
    labels = [train_dataset.patient_data[p]['label'] for p in train_dataset.patient_ids]
    n_pos = sum(1 for l in labels if l == 1)
    n_neg = sum(1 for l in labels if l == 0)
    
    weight_pos = len(labels) / (2 * n_pos) if n_pos > 0 else 1.0
    weight_neg = len(labels) / (2 * n_neg) if n_neg > 0 else 1.0
    
    sample_weights = [weight_pos if l == 1 else weight_neg for l in labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        sampler=sampler,
        num_workers=config.train.get('n_workers', 4),
        pin_memory=config.train.get('pin_memory', True),
        collate_fn=multiview_collate_fn,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.get('n_workers', 4),
        pin_memory=config.train.get('pin_memory', True),
        collate_fn=multiview_collate_fn,
    )
    
    return train_loader, val_loader


# =============================================================================
# TRAINING AND EVALUATION
# =============================================================================

def train_epoch(model, loader, optimizer, loss_fn, device, config, epoch):
    """Train for one epoch."""
    model.train()
    
    all_losses = defaultdict(list)
    all_probs, all_labels = [], []
    
    pbar = tqdm(loader, desc=f"Train Epoch {epoch}")
    
    for batch in pbar:
        views_data = {k: v.to(device) for k, v in batch['views'].items()}
        view_mask = batch['view_mask'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(views_data, view_mask)
        
        total_loss, loss_dict = loss_fn(
            logits=outputs['logits'],
            labels=labels,
            disease_embeddings=outputs.get('disease_embeddings', {}),
            view_embeddings=outputs.get('view_embeddings', {}),
            view_mask=view_mask,
        )
        
        total_loss.backward()
        
        if config.train.get('clip_grad', 0) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.clip_grad)
        
        optimizer.step()
        
        for k, v in loss_dict.items():
            all_losses[k].append(v)
        
        with torch.no_grad():
            probs = F.softmax(outputs['logits'], dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': f"{loss_dict['total']:.4f}"})
    
    metrics = {k: np.mean(v) for k, v in all_losses.items()}
    metrics['loss'] = metrics.get('total', 0)
    
    return metrics


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    """Evaluate on validation set."""
    model.eval()
    
    all_losses = defaultdict(list)
    all_probs, all_labels, all_pids = [], [], []
    
    for batch in loader:
        views_data = {k: v.to(device) for k, v in batch['views'].items()}
        view_mask = batch['view_mask'].to(device)
        labels = batch['label'].to(device)
        
        outputs = model(views_data, view_mask)
        
        total_loss, loss_dict = loss_fn(
            logits=outputs['logits'],
            labels=labels,
            disease_embeddings=outputs.get('disease_embeddings', {}),
            view_embeddings=outputs.get('view_embeddings', {}),
            view_mask=view_mask,
        )
        
        for k, v in loss_dict.items():
            all_losses[k].append(v)
        
        probs = F.softmax(outputs['logits'], dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())
        all_pids.extend(batch['patient_id'])
    
    # Metrics
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Find optimal threshold
    opt_thresh, _ = find_optimal_threshold(all_labels, all_probs, metric='f1')
    all_preds = (all_probs >= opt_thresh).astype(int)
    
    metrics = {k: np.mean(v) for k, v in all_losses.items()}
    metrics['loss'] = metrics.get('total', 0)
    
    # Classification metrics
    clf_metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics.update(clf_metrics)
    metrics['threshold'] = opt_thresh
    
    predictions = {
        'patient_ids': all_pids,
        'y_true': all_labels,
        'y_prob': all_probs,
        'y_pred': all_preds,
    }
    
    return metrics, predictions


def train_fold(
    fold_idx: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: DictConfig,
    device: torch.device,
    output_dir: Path,
    wandb_logger: Optional[WandbKFoldLogger] = None,
):
    """Train a single fold with wandb logging."""
    
    print(f"\n{'='*60}")
    print(f"FOLD {fold_idx + 1}")
    print(f"{'='*60}")
    
    fold_dir = output_dir / f'fold_{fold_idx + 1}'
    fold_dir.mkdir(exist_ok=True)
    
    # Start wandb logging for this fold
    if wandb_logger:
        wandb_logger.start_fold(fold_idx)
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(train_df, val_df, config)
    
    # Build model
    model = build_contrastive_model(config).to(device)
    
    # Load pretrained
    if hasattr(config.train, 'pretrain_ckpt') and config.train.pretrain_ckpt:
        if os.path.exists(config.train.pretrain_ckpt):
            model.load_pretrained(config.train.pretrain_ckpt)
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Optimizer & Scheduler - use custom optimizer for contrastive model
    optimizer = create_optimizer_for_contrastive(
        model=model,
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
        betas=tuple(config.train.betas),
        layer_decay=config.train.get('layer_decay', 1.0),
        encoder_lr_scale=config.train.get('encoder_lr_scale', 0.1),
    )
    
    scheduler = create_scheduler(
        optimizer=optimizer,
        n_epochs=config.train.n_epochs,
        n_warmup_epochs=config.train.get('n_warmup_epochs', 5),
        min_lr=config.train.get('min_lr', 1e-6),
    )
    
    # Loss
    class_weights = None
    if hasattr(config.loss, 'class_weights') and config.loss.class_weights:
        class_weights = torch.tensor(list(config.loss.class_weights), dtype=torch.float32)
    
    loss_fn = MultiViewContrastiveLoss(
        temperature_disease=config.loss.get('temperature_disease', 0.07),
        temperature_view=config.loss.get('temperature_view', 0.5),
        lambda_cls=config.loss.get('lambda_cls', 1.0),
        lambda_disease=config.loss.get('lambda_disease', 0.3),
        lambda_view=config.loss.get('lambda_view', 0.8),
        class_weights=class_weights,
        label_smoothing=config.loss.get('label_smoothing', 0.05),
        views=list(config.data.get('views', VIEWS)),
    )
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.train.get('patience', 20),
        min_delta=0.001,
        mode='max',
    )
    
    # Training loop
    best_auc = 0.0
    best_metrics = {}
    best_predictions = {}
    
    for epoch in range(1, config.train.n_epochs + 1):
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, loss_fn, device, config, epoch)
        
        # Validate
        val_metrics, predictions = evaluate(model, val_loader, loss_fn, device)
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update scheduler
        scheduler.step()
        
        # Log to wandb
        if wandb_logger:
            wandb_logger.log_epoch(
                epoch=epoch,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                lr=current_lr,
            )
        
        # Check best
        current_auc = val_metrics.get('auc_roc', 0)
        if current_auc > best_auc:
            best_auc = current_auc
            best_metrics = val_metrics.copy()
            best_predictions = predictions.copy()
            
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=val_metrics,
                output_dir=str(fold_dir),
                filename='best_model.pt',
            )
        
        # Print progress
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}: Train Loss={train_metrics['loss']:.4f}, "
                  f"Val AUC={val_metrics.get('auc_roc', 0):.4f}, F1={val_metrics.get('f1', 0):.4f}")
        
        if early_stopping(current_auc):
            print(f"Early stopping at epoch {epoch}")
            break
    
    # Log fold summary to wandb
    if wandb_logger and best_predictions:
        wandb_logger.log_fold_summary(
            fold_idx=fold_idx,
            best_metrics=best_metrics,
            y_true=best_predictions['y_true'],
            y_prob=best_predictions['y_prob'],
            y_pred=best_predictions['y_pred'],
        )
        wandb_logger.end_fold()
    
    # Save fold results
    with open(fold_dir / 'best_metrics.json', 'w') as f:
        json.dump({k: float(v) if isinstance(v, (np.floating, float)) else v 
                   for k, v in best_metrics.items()}, f, indent=2)
    
    # Cleanup
    del model, optimizer
    torch.cuda.empty_cache()
    
    return best_metrics, best_predictions


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_root', type=str, default="data")
    # Wandb arguments
    parser.add_argument('--wandb_project', type=str, default='vte_kfold', 
                       help='Wandb project name')
    parser.add_argument('--wandb_entity', type=str, default=None,
                       help='Wandb entity (team/username)')
    parser.add_argument('--no_wandb', action='store_true',
                       help='Disable wandb logging')
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    if args.data_root:
        config.data.root_dir = args.data_root
    
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")
    
    # Load data - combine train + val for K-fold
    data_root = config.data.get('root_dir', '')
    train_csv = os.path.join("/project/jxie_group/Chuankai/iPrime/CineMA-cardiac/CineMA-main/cinema/classification/VTE_mltview_conts_cls/", config.data.train_csv)
    val_csv = os.path.join("/project/jxie_group/Chuankai/iPrime/CineMA-cardiac/CineMA-main/cinema/classification/VTE_mltview_conts_cls/", config.data.val_csv)
    
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    full_df = pd.concat([train_df, val_df], ignore_index=True)
    
    print(f"\nTotal data: {len(full_df)} samples, {full_df['patient_id'].nunique()} patients")
    
    # Output dir
    output_dir = Path(config.output.dir) / f'kfold_{args.n_folds}fold'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize wandb logger
    use_wandb = not args.no_wandb and WANDB_AVAILABLE
    
    # Get wandb settings from config or args
    wandb_project = args.wandb_project
    wandb_entity = args.wandb_entity
    
    if hasattr(config, 'logging') and hasattr(config.logging, 'wandb'):
        if config.logging.wandb.get('project'):
            wandb_project = config.logging.wandb.project
        if config.logging.wandb.get('entity'):
            wandb_entity = config.logging.wandb.entity
    
    # Convert config to dict for wandb
    config_dict = OmegaConf.to_container(config, resolve=True)
    config_dict['n_folds'] = args.n_folds
    config_dict['seed'] = args.seed
    
    wandb_logger = WandbKFoldLogger(
        project=wandb_project,
        entity=wandb_entity,
        config=config_dict,
        n_folds=args.n_folds,
        output_dir=str(output_dir),
        enabled=use_wandb,
    )
    
    # Create folds
    folds = create_kfold_splits(full_df, n_splits=args.n_folds, seed=args.seed)
    
    # Train each fold
    all_results = []
    all_predictions = []
    
    for fold_idx, (fold_train_df, fold_val_df) in enumerate(folds):
        metrics, predictions = train_fold(
            fold_idx=fold_idx,
            train_df=fold_train_df,
            val_df=fold_val_df,
            config=config,
            device=device,
            output_dir=output_dir,
            wandb_logger=wandb_logger,
        )
        
        all_results.append({'fold': fold_idx + 1, **metrics})
        all_predictions.append(predictions)
    
    # Aggregate results
    print("\n" + "=" * 60)
    print("K-FOLD CROSS-VALIDATION SUMMARY")
    print("=" * 60)
    
    metrics_agg = defaultdict(list)
    for r in all_results:
        for k, v in r.items():
            if isinstance(v, (int, float)) and k != 'fold':
                metrics_agg[k].append(v)
    
    print(f"\n{'Metric':<15} {'Mean':>10} {'Std':>10} {'Values'}")
    print("-" * 60)
    
    summary = {}
    for metric in ['auc_roc', 'auc_pr', 'f1', 'accuracy', 'sensitivity', 'specificity']:
        if metric in metrics_agg:
            values = metrics_agg[metric]
            mean = np.mean(values)
            std = np.std(values)
            summary[metric] = {'mean': mean, 'std': std, 'values': values}
            print(f"{metric:<15} {mean:>10.4f} {std:>10.4f} {[round(v, 3) for v in values]}")
    
    # Calculate pooled metrics (optional)
    pooled_metrics = None
    if all_predictions:
        y_true_pooled = np.concatenate([p['y_true'] for p in all_predictions])
        y_prob_pooled = np.concatenate([p['y_prob'] for p in all_predictions])
        y_pred_pooled = np.concatenate([p['y_pred'] for p in all_predictions])
        
        pooled_metrics = compute_metrics(y_true_pooled, y_pred_pooled, y_prob_pooled)
        
        print("\n" + "-" * 60)
        print("POOLED METRICS (all samples predicted once):")
        for k, v in pooled_metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
    
    # Log K-fold summary to wandb
    wandb_logger.log_kfold_summary(
        fold_results=all_results,
        aggregated=summary,
        pooled_metrics=pooled_metrics,
    )
    
    # Save summary to file
    with open(output_dir / 'cv_summary.json', 'w') as f:
        json.dump({
            'n_folds': args.n_folds,
            'seed': args.seed,
            'fold_results': all_results,
            'aggregated': {k: {'mean': v['mean'], 'std': v['std']} for k, v in summary.items()},
            'pooled_metrics': pooled_metrics,
        }, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")
    if use_wandb:
        print(f"Wandb logs: https://wandb.ai/{wandb_entity or 'your-entity'}/{wandb_project}")


if __name__ == '__main__':
    main()