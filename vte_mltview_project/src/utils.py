"""Utility functions for VTE detection training."""

from __future__ import annotations

import os
import random
import json
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, precision_score, recall_score,
    confusion_matrix, average_precision_score, classification_report
)


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ============================================================================
# Data Splitting
# ============================================================================

def create_data_splits(
    labels_csv: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    output_dir: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create train/val/test splits with stratification.
    
    Returns:
        all_df: All data (for pretraining)
        train_df: Training data (certain labels only)
        val_df: Validation data (certain labels only)
        test_df: Test data (certain labels only)
    """
    df = pd.read_csv(labels_csv)
    
    # All data for pretraining
    all_df = df.copy()
    
    # Filter to certain samples for classification
    certain_df = df[~df['is_uncertain']].copy()
    
    # Stratified split
    train_val_df, test_df = train_test_split(
        certain_df,
        test_size=1 - train_ratio - val_ratio,
        stratify=certain_df['label'],
        random_state=seed,
    )
    
    val_size = val_ratio / (train_ratio + val_ratio)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        stratify=train_val_df['label'],
        random_state=seed,
    )
    
    print(f"Data splits created:")
    print(f"  All (pretrain): {len(all_df)} samples")
    print(f"  Train: {len(train_df)} samples (VTE+: {(train_df['label']==1).sum()}, VTE-: {(train_df['label']==0).sum()})")
    print(f"  Val: {len(val_df)} samples (VTE+: {(val_df['label']==1).sum()}, VTE-: {(val_df['label']==0).sum()})")
    print(f"  Test: {len(test_df)} samples (VTE+: {(test_df['label']==1).sum()}, VTE-: {(test_df['label']==0).sum()})")
    
    # Save splits
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        all_df.to_csv(output_dir / 'all_data.csv', index=False)
        train_df.to_csv(output_dir / 'train.csv', index=False)
        val_df.to_csv(output_dir / 'val.csv', index=False)
        test_df.to_csv(output_dir / 'test.csv', index=False)
        
        print(f"Splits saved to {output_dir}")
    
    return all_df, train_df, val_df, test_df


# ============================================================================
# Optimizer and Scheduler
# ============================================================================

def get_layer_id(name: str, n_layers: int) -> int:
    """Get layer ID for layer-wise learning rate decay."""
    if 'encoder_down' in name or 'encoder_fusion' in name:
        return 0
    if 'cls_token' in name or 'pos_embed' in name:
        return 0
    if 'encoder.blocks' in name:
        layer_id = int(name.split('.blocks.')[1].split('.')[0])
        return layer_id + 1
    return n_layers


def create_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple = (0.9, 0.999),
    layer_decay: float = 1.0,
) -> AdamW:
    """Create AdamW optimizer with optional layer-wise LR decay."""
    if layer_decay == 1.0:
        # No layer decay
        param_groups = [
            {'params': [p for p in model.parameters() if p.requires_grad]}
        ]
    else:
        # Layer-wise LR decay
        n_layers = len(model.encoder.blocks) if hasattr(model, 'encoder') else 1
        
        param_groups = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            
            layer_id = get_layer_id(name, n_layers)
            scale = layer_decay ** (n_layers - layer_id)
            
            # No weight decay for bias and norm
            if param.ndim == 1 or 'bias' in name:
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
    
    optimizer = AdamW(param_groups, lr=lr, weight_decay=weight_decay, betas=betas)
    return optimizer


def create_scheduler(
    optimizer,
    n_epochs: int,
    n_warmup_epochs: int,
    min_lr: float,
    schedule_type: str = 'cosine',
) -> torch.optim.lr_scheduler._LRScheduler:
    """Create learning rate scheduler."""
    if n_warmup_epochs > 0:
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=n_warmup_epochs,
        )
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=n_epochs - n_warmup_epochs,
            eta_min=min_lr,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[n_warmup_epochs],
        )
    else:
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=n_epochs,
            eta_min=min_lr,
        )
    
    return scheduler


# ============================================================================
# Loss Functions
# ============================================================================

class FocalLoss(nn.Module):
    """Focal Loss for imbalanced classification."""
    
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = 'mean',
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_los

class Logger:
    """Simple logger for training."""
    
    def __init__(self, output_dir: str, use_wandb: bool = False, wandb_config: Dict = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_file = self.output_dir / 'train.log'
        self.metrics_file = self.output_dir / 'metrics.json'
        
        self.use_wandb = use_wandb
        if use_wandb:
            import wandb
            wandb.init(
                project=wandb_config.get('project', 'vte'),
                entity=wandb_config.get('entity'),
                config=wandb_config.get('config'),
                dir=str(self.output_dir),
            )
            
            # Define custom x-axis for learning curves
            wandb.define_metric("epoch")
            wandb.define_metric("train/*", step_metric="epoch")
            wandb.define_metric("val/*", step_metric="epoch")
            wandb.define_metric("lr", step_metric="epoch")
        
        self.metrics_history = []
    
    def log(self, message: str):
        """Log a message."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_message = f"[{timestamp}] {message}"
        print(log_message)
        
        with open(self.log_file, 'a') as f:
            f.write(log_message + '\n')
    
    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ''):
        """Log metrics."""
        self.metrics_history.append({'step': step, 'prefix': prefix, **metrics})
        
        # Save to file
        with open(self.metrics_file, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
        
        # Log to wandb
        if self.use_wandb:
            import wandb
            log_dict = {f"{prefix}/{k}": v for k, v in metrics.items()}
            log_dict["epoch"] = step
            wandb.log(log_dict)
    
    def log_learning_curves(
        self, 
        epoch: int,
        train_metrics: Dict[str, float], 
        val_metrics: Dict[str, float],
    ):
        """Log train and val metrics together for learning curves."""
        if not self.use_wandb:
            return
        
        import wandb
        
        log_dict = {
            "epoch": epoch,
            # Learning rate
            "lr": train_metrics.get('lr', 0),
            # Loss curves
            "train/loss": train_metrics.get('loss', 0),
            "val/loss": val_metrics.get('loss', 0),
            # AUC curves
            "train/auc_roc": train_metrics.get('auc_roc', 0),
            "val/auc_roc": val_metrics.get('auc_roc', 0),
            # F1 curves
            "train/f1": train_metrics.get('f1', 0),
            "val/f1": val_metrics.get('f1', 0),
            # Sensitivity curves
            "train/sensitivity": train_metrics.get('sensitivity', 0),
            "val/sensitivity": val_metrics.get('sensitivity', 0),
            # Specificity curves
            "train/specificity": train_metrics.get('specificity', 0),
            "val/specificity": val_metrics.get('specificity', 0),
            # Accuracy curves
            "train/accuracy": train_metrics.get('accuracy', 0),
            "val/accuracy": val_metrics.get('accuracy', 0),
            # Threshold curves
            "train/threshold": train_metrics.get('threshold', 0.5),
            "val/threshold": val_metrics.get('threshold', 0.5),
        }
        
        wandb.log(log_dict)
    
    def log_confusion_matrix(
        self,
        y_true,
        y_pred,
        class_names: List[str] = ["VTE-", "VTE+"],
        title: str = "confusion_matrix",
    ):
        """Log confusion matrix to wandb using only matplotlib images."""
        if not self.use_wandb:
            return
        
        try:
            import wandb
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import seaborn as sns
            from sklearn.metrics import confusion_matrix
            
            # Convert to numpy
            y_true = np.array(y_true).flatten()
            y_pred = np.array(y_pred).flatten()
            
            cm = confusion_matrix(y_true, y_pred)
            
            # Create heatmap
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=class_names, yticklabels=class_names, ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title(title)
            plt.tight_layout()
            
            # Save locally first
            cm_path = self.output_dir / f'{title.replace("/", "_")}.png'
            fig.savefig(cm_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            
            # Log as image only
            wandb.log({title: wandb.Image(str(cm_path))})
            
            # Log raw values as scalars
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                wandb.log({
                    f"{title}/TN": tn,
                    f"{title}/FP": fp,
                    f"{title}/FN": fn,
                    f"{title}/TP": tp,
                })
                
        except Exception as e:
            print(f"Warning: Could not log confusion matrix: {e}")

    def log_roc_pr_curves(
        self,
        y_true,
        y_prob,
        prefix: str = "val",
    ):
        """Log ROC and PR curves using only matplotlib images."""
        if not self.use_wandb:
            return
        
        try:
            import wandb
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from sklearn.metrics import roc_curve, precision_recall_curve, auc
            
            # Convert to numpy
            y_true = np.array(y_true).flatten()
            y_prob = np.array(y_prob).flatten()
            
            # Only plot if we have both classes
            if len(np.unique(y_true)) < 2:
                return
            
            # ROC curve
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(fpr, tpr, 'b-', label=f'AUC = {roc_auc:.3f}')
            ax.plot([0, 1], [0, 1], 'k--')
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'{prefix} ROC Curve')
            ax.legend(loc='lower right')
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.05])
            plt.tight_layout()
            
            roc_path = self.output_dir / f'{prefix}_roc_curve.png'
            fig.savefig(roc_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            
            wandb.log({f"{prefix}/roc_curve": wandb.Image(str(roc_path))})
            
            # PR curve
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = auc(recall, precision)
            
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(recall, precision, 'b-', label=f'AP = {pr_auc:.3f}')
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_title(f'{prefix} Precision-Recall Curve')
            ax.legend(loc='lower left')
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.05])
            plt.tight_layout()
            
            pr_path = self.output_dir / f'{prefix}_pr_curve.png'
            fig.savefig(pr_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            
            wandb.log({f"{prefix}/pr_curve": wandb.Image(str(pr_path))})
            
        except Exception as e:
            print(f"Warning: Could not log ROC/PR curves: {e}")


def get_loss_function(
    config,
    class_weights: Optional[torch.Tensor] = None,
    device: torch.device = torch.device('cpu'),
) -> nn.Module:
    """Get loss function based on config."""
    loss_type = config.loss.type
    label_smoothing = config.loss.get('label_smoothing', 0.0)
    
    if loss_type == 'ce':
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    elif loss_type == 'weighted_ce':
        if class_weights is not None:
            class_weights = class_weights.to(device)
        return nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
        )
    
    elif loss_type == 'focal':
        gamma = config.loss.get('focal_gamma', 2.0)
        alpha = class_weights.to(device) if class_weights is not None else None
        return FocalLoss(gamma=gamma, alpha=alpha)
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


# ============================================================================
# Metrics
# ============================================================================

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """Compute classification metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, average='binary'),
        'precision': precision_score(y_true, y_pred, average='binary', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='binary', zero_division=0),
    }
    
    # AUC requires at least 2 classes
    if len(np.unique(y_true)) > 1:
        metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
        metrics['auc_pr'] = average_precision_score(y_true, y_prob)
    
    # Confusion matrix based metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return metrics

def log_confusion_matrix_wandb(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list = ["VTE-", "VTE+"],
    title: str = "Confusion Matrix",
    save_dir: str = "./outputs",
):
    """Log confusion matrix to wandb using only matplotlib (no wandb tables)."""
    try:
        import wandb
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix
        
        if wandb.run is None:
            return
        
        # Ensure numpy arrays
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        
        cm = confusion_matrix(y_true, y_pred)
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(title)
        plt.tight_layout()
        
        # Save locally first
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        cm_file = save_path / f'{title.replace(" ", "_").replace("/", "_")}.png'
        fig.savefig(cm_file, dpi=100, bbox_inches='tight')
        plt.close(fig)
        
        # Log as image (not table)
        wandb.log({title: wandb.Image(str(cm_file))})
        
        # Log raw values as scalars (no tables)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            wandb.log({
                f"{title}/TN": tn,
                f"{title}/FP": fp,
                f"{title}/FN": fn,
                f"{title}/TP": tp,
            })
        
    except Exception as e:
        print(f"Warning: Could not log confusion matrix: {e}")
        
        
def print_metrics(metrics: Dict[str, float], prefix: str = ''):
    """Print metrics in a formatted way."""
    print(f"{prefix}Metrics:")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  AUC-ROC:     {metrics.get('auc_roc', 0):.4f}")
    print(f"  AUC-PR:      {metrics.get('auc_pr', 0):.4f}")
    print(f"  F1:          {metrics['f1']:.4f}")
    print(f"  Sensitivity: {metrics['sensitivity']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")


# ============================================================================
# Checkpointing
# ============================================================================

def save_checkpoint(
    model: nn.Module,
    optimizer,
    scheduler,
    epoch: int,
    metrics: Dict[str, float],
    output_dir: str,
    filename: str = 'checkpoint.pt',
):
    """Save training checkpoint."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler else None,
        'metrics': metrics,
    }
    
    torch.save(checkpoint, output_dir / filename)


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer=None,
    scheduler=None,
) -> Dict[str, Any]:
    """Load training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu',weights_only = False)
    
    model.load_state_dict(checkpoint['model'])
    
    if optimizer and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    
    if scheduler and 'scheduler' in checkpoint and checkpoint['scheduler']:
        scheduler.load_state_dict(checkpoint['scheduler'])
    
    return checkpoint

# ============================================================================
# Miscellaneous
# ============================================================================

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_grad_norm(model: nn.Module) -> float:
    """Get gradient norm."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


class EarlyStopping:
    """Early stopping helper."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop