#!/usr/bin/env python3
"""
Test single-view models for each view separately.

This script trains a separate model for each cardiac view (2ch, 3ch, 4ch)
to determine if the multi-view fusion is causing issues or if there's a
more fundamental problem with the model/data.

Usage:
    python -m src.test_single_views --view 3ch
    python -m src.test_single_views --view 4ch
    python -m src.test_single_views --view 2ch
    python -m src.test_single_views --all
"""

import os
import sys
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model_multiview_fixed import (
    DownsampleEncoder, ViTEncoder, MultiScaleFusion, init_weights
)


# ============================================================================
# Single-View Dataset
# ============================================================================

class SingleViewDataset(Dataset):
    """Dataset for a single cardiac view."""
    
    def __init__(self, df: pd.DataFrame, view: str, normalize_mode: str = 'percentile'):
        """
        Args:
            df: DataFrame with columns [patient_id, label, {view}_path]
            view: Which view to load ('2ch', '3ch', '4ch')
            normalize_mode: 'percentile' or 'minmax'
        """
        self.view = view
        self.normalize_mode = normalize_mode
        
        # Filter to patients that have this view
        path_col = f'{view}_path'
        self.df = df[df[path_col].notna() & (df[path_col] != '')].copy()
        self.df = self.df.reset_index(drop=True)
        
        # Group by patient (take first row per patient)
        self.patient_df = self.df.groupby('patient_id').first().reset_index()
        
        print(f"SingleViewDataset({view}): {len(self.patient_df)} patients")
    
    def __len__(self):
        return len(self.patient_df)
    
    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize to [-1, 1] range."""
        if self.normalize_mode == 'percentile':
            p1, p99 = np.percentile(x, [1, 99])
            x = np.clip(x, p1, p99)
            if p99 > p1:
                x = (x - p1) / (p99 - p1)  # [0, 1]
            else:
                x = np.zeros_like(x)
            x = x * 2 - 1  # [-1, 1]
        else:
            xmin, xmax = x.min(), x.max()
            if xmax > xmin:
                x = (x - xmin) / (xmax - xmin) * 2 - 1
            else:
                x = np.zeros_like(x)
        return x.astype(np.float32)
    
    def __getitem__(self, idx):
        row = self.patient_df.iloc[idx]
        
        # Load view data
        path = row[f'{self.view}_path']
        data = np.load(path)
        data = self.normalize(data)
        
        # Add channel dimension: (H, W, T) -> (1, H, W, T)
        data = data[np.newaxis, ...]
        
        return {
            'data': torch.from_numpy(data),
            'label': int(row['label']),
            'patient_id': row['patient_id'],
        }


# ============================================================================
# Single-View Classifier
# ============================================================================

class SingleViewClassifier(nn.Module):
    """Classifier for a single cardiac view."""
    
    def __init__(
        self,
        image_size=(224, 224, 20),
        in_chans=1,
        patch_size=(4, 4, 4),
        scale_factor=(2, 2, 1),
        conv_chans=[64, 128],
        conv_n_blocks=2,
        embed_dim=768,
        depth=12,
        n_heads=12,
        mlp_ratio=4,
        num_classes=2,
        drop_path=0.1,
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        
        # CNN encoder
        self.encoder_down = DownsampleEncoder(
            image_size=image_size,
            in_chans=in_chans,
            patch_size=patch_size,
            scale_factor=scale_factor,
            conv_chans=conv_chans,
            conv_n_blocks=conv_n_blocks,
            embed_dim=embed_dim,
        )
        
        # ViT encoder
        self.encoder = ViTEncoder(
            embed_dim=embed_dim,
            depth=depth,
            n_heads=n_heads,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
        )
        
        # Multi-scale fusion
        self.encoder_fusion = MultiScaleFusion(
            image_size=image_size,
            patch_size=patch_size,
            scale_factor=scale_factor,
            conv_chans=conv_chans,
            embed_dim=embed_dim,
        )
        
        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes),
        )
        
        self.apply(init_weights)
    
    def forward(self, x):
        """
        Args:
            x: (B, 1, H, W, T)
        Returns:
            logits: (B, num_classes)
        """
        # CNN encoder
        skips, tokens = self.encoder_down(x)
        
        # ViT encoder
        tokens_enc = self.encoder(tokens)
        
        # Multi-scale fusion
        tokens_fused = self.encoder_fusion(skips, tokens_enc[:, 1:, :], None)
        
        # Feature extraction (CLS + patch mean)
        cls_token = tokens_enc[:, 0, :]
        patch_mean = tokens_fused.mean(dim=1)
        features = cls_token + patch_mean
        
        # Classification
        logits = self.head(features)
        
        return logits
    
    def forward_with_diagnostics(self, x):
        """Forward pass with detailed diagnostics."""
        diag = {}
        
        diag['input_mean'] = x.mean().item()
        diag['input_std'] = x.std().item()
        diag['input_sample_var'] = x.std(dim=0).mean().item()
        
        # CNN encoder
        skips, tokens = self.encoder_down(x)
        diag['tokens_mean'] = tokens.mean().item()
        diag['tokens_std'] = tokens.std().item()
        
        # ViT encoder
        tokens_enc = self.encoder(tokens)
        cls_token = tokens_enc[:, 0, :]
        diag['cls_mean'] = cls_token.mean().item()
        diag['cls_std'] = cls_token.std().item()
        diag['cls_sample_std'] = cls_token.std(dim=0).mean().item()
        
        # Multi-scale fusion
        tokens_fused = self.encoder_fusion(skips, tokens_enc[:, 1:, :], None)
        patch_mean = tokens_fused.mean(dim=1)
        
        # Features
        features = cls_token + patch_mean
        diag['features_mean'] = features.mean().item()
        diag['features_std'] = features.std().item()
        diag['features_sample_std'] = features.std(dim=0).mean().item()
        
        # Logits
        logits = self.head(features)
        probs = F.softmax(logits, dim=1)[:, 1]
        diag['logits_mean'] = logits.mean().item()
        diag['logits_std'] = logits.std().item()
        diag['probs_mean'] = probs.mean().item()
        diag['probs_std'] = probs.std().item()
        diag['probs_min'] = probs.min().item()
        diag['probs_max'] = probs.max().item()
        
        return logits, diag


# ============================================================================
# Training Functions
# ============================================================================

def load_pretrained_weights(model, ckpt_path, view):
    """Load pretrained weights from multi-view MAE checkpoint."""
    print(f"Loading pretrained weights from {ckpt_path}")
    
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if 'model' in ckpt:
        ckpt = ckpt['model']
    
    loaded = 0
    
    # Load encoder_down weights for this specific view
    enc_down_dict = {}
    for k, v in ckpt.items():
        if k.startswith(f'encoder_down.{view}.'):
            new_k = k.replace(f'encoder_down.{view}.', '')
            enc_down_dict[new_k] = v
    
    if enc_down_dict:
        missing, unexpected = model.encoder_down.load_state_dict(enc_down_dict, strict=False)
        print(f"  encoder_down: loaded {len(enc_down_dict) - len(unexpected)}, missing {len(missing)}")
        loaded += len(enc_down_dict) - len(unexpected)
    
    # Load encoder_fusion weights for this specific view
    fusion_dict = {}
    for k, v in ckpt.items():
        if k.startswith(f'encoder_fusion.{view}.'):
            new_k = k.replace(f'encoder_fusion.{view}.', '')
            fusion_dict[new_k] = v
    
    if fusion_dict:
        missing, unexpected = model.encoder_fusion.load_state_dict(fusion_dict, strict=False)
        print(f"  encoder_fusion: loaded {len(fusion_dict) - len(unexpected)}, missing {len(missing)}")
        loaded += len(fusion_dict) - len(unexpected)
    
    # Load shared ViT encoder weights
    vit_dict = {}
    for k, v in ckpt.items():
        if k.startswith('encoder.'):
            new_k = k.replace('encoder.', '')
            vit_dict[new_k] = v
    
    if vit_dict:
        missing, unexpected = model.encoder.load_state_dict(vit_dict, strict=False)
        print(f"  encoder (ViT): loaded {len(vit_dict) - len(unexpected)}, missing {len(missing)}")
        loaded += len(vit_dict) - len(unexpected)
    
    print(f"  Total loaded: {loaded} keys")
    return loaded


def train_one_epoch(model, dataloader, optimizer, loss_fn, device):
    """Train for one epoch."""
    model.train()
    
    all_probs = []
    all_labels = []
    total_loss = 0
    n_batches = 0
    
    for batch in dataloader:
        data = batch['data'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        logits = model(data)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        
        probs = F.softmax(logits.detach(), dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        total_loss += loss.item()
        n_batches += 1
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Find optimal threshold
    best_f1 = 0
    best_thresh = 0.5
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = (all_probs >= thresh).astype(int)
        f1 = f1_score(all_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    
    preds = (all_probs >= best_thresh).astype(int)
    
    metrics = {
        'loss': total_loss / n_batches,
        'accuracy': accuracy_score(all_labels, preds),
        'f1': f1_score(all_labels, preds, zero_division=0),
        'auc_roc': roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5,
        'threshold': best_thresh,
        'prob_mean': all_probs.mean(),
        'prob_std': all_probs.std(),
    }
    
    return metrics


def validate(model, dataloader, loss_fn, device, threshold=0.5):
    """Validate model."""
    model.eval()
    
    all_probs = []
    all_labels = []
    total_loss = 0
    n_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            data = batch['data'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(data)
            loss = loss_fn(logits, labels)
            
            probs = F.softmax(logits, dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total_loss += loss.item()
            n_batches += 1
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Find optimal threshold
    best_f1 = 0
    best_thresh = threshold
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = (all_probs >= thresh).astype(int)
        f1 = f1_score(all_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    
    preds = (all_probs >= best_thresh).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(all_labels, preds, labels=[0, 1]).ravel() if len(np.unique(all_labels)) > 1 else (0, 0, 0, 0)
    
    metrics = {
        'loss': total_loss / n_batches if n_batches > 0 else 0,
        'accuracy': accuracy_score(all_labels, preds),
        'f1': f1_score(all_labels, preds, zero_division=0),
        'precision': precision_score(all_labels, preds, zero_division=0),
        'recall': recall_score(all_labels, preds, zero_division=0),
        'auc_roc': roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5,
        'auc_pr': average_precision_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5,
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'threshold': best_thresh,
        'prob_mean': all_probs.mean(),
        'prob_std': all_probs.std(),
        'prob_min': all_probs.min(),
        'prob_max': all_probs.max(),
    }
    
    return metrics


def run_diagnostics(model, dataloader, device, view):
    """Run detailed diagnostics on the model."""
    model.eval()
    
    print(f"\n{'='*60}")
    print(f"DIAGNOSTICS FOR VIEW: {view}")
    print(f"{'='*60}")
    
    with torch.no_grad():
        batch = next(iter(dataloader))
        data = batch['data'].to(device)
        labels = batch['label']
        
        print(f"\nBatch: {len(data)} samples, labels: {labels.tolist()}")
        
        logits, diag = model.forward_with_diagnostics(data)
        
        print(f"\nInput:")
        print(f"  mean={diag['input_mean']:.4f}, std={diag['input_std']:.4f}")
        print(f"  sample_variation={diag['input_sample_var']:.6f}")
        
        print(f"\nTokens (after CNN):")
        print(f"  mean={diag['tokens_mean']:.4f}, std={diag['tokens_std']:.4f}")
        
        print(f"\nCLS token (after ViT):")
        print(f"  mean={diag['cls_mean']:.4f}, std={diag['cls_std']:.4f}")
        print(f"  sample_std={diag['cls_sample_std']:.6f}")
        
        print(f"\nFeatures:")
        print(f"  mean={diag['features_mean']:.4f}, std={diag['features_std']:.4f}")
        print(f"  sample_std={diag['features_sample_std']:.6f}")
        
        print(f"\nOutput:")
        print(f"  logits: mean={diag['logits_mean']:.4f}, std={diag['logits_std']:.4f}")
        print(f"  probs: mean={diag['probs_mean']:.4f}, std={diag['probs_std']:.6f}")
        print(f"  probs range: [{diag['probs_min']:.4f}, {diag['probs_max']:.4f}]")
        
        # Diagnosis
        print(f"\nDIAGNOSIS:")
        if diag['probs_std'] < 0.01:
            print(f"  [CRITICAL] Output probabilities have very low variance!")
            if diag['cls_sample_std'] < 0.01:
                print(f"  → Problem is in ViT encoder (CLS tokens are too similar)")
            elif diag['features_sample_std'] < 0.01:
                print(f"  → Problem is in feature extraction")
            else:
                print(f"  → Problem is in classification head")
        elif diag['probs_std'] < 0.1:
            print(f"  [WARNING] Low output variance - model may not be learning well")
        else:
            print(f"  [OK] Model produces varied outputs")
    
    print(f"{'='*60}\n")


def train_single_view(view, data_csv, pretrained_path, output_dir, n_epochs=30, device='cuda'):
    """Train a single-view model."""
    print(f"\n{'#'*60}")
    print(f"# TRAINING SINGLE-VIEW MODEL: {view}")
    print(f"{'#'*60}\n")
    
    # Load data
    df = pd.read_csv(data_csv)
    
    # Split data
    from sklearn.model_selection import train_test_split
    patients = df.groupby('patient_id').first().reset_index()
    
    train_patients, temp_patients = train_test_split(
        patients, test_size=0.2, stratify=patients['label'], random_state=42
    )
    val_patients, test_patients = train_test_split(
        temp_patients, test_size=0.5, stratify=temp_patients['label'], random_state=42
    )
    
    train_df = df[df['patient_id'].isin(train_patients['patient_id'])]
    val_df = df[df['patient_id'].isin(val_patients['patient_id'])]
    test_df = df[df['patient_id'].isin(test_patients['patient_id'])]
    
    # Create datasets
    train_dataset = SingleViewDataset(train_df, view)
    val_dataset = SingleViewDataset(val_df, view)
    test_dataset = SingleViewDataset(test_df, view)
    
    print(f"Dataset sizes: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
    
    if len(train_dataset) < 10:
        print(f"[ERROR] Not enough training samples for view {view}!")
        return None
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    # Create model
    model = SingleViewClassifier(
        image_size=(224, 224, 20),
        patch_size=(4, 4, 4),
        scale_factor=(2, 2, 1),
        conv_chans=[64, 128],
        embed_dim=768,
        depth=12,
        n_heads=12,
        drop_path=0.1,
    )
    model = model.to(device)
    
    # Load pretrained weights
    if pretrained_path and os.path.exists(pretrained_path):
        load_pretrained_weights(model, pretrained_path, view)
    
    # Run diagnostics before training
    run_diagnostics(model, train_loader, device, view)
    
    # Loss function with class weights
    train_labels = train_dataset.patient_df['label'].values
    n_pos = (train_labels == 1).sum()
    n_neg = (train_labels == 0).sum()
    weight_pos = len(train_labels) / (2 * n_pos) if n_pos > 0 else 1.0
    weight_neg = len(train_labels) / (2 * n_neg) if n_neg > 0 else 1.0
    class_weights = torch.tensor([weight_neg, weight_pos], dtype=torch.float32, device=device)
    print(f"Class weights: VTE- = {weight_neg:.3f}, VTE+ = {weight_pos:.3f}")
    
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    
    # Training loop
    best_auc = 0
    best_epoch = 0
    results = []
    
    for epoch in range(n_epochs):
        train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics = validate(model, val_loader, loss_fn, device, train_metrics['threshold'])
        
        print(f"Epoch {epoch:2d}: "
              f"train_loss={train_metrics['loss']:.4f}, train_auc={train_metrics['auc_roc']:.4f}, "
              f"val_auc={val_metrics['auc_roc']:.4f}, val_f1={val_metrics['f1']:.4f}, "
              f"prob_std={val_metrics['prob_std']:.4f}")
        
        results.append({
            'epoch': epoch,
            'train_loss': train_metrics['loss'],
            'train_auc': train_metrics['auc_roc'],
            'train_prob_std': train_metrics['prob_std'],
            'val_auc': val_metrics['auc_roc'],
            'val_f1': val_metrics['f1'],
            'val_prob_std': val_metrics['prob_std'],
        })
        
        if val_metrics['auc_roc'] > best_auc:
            best_auc = val_metrics['auc_roc']
            best_epoch = epoch
            # Save best model
            os.makedirs(output_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(output_dir, f'best_model_{view}.pt'))
    
    # Run diagnostics after training
    run_diagnostics(model, train_loader, device, view)
    
    # Test evaluation
    print(f"\n{'='*40}")
    print(f"TEST EVALUATION (view={view})")
    print(f"{'='*40}")
    
    # Load best model
    model.load_state_dict(torch.load(os.path.join(output_dir, f'best_model_{view}.pt')))
    test_metrics = validate(model, test_loader, loss_fn, device)
    
    print(f"Test AUC: {test_metrics['auc_roc']:.4f}")
    print(f"Test F1:  {test_metrics['f1']:.4f}")
    print(f"Test Sensitivity: {test_metrics['sensitivity']:.4f}")
    print(f"Test Specificity: {test_metrics['specificity']:.4f}")
    print(f"Test Prob Range: [{test_metrics['prob_min']:.4f}, {test_metrics['prob_max']:.4f}]")
    print(f"Test Prob Std: {test_metrics['prob_std']:.4f}")
    
    return {
        'view': view,
        'best_epoch': best_epoch,
        'best_val_auc': best_auc,
        'test_auc': test_metrics['auc_roc'],
        'test_f1': test_metrics['f1'],
        'test_sensitivity': test_metrics['sensitivity'],
        'test_specificity': test_metrics['specificity'],
        'test_prob_std': test_metrics['prob_std'],
        'results': results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--view', type=str, choices=['2ch', '3ch', '4ch'], help='View to train')
    parser.add_argument('--all', action='store_true', help='Train all views')
    parser.add_argument('--data', type=str, default='data/multiview_dataset.csv')
    parser.add_argument('--pretrained', type=str, default='outputs/pretrain_multiview/best_model.pt')
    parser.add_argument('--output', type=str, default='outputs/single_view_test')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    if args.all:
        views = ['2ch', '3ch', '4ch']
    elif args.view:
        views = [args.view]
    else:
        parser.error("Must specify --view or --all")
    
    all_results = {}
    
    for view in views:
        result = train_single_view(
            view=view,
            data_csv=args.data,
            pretrained_path=args.pretrained,
            output_dir=args.output,
            n_epochs=args.epochs,
            device=args.device,
        )
        if result:
            all_results[view] = result
    
    # Summary
    print(f"\n{'#'*60}")
    print("# SUMMARY")
    print(f"{'#'*60}\n")
    
    for view, result in all_results.items():
        print(f"{view}: test_auc={result['test_auc']:.4f}, test_f1={result['test_f1']:.4f}, "
              f"prob_std={result['test_prob_std']:.4f}")
    
    # Save results
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, 'summary.json'), 'w') as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'results'} 
                   for k, v in all_results.items()}, f, indent=2)


if __name__ == '__main__':
    main()