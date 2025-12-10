"""Multi-view VTE Classification Fine-tuning script.

Fine-tunes multi-view model with separate CNN encoders, MultiScaleFusion, and shared ViT.

Updated for model_multiview_fixed.py which uses:
- DownsampleEncoder (separate per view)
- MultiScaleFusion (separate per view) 
- Shared ViT encoder

Usage:
    python src/finetune_multiview.py --config configs/finetune_multiview_config.yaml
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tqdm import tqdm
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from sklearn.metrics import f1_score

# FIXED: Import from fixed model
from src.model_multiview import build_multiview_classifier, MultiViewVTEClassifier, VIEWS
from src.dataset_multiview import (
    create_multiview_dataloaders, multiview_collate_fn,
    MultiViewVTEDataset, MultiViewTemporalTransform
)
from src.utils import (
    set_seed, get_device, create_optimizer, create_scheduler,
    save_checkpoint, load_checkpoint, Logger, count_parameters, 
    compute_metrics, print_metrics
)


def get_model_module(model):
    """Get the underlying model (unwrap DataParallel/DDP if needed)."""
    if hasattr(model, 'module'):
        return model.module
    return model


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, method: str = 'f1') -> float:
    """
    Find optimal threshold for binary classification.
    
    Args:
        y_true: Ground truth labels
        y_prob: Predicted probabilities
        method: 'f1' for F1-score, 'balanced' for geometric mean of sens/spec
    """
    best_thresh = 0.5
    best_score = 0.0
    
    for thresh in np.arange(0.03, 0.98, 0.01):
        preds = (y_prob >= thresh).astype(int)
        
        if method == 'f1':
            score = f1_score(y_true, preds, zero_division=0)
        elif method == 'balanced':
            tp = ((preds == 1) & (y_true == 1)).sum()
            tn = ((preds == 0) & (y_true == 0)).sum()
            fp = ((preds == 1) & (y_true == 0)).sum()
            fn = ((preds == 0) & (y_true == 1)).sum()
            sens = tp / (tp + fn + 1e-8)
            spec = tn / (tn + fp + 1e-8)
            score = np.sqrt(sens * spec)  # Geometric mean
        else:
            raise ValueError(f"Unknown method: {method}")
        
        if score > best_score:
            best_score = score
            best_thresh = thresh
    
    return best_thresh


def create_loss_fn(config, class_weights=None):
    """Create loss function."""
    loss_type = config.loss.type
    label_smoothing = config.loss.get('label_smoothing', 0.0)
    
    if loss_type == 'ce':
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    elif loss_type == 'weighted_ce':
        if class_weights is None:
            weights = config.loss.get('class_weights', [1.0, 1.0])
            class_weights = torch.tensor(weights, dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    
    elif loss_type == 'focal':
        gamma = config.loss.get('focal_gamma', 2.0)
        
        class FocalLoss(nn.Module):
            def __init__(self, gamma, weight=None):
                super().__init__()
                self.gamma = gamma
                self.weight = weight
            
            def forward(self, inputs, targets):
                ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
                pt = torch.exp(-ce_loss)
                focal_loss = ((1 - pt) ** self.gamma) * ce_loss
                return focal_loss.mean()
        
        return FocalLoss(gamma, class_weights)
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def load_pretrained_weights(model: nn.Module, ckpt_path: str, logger: Logger) -> None:
    """
    Load pretrained weights from MAE checkpoint into classifier.
    
    MAE model structure (model_multiview_fixed.py):
        encoder_down.{view}.*     - CNN encoders (DownsampleEncoder)
        encoder_fusion.{view}.*   - MultiScaleFusion
        encoder.*                 - Shared ViT encoder
        dec_linear.*              - Decoder projection (not needed)
        decoder.*                 - Decoder (not needed)
        pred_head.*               - Prediction head (not needed)
    
    Classifier model structure:
        encoder_down.{view}.*     - CNN encoders (same)
        encoder_fusion.{view}.*   - MultiScaleFusion (same)
        encoder.*                 - Shared ViT encoder (same)
        view_fusion.*             - View fusion (new, randomly initialized) [early fusion only]
        head.*                    - Classification head (new, randomly initialized) [early fusion only]
        view_heads.*              - Per-view classification heads (new, randomly initialized) [late fusion only]
    """
    logger.log(f"Loading pretrained weights from {ckpt_path}")
    
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if 'model' in ckpt:
        ckpt = ckpt['model']
    
    # Get model module (unwrap DataParallel if needed)
    model_module = get_model_module(model)
    
    # Categorize checkpoint keys
    encoder_down_keys = {}
    encoder_fusion_keys = {}
    encoder_keys = {}
    skipped_keys = []
    
    for k, v in ckpt.items():
        if k.startswith('encoder_down.'):
            encoder_down_keys[k] = v
        elif k.startswith('encoder_fusion.'):
            encoder_fusion_keys[k] = v
        elif k.startswith('encoder.'):
            encoder_keys[k] = v
        else:
            # Decoder components - skip
            skipped_keys.append(k)
    
    logger.log(f"  Checkpoint contains:")
    logger.log(f"    - encoder_down: {len(encoder_down_keys)} keys")
    logger.log(f"    - encoder_fusion: {len(encoder_fusion_keys)} keys")
    logger.log(f"    - encoder (ViT): {len(encoder_keys)} keys")
    logger.log(f"    - skipped (decoder): {len(skipped_keys)} keys")
    
    # Combine all loadable weights
    loadable_weights = {}
    loadable_weights.update(encoder_down_keys)
    loadable_weights.update(encoder_fusion_keys)
    loadable_weights.update(encoder_keys)
    
    # Load all at once to get proper missing/unexpected report
    if loadable_weights:
        missing, unexpected = model_module.load_state_dict(loadable_weights, strict=False)
        
        # Filter missing to only show non-head/fusion components
        # These are new components that should be randomly initialized
        new_component_prefixes = ('head.', 'view_fusion.', 'view_heads.')
        missing_encoder = [k for k in missing if not k.startswith(new_component_prefixes)]
        
        logger.log(f"  Loading summary:")
        logger.log(f"    - Loaded: {len(loadable_weights) - len(unexpected)} keys")
        logger.log(f"    - Missing (encoder, should be 0): {len(missing_encoder)}")
        if missing_encoder:
            logger.log(f"    - Missing encoder keys: {missing_encoder[:10]}...")
            logger.log(f"    [ERROR] Architecture mismatch! Pretrained weights don't match model.")
            logger.log(f"    Check that enc_conv_chans in finetune config matches pretrain config!")
        logger.log(f"    - Unexpected: {len(unexpected)}")
        if unexpected:
            logger.log(f"    - Unexpected keys: {unexpected[:10]}...")
            logger.log(f"    [WARNING] Checkpoint has keys that don't exist in model.")
        
        # Report which new components exist
        new_components = [k for k in missing if k.startswith(new_component_prefixes)]
        if new_components:
            logger.log(f"    - New (randomly init): {len(new_components)} keys")
            # Show unique prefixes
            prefixes = set(k.split('.')[0] + '.' + k.split('.')[1] if '.' in k else k for k in new_components[:10])
            logger.log(f"      Components: {list(prefixes)[:5]}")
    else:
        logger.log(f"  WARNING: No loadable weights found in checkpoint!")
    
    # Verify weights were actually loaded by checking if they differ from init
    sample_key = list(encoder_keys.keys())[0] if encoder_keys else None
    if sample_key:
        ckpt_val = encoder_keys[sample_key].abs().mean().item()
        model_val = dict(model_module.named_parameters())[sample_key].data.abs().mean().item()
        logger.log(f"  Verification: {sample_key}")
        logger.log(f"    - Checkpoint mean abs: {ckpt_val:.6f}")
        logger.log(f"    - Model mean abs: {model_val:.6f}")
        if abs(ckpt_val - model_val) < 1e-5:
            logger.log(f"    - ✓ Weights loaded successfully")
        else:
            logger.log(f"    - ✗ WARNING: Weight mismatch!")


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    loss_fn,
    device: torch.device,
    epoch: int,
    config,
) -> dict:
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    n_batches = 0
    
    accumulate_grad = config.train.get('accumulate_grad', 1)
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc=f'Train Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        # Move data to device
        views_data = {v: batch['views'][v].to(device) for v in batch['views']}
        view_mask = batch['view_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Debug: log view availability (first batch only)
        if batch_idx == 0 and epoch == 0:
            print(f"\n[DEBUG] Batch 0 view availability:")
            for i, view in enumerate(['2ch', '3ch', '4ch']):
                n_avail = view_mask[:, i].sum().item()
                print(f"  {view}: {n_avail}/{len(view_mask)} samples have this view")
        
        # Forward
        logits = model(views_data, view_mask)
        loss = loss_fn(logits, labels)
        loss = loss / accumulate_grad
        
        # Backward
        loss.backward()
        
        # Optimizer step
        if (batch_idx + 1) % accumulate_grad == 0:
            if config.train.clip_grad > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.train.clip_grad)
            optimizer.step()
            optimizer.zero_grad()
        
        # Collect predictions (detach for memory efficiency)
        with torch.no_grad():
            probs = F.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().detach().numpy())
        
        total_loss += loss.item() * accumulate_grad
        n_batches += 1
        
        pbar.set_postfix({
            'loss': f'{loss.item() * accumulate_grad:.4f}',
            'lr': f'{optimizer.param_groups[0]["lr"]:.2e}',
        })
    
    # Handle remaining gradients (if batch count not divisible by accumulate_grad)
    if (batch_idx + 1) % accumulate_grad != 0:
        if config.train.clip_grad > 0:
            nn.utils.clip_grad_norm_(model.parameters(), config.train.clip_grad)
        optimizer.step()
        optimizer.zero_grad()
    
    # Convert to numpy
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Find optimal threshold (same as validation for consistency)
    opt_thresh = find_optimal_threshold(all_labels, all_probs)
    
    # Recompute predictions using optimal threshold
    all_preds_opt = (all_probs >= opt_thresh).astype(int)
    
    # Log probability distribution for debugging
    vte_neg_probs = all_probs[all_labels == 0]
    vte_pos_probs = all_probs[all_labels == 1]
    print(f"  Train probs: VTE- mean={vte_neg_probs.mean():.3f} (n={len(vte_neg_probs)}), "
          f"VTE+ mean={vte_pos_probs.mean():.3f} (n={len(vte_pos_probs)}), "
          f"optimal_thresh={opt_thresh:.2f}")
    
    # Compute metrics with optimal threshold predictions
    metrics = compute_metrics(all_labels, all_preds_opt, all_probs)
    metrics['loss'] = total_loss / n_batches
    metrics['lr'] = optimizer.param_groups[0]['lr']
    metrics['threshold'] = opt_thresh
    
    return metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    loss_fn,
    device: torch.device,
    find_best_threshold: bool = True,
    prefix: str = "val",
) -> tuple:
    """Validate the model."""
    model.eval()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    all_patient_ids = []
    n_batches = 0
    
    for batch in tqdm(dataloader, desc=f'{prefix.capitalize()}'):
        views_data = {v: batch['views'][v].to(device) for v in batch['views']}
        view_mask = batch['view_mask'].to(device)
        labels = batch['label'].to(device)
        
        logits = model(views_data, view_mask)
        
        # Debug: check if logits are identical (first few batches)
        if n_batches < 3:
            logit_std = logits.std().item()
            logit_unique = len(torch.unique(logits[:, 1]).cpu())
            if logit_std < 0.01 or logit_unique < len(logits) // 2:
                print(f"  [WARNING] Batch {n_batches}: logits std={logit_std:.6f}, unique probs={logit_unique}/{len(logits)}")
        
        loss = loss_fn(logits, labels)
        
        probs = F.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_patient_ids.extend(batch['patient_id'])
        
        total_loss += loss.item()
        n_batches += 1
    
    # Convert to numpy
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    # Detailed probability statistics for debugging
    print(f"  {prefix.capitalize()} prob stats: min={all_probs.min():.4f}, max={all_probs.max():.4f}, "
          f"mean={all_probs.mean():.4f}, std={all_probs.std():.4f}")
    print(f"  {prefix.capitalize()} prob distribution: <0.3: {(all_probs < 0.3).sum()}, "
          f"0.3-0.7: {((all_probs >= 0.3) & (all_probs <= 0.7)).sum()}, "
          f">0.7: {(all_probs > 0.7).sum()}")
    
    # Per-class probability means
    vte_neg_probs = all_probs[all_labels == 0]
    vte_pos_probs = all_probs[all_labels == 1]
    print(f"  {prefix.capitalize()} probs by class: VTE- mean={vte_neg_probs.mean():.3f} (n={len(vte_neg_probs)}), "
          f"VTE+ mean={vte_pos_probs.mean():.3f} (n={len(vte_pos_probs)})")
    
    # Find optimal threshold and recompute predictions
    if find_best_threshold:
        opt_thresh = find_optimal_threshold(all_labels, all_probs)
        all_preds_opt = (all_probs >= opt_thresh).astype(int)
        print(f"  {prefix.capitalize()} optimal threshold: {opt_thresh:.2f}")
    else:
        opt_thresh = 0.5
        all_preds_opt = (all_probs >= opt_thresh).astype(int)
    
    # Compute metrics with optimal threshold predictions
    metrics = compute_metrics(all_labels, all_preds_opt, all_probs)
    metrics['loss'] = total_loss / n_batches
    metrics['threshold'] = opt_thresh
    
    predictions = {
        'labels': all_labels,
        'preds': all_preds_opt,
        'probs': all_probs,
        'patient_ids': all_patient_ids,
    }
    
    return metrics, predictions


def main(args):
    # Load config
    config = OmegaConf.load(args.config)
    
    # Override
    if args.data_root:
        config.data.root_dir = args.data_root
    if args.output_dir:
        config.output.dir = args.output_dir
    
    # Setup
    set_seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")
    
    output_dir = Path(config.output.dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = output_dir / 'splits'
    splits_dir.mkdir(exist_ok=True)
    
    OmegaConf.save(config, output_dir / 'config.yaml')
    
    # Logger
    use_wandb = args.wandb and config.logging.wandb.project is not None
    logger = Logger(
        output_dir=str(output_dir),
        use_wandb=use_wandb,
        wandb_config={
            'project': config.logging.wandb.project if use_wandb else None,
            'config': OmegaConf.to_container(config),
        }
    )
    
    # Load data
    views = config.data.get('views', VIEWS)
    
    train_df = pd.read_csv(config.data.train_csv)
    val_df = pd.read_csv(config.data.val_csv)
    test_df = pd.read_csv(config.data.test_csv) if config.data.get('test_csv') else None
    
    logger.log(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df) if test_df is not None else 0}")
    
    # Log normalization settings
    if config.data.get('normalize_mode') is not None:
        logger.log(f"Normalization mode: {config.data.normalize_mode}")
    elif config.data.get('mean') is not None:
        logger.log(f"Normalization: mean={config.data.mean}, std={config.data.std}")
    else:
        logger.log(f"Normalization: default (percentile)")
    
    # Create dataloaders (passes normalization settings to dataset)
    train_loader, val_loader, test_loader = create_multiview_dataloaders(
        config, train_df, val_df, test_df,
        use_weighted_sampler=True,
    )
    
    # Model - using FIXED model
    model = build_multiview_classifier(config)
    model = model.to(device)
    
    # Log model info
    model_module = get_model_module(model)
    logger.log(f"Model: MultiViewVTEClassifier (FIXED)")
    logger.log(f"  - Views: {model_module.views}")
    logger.log(f"  - Embed dim: {model_module.embed_dim}")
    logger.log(f"  - Fusion type: {model_module.fusion_type}")
    if hasattr(model_module, 'view_heads') and model_module.view_heads is not None:
        logger.log(f"  - Using LATE FUSION (per-view classifiers)")
    else:
        logger.log(f"  - Using EARLY FUSION (single classifier)")
    
    # Wrap with DataParallel if multiple GPUs
    n_gpus = torch.cuda.device_count()
    if n_gpus > 1:
        logger.log(f"Using DataParallel with {n_gpus} GPUs")
        model = nn.DataParallel(model)

    n_params = count_parameters(model)
    logger.log(f"Model parameters: {n_params:,}")
    
    # Load pretrained weights (FIXED loading function)
    if config.train.get('pretrain_ckpt'):
        load_pretrained_weights(model, config.train.pretrain_ckpt, logger)
    else:
        logger.log("No pretrained checkpoint specified - training from scratch")
    
    # Loss function
    # Compute class weights from training data
    train_labels = train_df.groupby('patient_id')['label'].first()
    n_pos = (train_labels == 1).sum()
    n_neg = (train_labels == 0).sum()
    weight_pos = len(train_labels) / (2 * n_pos) if n_pos > 0 else 1.0
    weight_neg = len(train_labels) / (2 * n_neg) if n_neg > 0 else 1.0
    class_weights = torch.tensor([weight_neg, weight_pos], dtype=torch.float32, device=device)
    logger.log(f"Class weights: VTE- = {weight_neg:.3f}, VTE+ = {weight_pos:.3f}")
    
    loss_fn = create_loss_fn(config, class_weights)
    
    # Optimizer and scheduler
    optimizer = create_optimizer(
        model=model,
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
        betas=tuple(config.train.betas),
    )
    
    scheduler = create_scheduler(
        optimizer=optimizer,
        n_epochs=config.train.n_epochs,
        n_warmup_epochs=config.train.n_warmup_epochs,
        min_lr=config.train.min_lr,
    )
    
    # ========== COMPREHENSIVE DIAGNOSTIC ==========
    logger.log("\n" + "="*60)
    logger.log("DIAGNOSTIC: Testing model output variability at each stage")
    logger.log("="*60)
    
    model.eval()
    with torch.no_grad():
        test_batch = next(iter(train_loader))
        views_data = {v: test_batch['views'][v].to(device) for v in test_batch['views']}
        view_mask = test_batch['view_mask'].to(device)
        labels = test_batch['label']
        patient_ids = test_batch['patient_id']
        
        logger.log(f"\nBatch info: B={view_mask.shape[0]}, labels={labels.tolist()}")
        logger.log(f"Patient IDs: {patient_ids}")
        
        # Check for duplicate patients in batch
        if len(patient_ids) != len(set(patient_ids)):
            logger.log("[WARNING] Duplicate patients in batch! This may cause identical outputs.")
        
        # Check input data variability
        logger.log("\n1. INPUT DATA:")
        for v in views_data:
            data = views_data[v]
            available = view_mask[:, VIEWS.index(v)]
            n_avail = available.sum().item()
            logger.log(f"   {v}: shape={list(data.shape)}, available={n_avail}/{len(available)}")
            logger.log(f"      mean={data.mean():.4f}, std={data.std():.4f}")
            if data.shape[0] > 1:
                # Sample-to-sample variation
                sample_stds = data.std(dim=0).mean().item()
                logger.log(f"      sample_variation={sample_stds:.6f}")
                
                # Check pairwise differences for first few samples
                for i in range(min(3, data.shape[0])):
                    for j in range(i+1, min(3, data.shape[0])):
                        diff = (data[i] - data[j]).abs().mean().item()
                        logger.log(f"      Sample {i} vs {j} diff: {diff:.6f} (pids: {patient_ids[i]} vs {patient_ids[j]})")
                        if diff < 1e-6 and available[i] and available[j]:
                            logger.log(f"      [WARNING] Samples {i} and {j} are IDENTICAL!")
        
        # Run forward_with_diagnostics if available
        model_module = get_model_module(model)
        if hasattr(model_module, 'forward_with_diagnostics'):
            diag = model_module.forward_with_diagnostics(views_data, view_mask)
            
            logger.log("\n2. ENCODER STAGES:")
            for view in VIEWS:
                if f'{view}_tokens_std' in diag:
                    logger.log(f"   {view}:")
                    logger.log(f"      tokens: mean={diag[f'{view}_tokens_mean']:.4f}, std={diag[f'{view}_tokens_std']:.4f}")
                    logger.log(f"      cls:    mean={diag[f'{view}_cls_mean']:.4f}, std={diag[f'{view}_cls_std']:.4f}, sample_std={diag[f'{view}_cls_sample_std']:.6f}")
                    logger.log(f"      features: sample_std={diag[f'{view}_features_sample_std']:.6f}")
                    if f'{view}_probs_std' in diag:
                        logger.log(f"      probs: mean={diag[f'{view}_probs_mean']:.4f}, std={diag[f'{view}_probs_std']:.6f}")
        
        # Final forward pass
        logits = model(views_data, view_mask)
        probs = F.softmax(logits, dim=1)[:, 1]
        
        logger.log("\n3. FINAL OUTPUT:")
        logger.log(f"   logits: mean={logits.mean():.4f}, std={logits.std():.4f}")
        logger.log(f"   probs:  mean={probs.mean():.4f}, std={probs.std():.6f}")
        logger.log(f"   unique probs: {len(torch.unique(probs))}/{len(probs)}")
        logger.log(f"   prob range: [{probs.min():.4f}, {probs.max():.4f}]")
        
        # Diagnosis
        logger.log("\n4. DIAGNOSIS:")
        if probs.std() < 1e-4:
            logger.log("   [CRITICAL] Outputs are COLLAPSED - all samples produce same probability!")
            logger.log("   Possible causes:")
            logger.log("   - Pretrained weights not loading correctly")
            logger.log("   - Data normalization making all inputs similar")
            logger.log("   - Architecture bug causing constant output")
        elif probs.std() < 0.05:
            logger.log("   [WARNING] Low output variance - model not discriminating well")
        else:
            logger.log("   [OK] Model produces varied outputs")
    
    model.train()
    logger.log("="*60 + "\n")
    # ========== END DIAGNOSTIC ==========
    
    # Training
    best_auc = 0.0
    best_epoch = 0
    patience_counter = 0
    val_every = config.train.get('val_every', 1)
    
    for epoch in range(config.train.n_epochs):
        # Train
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            config=config,
        )
        
        scheduler.step()
        
        # Log training metrics
        logger.log(f"Epoch {epoch} Train: loss={train_metrics['loss']:.4f}, "
                  f"acc={train_metrics.get('accuracy', 0):.4f}, auc={train_metrics.get('auc_roc', 0):.4f}, "
                  f"f1={train_metrics.get('f1', 0):.4f}, thresh={train_metrics.get('threshold', 0.5):.2f}")
        logger.log_metrics(train_metrics, step=epoch, prefix='train')
        
        # Validate
        if (epoch + 1) % val_every == 0:
            val_metrics, val_predictions = validate(
                model=model,
                dataloader=val_loader,
                loss_fn=loss_fn,
                device=device,
                find_best_threshold=True,
                prefix="val",
            )
            
            logger.log(f"Epoch {epoch} Val:   loss={val_metrics['loss']:.4f}, "
                      f"acc={val_metrics.get('accuracy', 0):.4f}, auc={val_metrics.get('auc_roc', 0):.4f}, "
                      f"f1={val_metrics.get('f1', 0):.4f}, sens={val_metrics.get('sensitivity', 0):.4f}, "
                      f"spec={val_metrics.get('specificity', 0):.4f}, thresh={val_metrics.get('threshold', 0.5):.2f}")
            logger.log_metrics(val_metrics, step=epoch, prefix='val')
            
            # Save best
            val_auc = val_metrics.get('auc_roc', 0)
            if val_auc > best_auc:
                best_auc = val_auc
                best_epoch = epoch
                patience_counter = 0
                
                model_to_save = get_model_module(model)
                save_checkpoint(
                    model=model_to_save,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics=val_metrics,
                    output_dir=str(output_dir),
                    filename='best_model.pt',
                )
                logger.log(f"  *** New best model: AUC={best_auc:.4f} ***")
            else:
                patience_counter += 1
            
            # Early stopping
            if config.train.early_stopping and patience_counter >= config.train.patience:
                logger.log(f"Early stopping at epoch {epoch} (patience={config.train.patience})")
                break
        
        # Periodic checkpoint
        if (epoch + 1) % config.train.save_every == 0:
            model_to_save = get_model_module(model)
            save_checkpoint(
                model=model_to_save,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=train_metrics,
                output_dir=str(output_dir),
                filename=f'checkpoint_epoch{epoch}.pt',
            )
    
    # Final evaluation on test set
    if test_loader is not None:
        logger.log("\n" + "="*60)
        logger.log("TEST SET EVALUATION")
        logger.log("="*60)
        
        # Load best model
        model_to_load = get_model_module(model)
        load_checkpoint(str(output_dir / 'best_model.pt'), model_to_load)
        
        test_metrics, test_predictions = validate(
            model=model,
            dataloader=test_loader,
            loss_fn=loss_fn,
            device=device,
            find_best_threshold=True,
            prefix="test",
        )
        print_metrics(test_metrics)
        
        logger.log_metrics(test_metrics, step=best_epoch, prefix='test')
        
        # Save predictions
        pred_df = pd.DataFrame({
            'patient_id': test_predictions['patient_ids'],
            'label': test_predictions['labels'],
            'pred': test_predictions['preds'],
            'prob': test_predictions['probs'],
        })
        pred_df.to_csv(output_dir / 'test_predictions.csv', index=False)
        
        # Save metrics
        with open(output_dir / 'test_metrics.json', 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            json_metrics = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                          for k, v in test_metrics.items()}
            json.dump(json_metrics, f, indent=2)
    
    logger.log(f"\nTraining complete. Best model at epoch {best_epoch} with AUC={best_auc:.4f}")
    logger.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--wandb', action='store_true')
    
    args = parser.parse_args()
    main(args)