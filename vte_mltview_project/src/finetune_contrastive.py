"""
Multi-view VTE Classification Fine-tuning with Contrastive Learning.

This script implements a dual-branch contrastive learning approach:
1. Disease Branch: Supervised contrastive learning for VTE classification
2. View Branch: Unsupervised contrastive learning for view-specific features

Usage:
    python src/finetune_contrastive.py --config configs/finetune_contrastive_config.yaml
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tqdm import tqdm
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from omegaconf import OmegaConf
from sklearn.metrics import f1_score,roc_auc_score

# Import modules
from src.model_contrastive import build_contrastive_classifier, MultiViewContrastiveClassifier, ContrastiveOutput
from src.contrastive_losses import MultiViewContrastiveLoss, FocalLoss
from src.dataset_multiview import (
    create_multiview_dataloaders, multiview_collate_fn,
    MultiViewVTEDataset, MultiViewTemporalTransform, VIEWS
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
    """Find optimal threshold for binary classification."""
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
            score = np.sqrt(sens * spec)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        if score > best_score:
            best_score = score
            best_thresh = thresh
    
    return best_thresh


def create_loss_fn(config, device, views):
    """Create the contrastive loss function."""
    
    # Class weights
    class_weights = None
    if config.loss.get('class_weights'):
        class_weights = torch.tensor(config.loss.class_weights, dtype=torch.float32).to(device)
    
    # Loss configuration
    loss_fn = MultiViewContrastiveLoss(
        temperature_disease=config.loss.get('temperature_disease', 0.07),
        temperature_view=config.loss.get('temperature_view', 0.1),
        lambda_cls=config.loss.get('lambda_cls', 1.0),
        lambda_disease=config.loss.get('lambda_disease', 0.5),
        lambda_view=config.loss.get('lambda_view', 0.3),
        lambda_consistency=config.loss.get('lambda_consistency', 0.0),
        class_weights=class_weights,
        label_smoothing=config.loss.get('label_smoothing', 0.0),
        views=views,
    )
    
    return loss_fn


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    loss_fn: MultiViewContrastiveLoss,
    device: torch.device,
    epoch: int,
    config,
    scaler: GradScaler = None,
) -> dict:
    """Train for one epoch with contrastive learning."""
    
    model.train()
    
    total_loss = 0.0
    loss_components = defaultdict(float)
    all_probs = []
    all_labels = []
    
    accumulate_grad = config.train.get('accumulate_grad', 1)
    use_amp = config.train.get('use_amp', False)
    
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} Train')
    
    for batch_idx, batch in enumerate(pbar):
        # Move data to device
        views_data = {v: batch['views'][v].to(device) for v in batch['views']}
        view_mask = batch['view_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass with contrastive embeddings
        with autocast(enabled=use_amp):
            output: ContrastiveOutput = model(views_data, view_mask, return_contrastive=True)
            
            # Compute loss
            loss, loss_dict = loss_fn(
                logits=output.logits,
                labels=labels,
                disease_embeddings=output.disease_embeddings,
                view_embeddings=output.view_embeddings,
                view_mask=view_mask,
            )
            
            # Scale for gradient accumulation
            loss = loss / accumulate_grad
        
        # Backward pass
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Optimizer step
        if (batch_idx + 1) % accumulate_grad == 0 or (batch_idx + 1) == len(dataloader):
            if config.train.get('clip_grad', 0) > 0:
                if use_amp and scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.clip_grad)
            
            if use_amp and scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            
            optimizer.zero_grad()
        
        # Track metrics
        total_loss += loss.item() * accumulate_grad
        for k, v in loss_dict.items():
            loss_components[k] += v
        
        # Track predictions
        with torch.no_grad():
            probs = F.softmax(output.logits, dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item() * accumulate_grad:.4f}',
            'cls': f'{loss_dict["cls"]:.4f}',
            'disease': f'{loss_dict["disease_contrast"]:.4f}',
            'view': f'{loss_dict["view_contrast"]:.4f}',
        })
    
    # Compute epoch metrics
    n_batches = len(dataloader)
    avg_loss = total_loss / n_batches
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Find optimal threshold
    threshold = find_optimal_threshold(all_labels, all_probs)
    preds = (all_probs >= threshold).astype(int)
    
    metrics = compute_metrics(all_labels, preds, all_probs)
    metrics['loss'] = avg_loss
    metrics['threshold'] = threshold
    
    # Add loss components
    for k, v in loss_components.items():
        metrics[f'loss_{k}'] = v / n_batches
    
    return metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    loss_fn: MultiViewContrastiveLoss,
    device: torch.device,
    find_best_threshold: bool = True,
    prefix: str = "val",
) -> tuple:
    """Validate the model."""
    
    model.eval()
    
    total_loss = 0.0
    loss_components = defaultdict(float)
    all_probs = []
    all_labels = []
    all_patient_ids = []
    
    for batch in tqdm(dataloader, desc=f'{prefix.capitalize()}'):
        views_data = {v: batch['views'][v].to(device) for v in batch['views']}
        view_mask = batch['view_mask'].to(device)
        labels = batch['label'].to(device)
        patient_ids = batch['patient_id']
        
        # Forward pass
        output: ContrastiveOutput = model(views_data, view_mask, return_contrastive=True)
        
        # Compute loss
        loss, loss_dict = loss_fn(
            logits=output.logits,
            labels=labels,
            disease_embeddings=output.disease_embeddings,
            view_embeddings=output.view_embeddings,
            view_mask=view_mask,
        )
        
        total_loss += loss.item()
        for k, v in loss_dict.items():
            loss_components[k] += v
        
        # Track predictions
        probs = F.softmax(output.logits, dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_patient_ids.extend(patient_ids)
    
    # Compute metrics
    n_batches = len(dataloader)
    avg_loss = total_loss / n_batches
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Find optimal threshold
    if find_best_threshold:
        threshold = find_optimal_threshold(all_labels, all_probs)
    else:
        threshold = 0.5
    
    preds = (all_probs >= threshold).astype(int)
    
    metrics = compute_metrics(all_labels, preds, all_probs)
    metrics['loss'] = avg_loss
    metrics['threshold'] = threshold
    
    for k, v in loss_components.items():
        metrics[f'loss_{k}'] = v / n_batches
    
    predictions = {
        'patient_ids': all_patient_ids,
        'labels': all_labels.tolist(),
        'probs': all_probs.tolist(),
        'preds': preds.tolist(),
    }
    
    return metrics, predictions


def load_pretrained_weights(model: nn.Module, ckpt_path: str, logger: Logger) -> None:
    """Load pretrained weights from MAE checkpoint."""
    logger.log(f"Loading pretrained weights from {ckpt_path}")
    
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if 'model' in ckpt:
        ckpt = ckpt['model']
    
    model_module = get_model_module(model)
    
    # Categorize keys
    loadable = {}
    skipped = []
    
    for k, v in ckpt.items():
        if k.startswith('encoder_down.') or k.startswith('encoder_fusion.') or k.startswith('encoder.'):
            loadable[k] = v
        else:
            skipped.append(k)
    
    logger.log(f"  Checkpoint contains:")
    logger.log(f"    - Loadable (encoder): {len(loadable)} keys")
    logger.log(f"    - Skipped (decoder): {len(skipped)} keys")
    
    if loadable:
        missing, unexpected = model_module.load_state_dict(loadable, strict=False)
        
        # Filter expected missing
        expected_prefixes = ('projectors.', 'view_heads.', 'head.', 'view_fusion.')
        actual_missing = [k for k in missing if not any(k.startswith(p) for p in expected_prefixes)]
        
        logger.log(f"  Loading summary:")
        logger.log(f"    - Loaded: {len(loadable) - len(unexpected)} keys")
        logger.log(f"    - Missing (encoder): {len(actual_missing)}")
        
        if actual_missing:
            logger.log(f"    - Missing encoder keys: {actual_missing[:5]}...")


def run_diagnostics(model, dataloader, device, logger):
    """Run diagnostics to check model outputs."""
    model.eval()
    
    logger.log("\n" + "="*60)
    logger.log("DIAGNOSTIC CHECK")
    logger.log("="*60)
    
    batch = next(iter(dataloader))
    views_data = {v: batch['views'][v].to(device) for v in batch['views']}
    view_mask = batch['view_mask'].to(device)
    labels = batch['label']
    patient_ids = batch['patient_id']
    
    with torch.no_grad():
        output: ContrastiveOutput = model(views_data, view_mask, return_contrastive=True)
        
        probs = F.softmax(output.logits, dim=1)[:, 1]
        
        logger.log("\n1. INPUT DATA:")
        for v, data in views_data.items():
            available = view_mask[:, VIEWS.index(v) if v in VIEWS else 0]
            n_avail = available.sum().item()
            logger.log(f"   {v}: shape={list(data.shape)}, available={n_avail}/{len(available)}")
            logger.log(f"      mean={data.mean():.4f}, std={data.std():.4f}")
        
        logger.log("\n2. EMBEDDINGS:")
        for v in output.disease_embeddings:
            d_emb = output.disease_embeddings[v]
            v_emb = output.view_embeddings[v]
            logger.log(f"   {v}:")
            logger.log(f"      disease: mean={d_emb.mean():.4f}, std={d_emb.std():.4f}, norm={d_emb.norm(dim=1).mean():.4f}")
            logger.log(f"      view: mean={v_emb.mean():.4f}, std={v_emb.std():.4f}, norm={v_emb.norm(dim=1).mean():.4f}")
        
        logger.log("\n3. OUTPUT:")
        logger.log(f"   logits: mean={output.logits.mean():.4f}, std={output.logits.std():.4f}")
        logger.log(f"   probs: mean={probs.mean():.4f}, std={probs.std():.4f}")
        logger.log(f"   prob range: [{probs.min():.4f}, {probs.max():.4f}]")
        logger.log(f"   unique probs: {len(torch.unique(probs))}/{len(probs)}")
        
        if probs.std() < 1e-4:
            logger.log("\n   [CRITICAL] Output collapse detected!")
        elif probs.std() < 0.05:
            logger.log("\n   [WARNING] Low output variance")
        else:
            logger.log("\n   [OK] Model produces varied outputs")
    
    logger.log("="*60 + "\n")
    model.train()

@torch.no_grad()
def analyze_view_contributions(model, dataloader, device, logger, views=['2ch', '3ch', '4ch']):
    """Analyze per-view contribution to VTE prediction."""
    model.eval()
    
    results = {v: {'probs': [], 'labels': []} for v in views}
    results['fused'] = {'probs': [], 'labels': []}
    
    model_module = get_model_module(model)
    has_view_heads = hasattr(model_module, 'view_heads') and model_module.view_heads is not None
    
    # Add after model.eval() for one-batch debug
    batch = next(iter(dataloader))
    views_data = {v: batch['views'][v].to(device) for v in batch['views']}
    view_mask = batch['view_mask'].to(device)
    output = model(views_data, view_mask, return_contrastive=True)

    logger.log(f"[Debug] views_data keys: {list(views_data.keys())}")
    logger.log(f"[Debug] view_mask shape: {view_mask.shape}, sum per view: {view_mask.sum(dim=0).tolist()}")
    logger.log(f"[Debug] view_features keys: {list(output.view_features.keys()) if output.view_features else 'None'}")
    logger.log(f"[Debug] view_heads keys: {list(model_module.view_heads.keys()) if has_view_heads else 'None'}")

    for batch in dataloader:
        views_data = {v: batch['views'][v].to(device) for v in batch['views']}
        view_mask = batch['view_mask'].to(device)
        labels = batch['label'].numpy()
        
        output = model(views_data, view_mask, return_contrastive=True)
        
        # Fused predictions
        fused_probs = F.softmax(output.logits, dim=1)[:, 1].cpu().numpy()
        results['fused']['probs'].extend(fused_probs)
        results['fused']['labels'].extend(labels)
        
        # Per-view predictions
        for v_idx, v in enumerate(views):
            mask = view_mask[:, v_idx].cpu().numpy().astype(bool)
            if mask.sum() == 0:
                continue
            
            # Check if view features exist
            if output.view_features is None or v not in output.view_features:
                continue
            
            view_feat = output.view_features[v]
            
            # Get logits from view head or main head
            if has_view_heads and v in model_module.view_heads:
                v_logits = model_module.view_heads[v](view_feat)
            elif hasattr(model_module, 'head') and model_module.head is not None:
                v_logits = model_module.head(view_feat)
            else:
                continue
            
            v_probs = F.softmax(v_logits, dim=1)[:, 1].cpu().numpy()
            results[v]['probs'].extend(v_probs[mask])
            results[v]['labels'].extend(labels[mask])
    
    # Report
    logger.log("\n" + "="*60)
    logger.log("VIEW CONTRIBUTION ANALYSIS")
    logger.log("="*60)
    
    # Debug info
    logger.log(f"[Debug] has_view_heads={has_view_heads}, "
               f"fusion_type={getattr(model_module, 'fusion_type', 'unknown')}")
    
    for key in ['fused'] + views:
        probs = np.array(results[key]['probs']) if results[key]['probs'] else np.array([])
        labels = np.array(results[key]['labels']) if results[key]['labels'] else np.array([])
        
        if len(probs) < 2 or len(np.unique(labels)) < 2:
            logger.log(f"{key:6s}: n={len(probs)}, insufficient data")
            continue
        
        auc = roc_auc_score(labels, probs)
        pos_prob = probs[labels == 1].mean() if (labels == 1).sum() > 0 else 0
        neg_prob = probs[labels == 0].mean() if (labels == 0).sum() > 0 else 0
        direction = "NORMAL" if pos_prob > neg_prob else "INVERTED ⚠️"
        auc_corr = max(auc, 1 - auc)
        
        n_pos = (labels == 1).sum()
        n_neg = (labels == 0).sum()
        logger.log(f"{key:6s}: n={len(probs):3d} (pos={n_pos}, neg={n_neg}), "
                   f"AUC={auc:.3f} (corr={auc_corr:.3f}), "
                   f"P(VTE+)={pos_prob:.3f}, P(VTE-)={neg_prob:.3f} [{direction}]")
    
    logger.log("="*60 + "\n")
    model.train()
    return results

def main(args):
    # Load config
    config = OmegaConf.load(args.config)
    
    # Override with command line args
    if args.data_root:
        config.data.root_dir = args.data_root
    if args.output_dir:
        config.output.dir = args.output_dir
    
    # Setup
    set_seed(config.seed)
    device = get_device()
    output_dir = Path(config.output.dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    OmegaConf.save(config, output_dir / 'config.yaml')
    
    # Logger
    wandb_config = {
        'project': config.logging.wandb.get('project', 'vte_contrastive'),
        'entity': config.logging.wandb.get('entity'),
        'config': OmegaConf.to_container(config),
    }
    logger = Logger(
        output_dir=str(output_dir),
        use_wandb=args.wandb,
        wandb_config=wandb_config,
    )
    
    logger.log(f"Output directory: {output_dir}")
    logger.log(f"Device: {device}")
    logger.log(f"Config:\n{OmegaConf.to_yaml(config)}")
    
    # Load data
    data_root = Path(config.data.root_dir)
    train_df = pd.read_csv(config.data.train_csv)
    val_df = pd.read_csv(config.data.val_csv)
    test_df = pd.read_csv(config.data.test_csv) if config.data.get('test_csv') else None
    
    logger.log(f"\nData loaded:")
    logger.log(f"  Train: {len(train_df)} samples")
    logger.log(f"  Val: {len(val_df)} samples")
    logger.log(f"  Test: {len(test_df) if test_df is not None else 'N/A'} samples")
    
    # Create dataloaders
    views = config.data.get('views', VIEWS)
    train_loader, val_loader, test_loader = create_multiview_dataloaders(
        config=config,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        use_weighted_sampler=True,
    )
    
    # Build model
    logger.log("\nBuilding contrastive classifier...")
    model = build_contrastive_classifier(config)
    model = model.to(device)
    
    n_params = count_parameters(model)
    logger.log(f"Model parameters: {n_params:,}")
    
    # Load pretrained weights
    if config.train.get('pretrain_ckpt'):
        ckpt_path = config.train.pretrain_ckpt
        if not os.path.isabs(ckpt_path):
            ckpt_path = data_root / ckpt_path
        if os.path.exists(ckpt_path):
            load_pretrained_weights(model, str(ckpt_path), logger)
        else:
            logger.log(f"Warning: Pretrained checkpoint not found: {ckpt_path}")
    
    # Multi-GPU
    if torch.cuda.device_count() > 1:
        logger.log(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    
    # Create loss function
    loss_fn = create_loss_fn(config, device, views)
    logger.log(f"\nLoss function:")
    logger.log(f"  lambda_cls: {config.loss.get('lambda_cls', 1.0)}")
    logger.log(f"  lambda_disease: {config.loss.get('lambda_disease', 0.5)}")
    logger.log(f"  lambda_view: {config.loss.get('lambda_view', 0.3)}")
    
    # Optimizer with separate LR for encoder vs heads
    model_module = get_model_module(model)
    encoder_params = list(model_module.get_encoder_params())
    head_params = list(model_module.get_head_params())
    
    encoder_lr = config.train.lr * config.train.get('encoder_lr_scale', 0.1)
    head_lr = config.train.lr
    
    param_groups = [
        {'params': encoder_params, 'lr': encoder_lr, 'name': 'encoder'},
        {'params': head_params, 'lr': head_lr, 'name': 'heads'},
    ]
    
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
        betas=tuple(config.train.betas),
    )
    
    logger.log(f"\nOptimizer:")
    logger.log(f"  Encoder LR: {encoder_lr}")
    logger.log(f"  Head LR: {head_lr}")
    
    # Scheduler
    scheduler = create_scheduler(
        optimizer=optimizer,
        n_epochs=config.train.n_epochs,
        n_warmup_epochs=config.train.get('n_warmup_epochs', 10),
        min_lr=config.train.get('min_lr', 1e-6),
    )
    
    # AMP scaler
    scaler = GradScaler() if config.train.get('use_amp', False) else None
    
    # Run diagnostics
    run_diagnostics(model, train_loader, device, logger)
    
    # Initial view analysis (before training)
    logger.log("Pre-training view analysis (random weights):")
    analyze_view_contributions(model, test_loader, device, logger, views)

    # Training loop
    best_auc = 0.0
    best_epoch = 0
    patience_counter = 0
    val_every = config.train.get('val_every', 1)
    
    for epoch in range(config.train.n_epochs):
        # Train
        loss_fn.set_epoch(epoch)
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            config=config,
            scaler=scaler,
        )
        
        scheduler.step()
        
        # Log training
        logger.log(
            f"Epoch {epoch} Train: loss={train_metrics['loss']:.4f}, "
            f"cls={train_metrics.get('loss_cls', 0):.4f}, "
            f"disease={train_metrics.get('loss_disease_contrast', 0):.4f}, "
            f"view={train_metrics.get('loss_view_contrast', 0):.4f}, "
            f"auc={train_metrics.get('auc_roc', 0):.4f}, "
            f"f1={train_metrics.get('f1', 0):.4f}"
        )
        logger.log_metrics(train_metrics, step=epoch, prefix='train')
        
        # Validate
        if (epoch + 1) % val_every == 0:
            val_metrics, val_predictions = validate(
                model=model,
                dataloader=val_loader,
                loss_fn=loss_fn,
                device=device,
                find_best_threshold=True,
            )
            
            logger.log(
                f"Epoch {epoch} Val:   loss={val_metrics['loss']:.4f}, "
                f"auc={val_metrics.get('auc_roc', 0):.4f}, "
                f"f1={val_metrics.get('f1', 0):.4f}, "
                f"sens={val_metrics.get('sensitivity', 0):.4f}, "
                f"spec={val_metrics.get('specificity', 0):.4f}, "
                f"thresh={val_metrics.get('threshold', 0.5):.2f}"
            )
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
                logger.log(f"Early stopping at epoch {epoch}")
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
    
    # Final test evaluation
    if test_loader is not None:
        logger.log("\n" + "="*60)
        logger.log("TEST SET EVALUATION")
        logger.log("="*60)
        
        # Load best model
        model_to_load = get_model_module(model)
        load_checkpoint(str(output_dir / 'best_model.pt'), model_to_load)
        
        # View contribution analysis on test set
        analyze_view_contributions(model, test_loader, device, logger, views)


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
            json_metrics = {
                k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                for k, v in test_metrics.items()
            }
            json.dump(json_metrics, f, indent=2)
    
    logger.log(f"\nTraining complete. Best model at epoch {best_epoch} with AUC={best_auc:.4f}")
    logger.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default="configs/finetune_contras_config.yaml", type=str)
    parser.add_argument('--data_root', default="data", type=str)
    parser.add_argument('--output_dir', type=str)
    parser.add_argument('--wandb', action='store_true')
    
    args = parser.parse_args()
    main(args)