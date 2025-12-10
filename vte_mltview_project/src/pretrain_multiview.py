"""Multi-view MAE Pretraining script with DataParallel support.

Updated for model_multiview_fixed.py which uses:
- DownsampleEncoder (matching single-view)
- MultiScaleFusion (skip connections)
- Cross-attention decoder (returns MASKED patches only)

Usage:
    # Single GPU
    python src/pretrain_multiview.py --config configs/pretrain_multiview_config.yaml
    
    # Multi-GPU with DataParallel (auto-detects available GPUs)
    python src/pretrain_multiview.py --config configs/pretrain_multiview_config.yaml
    
    # Specific GPUs
    CUDA_VISIBLE_DEVICES=0,1,2,3 python src/pretrain_multiview.py --config configs/pretrain_multiview_config.yaml
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
import matplotlib.pyplot as plt

# Updated import: use fixed model
from src.model_multiview import build_multiview_mae, MultiViewMAE, VIEWS
from src.dataset_multiview import SingleViewVTEDataset, MultiViewTemporalTransform
from src.utils import (
    set_seed, get_device, create_optimizer, create_scheduler,
    save_checkpoint, load_checkpoint, Logger, count_parameters, get_grad_norm
)


def get_model_module(model):
    """Get the underlying model (unwrap DataParallel/DDP if needed)."""
    if hasattr(model, 'module'):
        return model.module
    return model


@torch.no_grad()
def visualize_reconstruction(
    model: nn.Module,
    images: torch.Tensor,
    view: str,
    mask_ratio: float,
    output_dir: Path,
    epoch: int,
    n_samples: int = 4,
    n_frames: int = 5,
    logger: Logger = None,
):
    """
    Visualize MAE reconstruction results.
    
    Updated for fixed model where decoder returns ONLY masked patch predictions.
    
    Shows 5 columns per frame:
    1. Original - ground truth image
    2. Masked - visible patches shown, masked patches in gray
    3. Pred (masked only) - model's prediction for MASKED patches only
    4. Pred (all) - NOT AVAILABLE with cross-attention decoder, shows gray
    5. Reconstructed - visible patches (original) + masked patches (predicted)
    """
    model_module = get_model_module(model)
    model_module.eval()
    
    # Limit samples
    n_samples = min(n_samples, images.shape[0])
    images = images[:n_samples]
    
    B, C, H, W, T = images.shape
    device = images.device
    
    # Get reconstruction
    loss, pred, mask, metrics = model_module.forward_single_view(images, view, mask_ratio)
    
    # pred shape depends on decoder type:
    # - Cross-attention (fixed model): (B, n_masked, patch_dim)
    # - Self-attention (old model): (B, N, patch_dim)
    
    # Get effective patch size and grid size
    # Fixed model uses dec_patch_size instead of effective_patch_size
    eff_patch = model_module.dec_patch_size  # e.g., (16, 16, 4)
    ph, pw, pt = eff_patch
    gh, gw, gt = H // ph, W // pw, T // pt  # grid size
    N = gh * gw * gt
    patch_dim = C * ph * pw * pt
    
    n_masked = mask.sum(dim=1)[0].item()  # Number of masked patches
    n_keep = N - n_masked
    
    # Debug: print shapes
    print(f"[Visualization Debug] pred shape: {pred.shape}")
    print(f"[Visualization Debug] Expected: (B={B}, n_masked={n_masked}, patch_dim={patch_dim})")
    print(f"[Visualization Debug] mask shape: {mask.shape}, mask sum: {mask.sum(dim=1).float().mean():.1f}")
    print(f"[Visualization Debug] grid: {gh}x{gw}x{gt}, patch: {ph}x{pw}x{pt}, N={N}")
    
    # Patchify original image for comparison
    # (B, C, H, W, T) -> (B, N, patch_dim)
    orig_patches = images.reshape(B, C, gh, ph, gw, pw, gt, pt)
    orig_patches = orig_patches.permute(0, 2, 4, 6, 1, 3, 5, 7)  # (B, gh, gw, gt, C, ph, pw, pt)
    orig_patches = orig_patches.reshape(B, N, patch_dim)
    
    # Function to convert patches back to image
    def patches_to_image(patches):
        # patches: (B, N, patch_dim) -> (B, C, H, W, T)
        p = patches.reshape(B, gh, gw, gt, C, ph, pw, pt)
        p = p.permute(0, 4, 1, 5, 2, 6, 3, 7)  # (B, C, gh, ph, gw, pw, gt, pt)
        return p.reshape(B, C, gh * ph, gw * pw, gt * pt)
    
    # 1. Original image (already have it)
    orig_img = images
    
    # 2. Masked image: visible patches shown, masked patches gray
    masked_patches = orig_patches.clone()
    mask_expanded = mask.unsqueeze(-1).expand(-1, -1, patch_dim)  # (B, N, patch_dim)
    masked_patches[mask_expanded] = 0.5  # Gray for masked regions
    masked_img = patches_to_image(masked_patches)
    
    # 3 & 4. Handle predictions based on shape
    # For cross-attention decoder: pred is (B, n_masked, patch_dim)
    # Need to place predictions into correct positions
    
    pred_all_available = True
    if pred.shape[1] != N:
        # Cross-attention decoder: pred only contains masked patches
        # Create full prediction tensor by placing masked predictions
        pred_full = torch.full_like(orig_patches, 0.5)  # Gray for visible (no prediction)
        
        # Place predictions into masked positions for each sample
        for b in range(B):
            masked_idx = mask[b].nonzero(as_tuple=True)[0]  # Indices where mask is True
            pred_full[b, masked_idx] = pred[b]
        
        # For "pred masked only" visualization
        pred_masked_only = torch.full_like(orig_patches, 0.5)
        for b in range(B):
            masked_idx = mask[b].nonzero(as_tuple=True)[0]
            pred_masked_only[b, masked_idx] = pred[b]
        
        # "Pred all" is not available - show as gray with note
        pred_all = torch.full_like(orig_patches, 0.5)
        pred_all_available = False
        
    else:
        # Self-attention decoder: pred contains all patches (fallback case)
        pred_full = pred
        pred_masked_only = torch.full_like(orig_patches, 0.5)
        pred_masked_only[mask_expanded] = pred[mask_expanded]
        pred_all = pred
        pred_all_available = True
    
    pred_masked_img = patches_to_image(pred_masked_only)
    pred_all_img = patches_to_image(pred_all)
    
    # 5. Reconstruction: visible (original) + masked (predicted)
    recon_patches = orig_patches.clone()
    for b in range(B):
        masked_idx = mask[b].nonzero(as_tuple=True)[0]
        if pred.shape[1] != N:
            recon_patches[b, masked_idx] = pred[b]
        else:
            recon_patches[b, masked_idx] = pred[b, masked_idx]
    recon_img = patches_to_image(recon_patches)
    
    # Compute per-patch MSE for debugging (only for masked patches)
    if pred.shape[1] != N:
        # Compare predictions against masked original patches
        masked_mse_list = []
        for b in range(B):
            masked_idx = mask[b].nonzero(as_tuple=True)[0]
            orig_masked = orig_patches[b, masked_idx]
            mse = ((pred[b] - orig_masked) ** 2).mean()
            masked_mse_list.append(mse)
        masked_mse = torch.stack(masked_mse_list).mean()
    else:
        patch_mse = ((pred - orig_patches) ** 2).mean(dim=-1)
        masked_mse = (patch_mse * mask.float()).sum() / mask.float().sum()
    
    print(f"[Visualization Debug] Masked patches MSE: {masked_mse:.4f}")
    
    # Check value ranges
    print(f"[Visualization Debug] Original range: [{orig_patches.min():.3f}, {orig_patches.max():.3f}]")
    print(f"[Visualization Debug] Prediction range: [{pred.min():.3f}, {pred.max():.3f}]")
    
    # Convert to numpy for plotting
    orig_np = orig_img.cpu().numpy()
    masked_np = masked_img.cpu().numpy()
    pred_masked_np = pred_masked_img.cpu().numpy()
    pred_all_np = pred_all_img.cpu().numpy()
    recon_np = recon_img.cpu().numpy()
    
    # Normalize for visualization (handle cases where predictions are out of [0,1])
    def normalize_for_vis(arr):
        arr = np.clip(arr, 0, 1)
        return arr
    
    orig_np = normalize_for_vis(orig_np)
    masked_np = normalize_for_vis(masked_np)
    pred_masked_np = normalize_for_vis(pred_masked_np)
    pred_all_np = normalize_for_vis(pred_all_np)
    recon_np = normalize_for_vis(recon_np)
    
    # Select frames to display (evenly spaced)
    frame_indices = np.linspace(0, T - 1, n_frames, dtype=int)
    
    # Create figure: 5 columns per frame
    n_cols = n_frames * 5
    fig, axes = plt.subplots(n_samples, n_cols, figsize=(n_cols * 1.8, n_samples * 2))
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_samples):
        for j, frame_idx in enumerate(frame_indices):
            col_base = j * 5
            
            # Original
            ax = axes[i, col_base]
            ax.imshow(orig_np[i, 0, :, :, frame_idx], cmap='gray', vmin=0, vmax=1)
            if i == 0:
                ax.set_title(f'Original\nFrame {frame_idx}', fontsize=7)
            ax.axis('off')
            
            # Masked (visible shown, masked gray)
            ax = axes[i, col_base + 1]
            ax.imshow(masked_np[i, 0, :, :, frame_idx], cmap='gray', vmin=0, vmax=1)
            if i == 0:
                ax.set_title(f'Masked\n({mask_ratio*100:.0f}% gray)', fontsize=7)
            ax.axis('off')
            
            # Prediction for masked patches only
            ax = axes[i, col_base + 2]
            ax.imshow(pred_masked_np[i, 0, :, :, frame_idx], cmap='gray', vmin=0, vmax=1)
            if i == 0:
                ax.set_title('Pred\n(masked only)', fontsize=7)
            ax.axis('off')
            
            # Full prediction (N/A for cross-attention)
            ax = axes[i, col_base + 3]
            ax.imshow(pred_all_np[i, 0, :, :, frame_idx], cmap='gray', vmin=0, vmax=1)
            if i == 0:
                title = 'Pred (all)' if pred_all_available else 'Pred (all)\nN/A'
                ax.set_title(title, fontsize=7)
            ax.axis('off')
            
            # Reconstruction
            ax = axes[i, col_base + 4]
            ax.imshow(recon_np[i, 0, :, :, frame_idx], cmap='gray', vmin=0, vmax=1)
            if i == 0:
                ax.set_title('Recon\n(vis+pred)', fontsize=7)
            ax.axis('off')
    
    plt.suptitle(f'Epoch {epoch} | View: {view} | Loss: {loss.item():.4f} | Masked MSE: {masked_mse:.4f}', fontsize=10)
    plt.tight_layout()
    
    # Save figure
    vis_dir = output_dir / 'visualizations'
    vis_dir.mkdir(exist_ok=True)
    save_path = vis_dir / f'epoch_{epoch:03d}_view_{view}_loss_{loss.item():.4f}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved reconstruction visualization to {save_path}")
    
    # Log to wandb if available
    if logger is not None and logger.use_wandb:
        try:
            import wandb
            wandb.log({f'reconstruction/{view}': wandb.Image(str(save_path))}, step=epoch)
        except:
            pass
    
    model_module.train()
    return save_path


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    config,
    logger: Logger,
) -> dict:
    """Train for one epoch, processing all views."""
    model.train()
    
    # Get underlying model for attribute access
    model_module = get_model_module(model)
    
    total_loss = 0.0
    view_losses = {v: 0.0 for v in VIEWS}
    view_counts = {v: 0 for v in VIEWS}
    n_batches = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        views = batch['view']  # List of view names
        
        # Group by view
        view_indices = {}
        for i, v in enumerate(views):
            if v not in view_indices:
                view_indices[v] = []
            view_indices[v].append(i)
        
        # Process each view
        batch_loss = 0.0
        for view, indices in view_indices.items():
            # Use model_module to check views attribute
            if view not in model_module.views:
                continue
            
            view_images = images[indices]
            
            # Forward pass through model
            # model.forward() calls forward_single_view internally
            loss, pred, mask, metrics = model(
                view_images, view, config.model.mask_ratio
            )
            if loss.dim() > 0:
                loss = loss.mean()
            batch_loss += loss
            view_losses[view] += loss.item() * len(indices)
            view_counts[view] += len(indices)
        
        # Backward
        optimizer.zero_grad()
        batch_loss.backward()
        
        # Gradient clipping
        if config.train.clip_grad > 0:
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), config.train.clip_grad)
        else:
            grad_norm = get_grad_norm(model)
        
        optimizer.step()
        
        total_loss += batch_loss.item()
        n_batches += 1
        
        pbar.set_postfix({
            'loss': f'{batch_loss.item():.4f}',
            'grad': f'{grad_norm:.4f}',
        })
    
    # Compute average losses
    avg_loss = total_loss / n_batches
    avg_view_losses = {
        v: view_losses[v] / max(view_counts[v], 1) 
        for v in VIEWS
    }
    
    return {
        'loss': avg_loss,
        'lr': optimizer.param_groups[0]['lr'],
        **{f'loss_{v}': avg_view_losses[v] for v in VIEWS},
    }


def main(args):
    # Load config
    config = OmegaConf.load(args.config)
    
    # Override
    if args.data_root:
        config.data.root_dir = args.data_root
    if args.labels_csv:
        config.data.labels_csv = args.labels_csv
    if args.output_dir:
        config.output.dir = args.output_dir
    
    # Setup
    set_seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")
    
    # Check for multiple GPUs
    n_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {n_gpus}")
    
    output_dir = Path(config.output.dir)
    output_dir.mkdir(parents=True, exist_ok=True)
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
    labels_df = pd.read_csv(config.data.labels_csv)
    views = config.data.get('views', VIEWS)
    labels_df = labels_df[labels_df['view'].isin(views)]
    logger.log(f"Loaded {len(labels_df)} samples for views {views}")
    
    # Transform
    transform = MultiViewTemporalTransform(
        random_horizontal_flip=config.transform.get('random_horizontal_flip', 0.5),
        random_rotation=config.transform.get('random_rotation', 15),
        random_scale=tuple(config.transform.get('random_scale', [0.9, 1.1])),
        random_translate=tuple(config.transform.get('random_translate', [0.1, 0.1])),
        random_gamma=tuple(config.transform.get('random_gamma', [0.8, 1.2])),
        random_brightness=config.transform.get('random_brightness', 0.2),
        random_contrast=config.transform.get('random_contrast', 0.2),
    )
    
    # Dataset - use normalize_mode from config
    normalize_mode = config.data.get('normalize_mode', 'percentile')
    dataset = SingleViewVTEDataset(
        data_root=config.data.root_dir,
        labels_df=labels_df,
        n_frames=config.data.n_frames,
        image_size=tuple(config.data.image_size),
        transform=transform,
        views=views,
        include_uncertain=True,
        normalize_mode=normalize_mode,
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.n_workers,
        pin_memory=config.train.pin_memory,
        drop_last=True,
    )
    
    logger.log(f"Created dataloader with {len(dataloader)} batches")
    logger.log(f"Normalize mode: {normalize_mode}")
    
    # Model - using fixed multi-view model
    model = build_multiview_mae(config)
    model = model.to(device)
    
    # Log model info
    logger.log(f"Model: MultiViewMAE (FIXED)")
    logger.log(f"  - Grid size: {model.grid_size}")
    logger.log(f"  - N patches: {model.n_patches}")
    logger.log(f"  - Dec patch size: {model.dec_patch_size}")
    logger.log(f"  - Views: {model.views}")
    logger.log(f"  - Cross-attention decoder: {model.cross_attn}")
    
    # Wrap with DataParallel if multiple GPUs
    if n_gpus > 1:
        logger.log(f"Using DataParallel with {n_gpus} GPUs")
        model = nn.DataParallel(model)
    
    n_params = count_parameters(model)
    logger.log(f"Model parameters: {n_params:,}")
    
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
    
    # Resume
    start_epoch = 0
    if config.train.ckpt_path:
        model_to_load = get_model_module(model)
        ckpt = load_checkpoint(config.train.ckpt_path, model_to_load, optimizer, scheduler)
        start_epoch = ckpt['epoch'] + 1
        logger.log(f"Resumed from epoch {start_epoch}")
    
    # Training
    best_loss = float('inf')
    
    # Create a small batch for visualization (no augmentation)
    vis_dataset = SingleViewVTEDataset(
        data_root=config.data.root_dir,
        labels_df=labels_df,
        n_frames=config.data.n_frames,
        image_size=tuple(config.data.image_size),
        transform=None,  # No augmentation for visualization
        views=views,
        include_uncertain=True,
        normalize_mode=normalize_mode,
    )
    vis_loader = DataLoader(vis_dataset, batch_size=8, shuffle=True)
    vis_batch = next(iter(vis_loader))
    
    # Visualization frequency (every N epochs)
    vis_every = config.train.get('vis_every', 10)
    
    for epoch in range(start_epoch, config.train.n_epochs):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            config=config,
            logger=logger,
        )
        
        scheduler.step()
        
        logger.log(f"Epoch {epoch}: loss={train_metrics['loss']:.4f}")
        logger.log_metrics(train_metrics, step=epoch, prefix='train')
        
        # Visualize reconstruction
        if epoch % vis_every == 0 or epoch == start_epoch:
            vis_images = vis_batch['image'].to(device)
            vis_views = vis_batch['view']
            
            # Group by view and visualize each
            view_indices = {}
            for i, v in enumerate(vis_views):
                if v not in view_indices:
                    view_indices[v] = []
                view_indices[v].append(i)
            
            for view, indices in view_indices.items():
                if len(indices) >= 2:  # Need at least 2 samples
                    view_images = vis_images[indices[:4]]  # Max 4 samples
                    visualize_reconstruction(
                        model=model,
                        images=view_images,
                        view=view,
                        mask_ratio=config.model.mask_ratio,
                        output_dir=output_dir,
                        epoch=epoch,
                        n_samples=min(4, len(indices)),
                        n_frames=5,
                        logger=logger,
                    )
        
        # Get model for saving (unwrap DataParallel)
        model_to_save = get_model_module(model)
        
        # Save checkpoint
        if (epoch + 1) % config.train.save_every == 0:
            save_checkpoint(
                model=model_to_save,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=train_metrics,
                output_dir=str(output_dir),
                filename=f'checkpoint_epoch{epoch}.pt',
            )
        
        # Save best
        if train_metrics['loss'] < best_loss:
            best_loss = train_metrics['loss']
            save_checkpoint(
                model=model_to_save,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=train_metrics,
                output_dir=str(output_dir),
                filename='best_model.pt',
            )
            logger.log(f"New best model: loss={best_loss:.4f}")
    
    # Final save
    model_to_save = get_model_module(model)
    save_checkpoint(
        model=model_to_save,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=config.train.n_epochs - 1,
        metrics=train_metrics,
        output_dir=str(output_dir),
        filename='final_model.pt',
    )
    
    logger.log("Pretraining complete!")
    logger.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--labels_csv', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--wandb', action='store_true')
    
    args = parser.parse_args()
    main(args)